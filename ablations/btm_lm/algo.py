"""
BTM: autonomous discrete flow / transport map for language modeling, GSM8K
reasoning, and sudoku solving. Fixed length L over vocabulary one-hots on a
gaussian-latent interpolant; prefix conditioning is handled by inpainting
(prefix pinned clean, no loss/tangent). prompt_len=None is unconditional.
"""

import copy
import sys

import hydra
import lightning as L
import numpy as np
import omegaconf
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics

# flm imports (via __init__.py sys.path setup)
import btm_lm
import metrics as flm_metrics
import models.ema

from btm_lm.backbone import BTMDIT
from btm_lm.nextlat import NextLatMixin
from btm_lm.predictor import QualityPredictor, SharedQualityHead
from btm_lm.sparse_emb import SparsePuzzleEmbedding
from btm_lm.spline import TorchCubicSpline, build_argmax_schedule
from btm_lm.weight import LossWeightingNetwork


def _adaptive_weight(delta_sq, p, c):
    # detached focal reweighting (reference btm/loss.py): down-weight
    # high-error positions by w = 1/(delta_sq + c)^p.
    return (1.0 / (delta_sq + c) ** p).detach()


class BTMBase(L.LightningModule):
    """Base class for the autonomous flow / transport map: backbone, interpolant,
    ema, prefix helpers, time sampling, loss wrapper. Subclasses implement loss()
    and generate_samples(); an eval mixin supplies the validation metric."""

    # atm forces single-step eval (map is one-shot); afm uses sampling.steps.
    _force_single_step = False

    def __init__(self, config, tokenizer):
        super().__init__()
        self.save_hyperparameters(ignore=['tokenizer'])
        self.config = config
        self.tokenizer = tokenizer
        self.vocab_size = len(tokenizer)
        self.num_tokens = config.model.length

        ac = config.algo
        self.backbone = BTMDIT(config, vocab_size=self.vocab_size)

        self.noise_scale = float(getattr(ac, 'noise_scale', 1.0))
        # schedule exponent a in noise coefficient alpha_t = (1-t)^a. a>1 makes
        # the clean signal emerge earlier; a=1 is the linear interpolant.
        self.schedule_exponent = float(getattr(ac, 'schedule_exponent', 1.0))

        # optional argmax-recovery interpolant schedule. 'linear' keeps the
        # closed-form schedule; 'argmax' warps the noise coefficient via the
        # argmax-recovery spline (alpha_t=1-beta(t)). assumes noise_scale=1.
        self.interp_schedule = str(getattr(ac, 'interp_schedule', 'linear'))
        assert self.interp_schedule in ('linear', 'argmax')
        self._argmax_spline = None
        if self.interp_schedule == 'argmax':
            self._argmax_spline = TorchCubicSpline(
                build_argmax_schedule(self.vocab_size))

        # per-token alpha (multitask SI): independent noise level per token so
        # the net trains on mixed clean/noisy sequences and supports selective
        # remapping. false keeps the scalar-per-sequence alpha.
        self.pertoken_alpha = bool(getattr(ac, 'pertoken_alpha', False))
        # per-token schedule (pertoken_alpha=true only). 'iid' independent times;
        # 'ar' soft monotone frontier (earlier cleaner); 'clean_context' holds a
        # random subset fully clean (fmlm+).
        self.pertoken_schedule = str(getattr(ac, 'pertoken_schedule', 'iid'))
        # width of the ar soft frontier as a fraction of the answer region.
        self.ar_band_width = float(getattr(ac, 'ar_band_width', 0.2))

        if config.training.ema > 0:
            self.ema = models.ema.ExponentialMovingAverage(
                self._get_parameters(), decay=config.training.ema)
        else:
            self.ema = None

        self.t_min = getattr(ac, 't_min', 0.0)
        self.t_max = getattr(ac, 't_max', 1.0)
        # training-time t schedule: uniform | logit_normal (elf-style).
        self.time_schedule = str(getattr(ac, 'time_schedule', 'uniform'))
        self.t_p_mean = float(getattr(ac, 't_p_mean', -0.8))
        self.t_p_std = float(getattr(ac, 't_p_std', 0.8))
        # flm-style time-axis reparameterization (flm eq 25): warp uniform t
        # through the argmax-recovery spline so training t concentrates near the
        # decision boundary. leaves the interpolant linear; on by default when
        # argmax is off; skipped under argmax/logit_normal. exact for a=1.
        self.time_reparam = bool(getattr(ac, 'time_reparam', True))
        self._reparam_spline = None
        if (self.time_reparam and self.interp_schedule != 'argmax'
                and self.time_schedule == 'uniform'):
            self._reparam_spline = TorchCubicSpline(
                build_argmax_schedule(self.vocab_size))
        self.lr = config.optim.lr
        self.antithetic_sampling = config.training.antithetic_sampling
        self.neg_infinity = -1000000.0

        # refinement rounds are a real nfe axis (unlike map applications, which
        # are idempotent), so a refinement run can validate at several round
        # counts even under _force_single_step. opt-in: null keeps the old
        # single-value sampling.refinement_rounds path untouched.
        rer = getattr(config.sampling, 'refinement_eval_rounds', None)
        if rer is not None and getattr(config.sampling, 'refinement', False):
            self._refinement_eval_rounds = sorted({int(r) for r in rer})
        else:
            self._refinement_eval_rounds = None

        # evaluate the same checkpoint at multiple sampling.steps values (atm
        # forces [1] via _force_single_step).
        # sampling.map_eval_steps is the same opt-in for MAP APPLICATIONS: the
        # map is not idempotent (k=2 costs c2fin 247 -> 707 gen_ppl), so an arm
        # trained to fix that has to see its k>1 number every validation, not
        # only in an offline sweep. null keeps the forced single-step path.
        mes = getattr(config.sampling, 'map_eval_steps', None)
        if self._refinement_eval_rounds is not None:
            self._eval_step_counts = list(self._refinement_eval_rounds)
        elif (mes is not None
              and not getattr(config.sampling, 'refinement', False)):
            self._eval_step_counts = sorted({int(s) for s in mes})
        elif self._force_single_step:
            self._eval_step_counts = [1]
        else:
            steps_cfg = config.sampling.steps
            steps_list = (list(steps_cfg)
                          if isinstance(steps_cfg, (list, omegaconf.ListConfig))
                          else [steps_cfg])
            self._eval_step_counts = sorted({int(s) for s in steps_list})

        # pad-logit suppression: never emit pad as a content token. disabled
        # when no pad class exists.
        suppress_pad = bool(getattr(ac, 'suppress_pad_logit', True))
        pad_id = getattr(self.tokenizer, 'pad_token_id', None)
        if (suppress_pad and pad_id is not None
                and 0 <= int(pad_id) < self.vocab_size):
            self._content_pad_id = int(pad_id)
        else:
            self._content_pad_id = None

        # hrm-style per-puzzle conditioning (arc): one learned vector per
        # puzzle_identifier, prepended as a clean prefix token inside the
        # backbone (outside the L-token grid, so masks/eval are untouched).
        # zero-init like hrm; own lr/wd group in configure_optimizers; kept
        # out of the backbone ema (sampled with live weights).
        self.puzzle_emb = None
        self._puzzle_cond = None
        if bool(getattr(ac, 'puzzle_emb', False)):
            for flag in ('ril_oracle', 'refinement_in_loop', 'self_distill',
                         'lopd_lambda'):
                assert not bool(getattr(ac, flag, False)), (
                    f'puzzle_emb is incompatible with {flag}: the rollout '
                    f'losses expand the batch by rows and would desync the '
                    f'stashed puzzle conditioning')
            n_ids = int(getattr(tokenizer, 'num_puzzle_identifiers'))
            self.puzzle_emb = SparsePuzzleEmbedding(
                n_ids, config.model.hidden_size)
            self.puzzle_emb_lr = float(getattr(
                config.optim, 'puzzle_emb_lr', 1e-2))
            self.puzzle_emb_weight_decay = float(getattr(
                config.optim, 'puzzle_emb_weight_decay', 0.1))

        # hrm-style per-position input injection: add an embedding of the
        # source cell to each answer position's token embedding, so a cell
        # reads its input locally instead of attending across the prompt gap
        # (901 positions on the 30x30 tasks; measured to stall structure
        # copying, see btm_rm/results_maze.md). derived from the latent inside
        # forward_net rather than stashed per batch, so it survives the rollout
        # losses' row expansion unlike the puzzle-embedding stash above.
        self.input_injection = bool(getattr(ac, 'input_injection', False))
        if self.input_injection:
            src_len = int(getattr(tokenizer, 'seq_len', 0))
            prompt_len = int(getattr(tokenizer, 'prompt_len', 0))
            assert src_len > 0 and prompt_len == src_len + 2, (
                'input_injection expects the [BOS] input(L) [BOS] label(L) '
                f'layout (prompt_len {prompt_len} != seq_len {src_len} + 2); '
                'the path-only layout already carries its givens in place')
            self._inject_src = (1, 1 + src_len)          # source span in x
            self._inject_dst = (prompt_len, prompt_len + src_len)
            # zero-init: turning the knob on is a no-op at step 0, so an
            # existing checkpoint can be warm-started into it.
            # lives ON THE BACKBONE, not on self: configure_optimizers collects
            # _get_parameters() (= backbone.parameters()) + _extra_parameters(),
            # so a module hung off self would never be optimised and would sit
            # at its zero init forever (silently disabling the injection). this
            # also puts it under the ema, so sampling sees the same weights.
            emb = nn.Embedding(self.vocab_size, int(config.model.hidden_size))
            nn.init.zeros_(emb.weight)
            self.backbone.inject_embed = emb

        # Checkpoint resumption tracking
        self._is_resuming = False
        self._pending_ema_state = None

        # dataset-specific validation metric (gen-PPL buckets or solve-acc),
        # supplied by the eval mixin.
        self._init_eval()

    def _init_eval(self):
        """Set up the dataset-specific validation metric. Overridden by the eval
        mixin; the bare base does nothing."""
        pass

    def _get_parameters(self):
        return list(self.backbone.parameters())

    def _extra_parameters(self):
        # trainable params outside the ema'd backbone (e.g. loss-weighting nets);
        # added to the optimizer but excluded from ema and sampling.
        return []

    def _sample_t(self, n, t_min=None, t_max=None):
        if t_min is None:
            t_min = self.t_min
        if t_max is None:
            t_max = self.t_max
        if self.time_schedule == 'logit_normal':
            z = torch.randn(n, device=self.device) * self.t_p_std + self.t_p_mean
            return torch.sigmoid(z).clamp(t_min, t_max)
        _eps = torch.rand(n, device=self.device)
        if self.antithetic_sampling:
            offset = torch.arange(n, device=self.device) / n
            _eps = (_eps / n + offset) % 1
            _eps = _eps[torch.randperm(n, device=self.device)]
        t = (t_max - t_min) * _eps + t_min
        if self._reparam_spline is not None:
            t = self._reparam_spline(t, nu=0).clamp(0.0, 1.0)
        return t

    def _sample_t_pertoken(self, B, L, t_min=None, t_max=None):
        """Independent per-token times in [t_min, t_max], shape (B, L)."""
        if t_min is None:
            t_min = self.t_min
        if t_max is None:
            t_max = self.t_max
        _eps = torch.rand(B, L, device=self.device)
        t = (t_max - t_min) * _eps + t_min
        if self._reparam_spline is not None:
            t = self._reparam_spline(t, nu=0).clamp(0.0, 1.0)
        return t

    def _sample_t_autoregressive(self, B, L, prompt_len=None):
        """Soft monotone (upper-triangular) per-token times, shape (B, L). A
        random clean->noisy frontier sweeps left to right (soft band width
        ``ar_band_width``), so the suffix is noisier than the prefix. Positions
        < prompt_len are forced clean; the frontier is drawn with a margin so it
        can fully clear either end."""
        device = self.device
        pos = torch.arange(L, device=device).view(1, L).expand(B, L).float()
        if prompt_len is None:
            start = torch.zeros(B, 1, device=device)
        elif prompt_len.dim() == 2:
            raise ValueError(
                'pertoken_schedule=ar needs a contiguous prefix; the path-only '
                'tasks pass a scattered (B, L) pin mask. use clean_context.')
        else:
            start = prompt_len.to(device).view(B, 1).float()
        ans_len = (L - start).clamp(min=1.0)
        p = ((pos - start) / ans_len).clamp(0.0, 1.0)
        w = max(self.ar_band_width, 1e-3)
        front = (1.0 + 2.0 * w) * torch.rand(B, 1, device=device) - w
        t01 = ((front - p) / w + 0.5).clamp(0.0, 1.0)
        t = (self.t_max - self.t_min) * t01 + self.t_min
        if prompt_len is not None:
            t = torch.where(pos < start, torch.full_like(t, self.t_max), t)
        return t

    def _sample_t_clean_context(self, B, L, prompt_len=None):
        """FMLM+ clean-context masking, shape (B, L). A per-sequence bernoulli
        subset is held clean (t=t_max), the rest renoised at one per-sequence
        time; this is the partially-committed distribution the refinement sampler
        queries. Clean fraction f ~ U[0,1]. Positions < prompt_len forced clean."""
        device = self.device
        f = torch.rand(B, 1, device=device)
        is_context = torch.rand(B, L, device=device) < f
        t_noisy = self._sample_t(B).view(B, 1).expand(B, L)
        clean = torch.full_like(t_noisy, self.t_max)
        t = torch.where(is_context, clean, t_noisy)
        if prompt_len is not None:
            if prompt_len.dim() == 2:
                t = torch.where(prompt_len.to(device).bool(), clean, t)
            else:
                pos = torch.arange(L, device=device).view(1, L)
                t = torch.where(pos < prompt_len.to(device).view(B, 1), clean, t)
        return t

    def _sample_t_schedule(self, B, L, prompt_len=None):
        """Route per-token time sampling by ``pertoken_schedule``."""
        if self.pertoken_schedule == 'ar':
            return self._sample_t_autoregressive(B, L, prompt_len)
        if self.pertoken_schedule == 'clean_context':
            return self._sample_t_clean_context(B, L, prompt_len)
        return self._sample_t_pertoken(B, L)

    def _set_puzzle_cond(self, batch):
        """Stash the puzzle-embedding prefix (B, 1, D) for this batch's
        forwards; no-op unless algo.puzzle_emb is on and the batch carries
        puzzle_identifiers."""
        if self.puzzle_emb is None:
            self._puzzle_cond = None
            return
        ids = batch.get('puzzle_identifiers', None) \
            if isinstance(batch, dict) else batch
        assert ids is not None, (
            'algo.puzzle_emb=true but the batch has no puzzle_identifiers')
        self._puzzle_cond = self.puzzle_emb(
            ids.to(self.device).long()).unsqueeze(1)

    def forward_net(self, x_t, t, use_jvp_attn=False, return_hidden=False):
        """Raw backbone output (B, L, V). Endpoint -> logits; velocity -> the
        regressed field; transport map -> T(x_t). return_hidden also returns the
        trunk state (B, L, D) for a shared quality head."""
        cond = self._puzzle_cond
        if cond is not None:
            assert cond.shape[0] == x_t.shape[0], (
                f'puzzle conditioning batch {cond.shape[0]} != input batch '
                f'{x_t.shape[0]}; call _set_puzzle_cond with this batch first')
        return self.backbone(x_t, t, use_jvp_attn=use_jvp_attn,
                             return_hidden=return_hidden, cond_prefix=cond,
                             cond_tokens=self._injection(x_t))

    def _injection(self, x_t):
        """(B, L, D) per-position input embedding, zero outside the answer
        span, or None when the knob is off.

        The source is read from x_t's own prompt span, which every call site
        pins to the clean one-hot of the question, so this needs no per-batch
        stash and stays correct under the rollout losses' row expansion. Under
        forward-mode ad the prompt carries a zero tangent (it is pinned), so
        taking the primal here is exact rather than an approximation."""
        if not self.input_injection:
            return None
        s0, s1 = self._inject_src
        d0, d1 = self._inject_dst
        src = x_t[:, s0:s1]
        if not torch.is_floating_point(src):        # discrete-index input
            ids = src.long()
        else:
            ids = fwAD.unpack_dual(src).primal.argmax(dim=-1)
        emb = self.backbone.inject_embed(ids)       # (B, S, D)
        cond = x_t.new_zeros(x_t.shape[0], self.num_tokens, emb.shape[-1],
                             dtype=emb.dtype)
        cond[:, d0:d1] = emb
        return cond

    def _pred_probs(self, logits, cap_value=30.0):
        """Cap, suppress pad, softmax -> probabilities on the simplex."""
        logits = cap_value * torch.tanh(logits / cap_value)
        if self._content_pad_id is not None:
            logits = logits.clone()
            logits[..., self._content_pad_id] = self.neg_infinity
        return logits.softmax(dim=-1)

    def _interp_coeffs(self, t_x, a):
        """noise coefficient alpha_t and idot coefficient (=-dalpha_t/dt) for the
        interpolant I_t=(1-alpha_t)*x1+alpha_t*z, dispatched by interp_schedule.
        'linear': alpha_t=(1-t)^a; 'argmax': alpha_t=1-beta(t) (a ignored)."""
        if self.interp_schedule == 'argmax':
            beta = self._argmax_spline(t_x, nu=0).clamp(0.0, 1.0)
            dbeta = self._argmax_spline(t_x, nu=1)
            return 1.0 - beta, dbeta
        oma = 1.0 - t_x
        return oma ** a, a * oma ** (a - 1.0)

    def _vel_ratio(self, t_x):
        """induced-velocity coefficient r(t) with dx/dt=r(t)*(X_pred-X)
        (r=-alpha'/alpha). used by the afm denoiser samplers only."""
        if self.interp_schedule == 'argmax':
            beta = self._argmax_spline(t_x, nu=0).clamp(0.0, 1.0)
            dbeta = self._argmax_spline(t_x, nu=1)
            return dbeta / (1.0 - beta + 1e-5)
        return self.schedule_exponent / (1.0 - t_x + 1e-5)

    def interpolate(self, X1, t):
        """Gaussian-latent interpolant x_t = (1-a_t)*X1 + a_t*z, with noise
        coefficient a_t = (1-t)^schedule_exponent. a=1 is linear."""
        t_x = t.view(-1, 1, 1)
        a_t, _ = self._interp_coeffs(t_x, self.schedule_exponent)
        z = self.noise_scale * torch.randn_like(X1)
        return (1.0 - a_t) * X1 + a_t * z

    def _prefix_mask_from_len(self, x0, prompt_len):
        """(B, L) bool mask of the pinned (given) positions, or None. The rest
        is the answer region the flow denoises.

        prompt_len is either (B,) lengths -- the contiguous question prefix --
        or an explicit (B, L) bool mask of pinned cells, used by the path-only
        tasks where the givens are scattered (maze walls). the 2d form travels
        through every prompt_len call site unchanged, including the rollout
        losses' ``prompt_len[rows]`` row expansion."""
        if prompt_len is None:
            return None
        if prompt_len.dim() == 2:
            return prompt_len.to(x0.device).bool()
        B, L = x0.shape
        pos = torch.arange(L, device=x0.device).unsqueeze(0)
        return pos < prompt_len.to(x0.device).view(-1, 1)

    def _build_prefix(self, B, prefix_tokens, prefix_lengths, device):
        """Build the (B, L, 1) prefix mask and (B, L, V) clean one-hot used
        to pin the question during sampling. Returns (None, None) when no
        prefix is supplied (unconditional generation).

        ``prefix_lengths`` is either (B,) lengths, or a (B, L) bool mask of
        scattered pinned cells (path-only tasks), in which case
        ``prefix_tokens`` carries the full-length ids to pin them to."""
        if prefix_tokens is None or prefix_lengths is None:
            return None, None
        L, V = self.num_tokens, self.vocab_size
        prefix_tokens = prefix_tokens.to(device)
        prefix_lengths = prefix_lengths.to(device)
        P = min(prefix_tokens.shape[1], L)
        ids = torch.zeros(B, L, dtype=torch.long, device=device)
        ids[:, :P] = prefix_tokens[:, :P]
        if prefix_lengths.dim() == 2:
            mask = prefix_lengths.bool()
        else:
            pos = torch.arange(L, device=device).unsqueeze(0)
            mask = pos < prefix_lengths.view(-1, 1)
        prefix_oh = F.one_hot(ids, V).to(self.dtype)
        return mask.unsqueeze(-1), prefix_oh

    def training_step(self, batch, batch_idx):
        x0 = batch['input_ids']
        valid = batch.get('attention_mask', torch.ones_like(x0))
        prompt_len = batch.get('prompt_len', None)
        self._set_puzzle_cond(batch)
        loss = self._loss(x0, valid, prompt_len)
        self.log('train/loss', loss, prog_bar=True, sync_dist=True)
        return loss

    def on_after_backward(self):
        # capture this micro-batch's puzzle-row grads before they are cleared
        if self.puzzle_emb is not None:
            self.puzzle_emb.stash_grad()

    def on_before_zero_grad(self, optimizer):
        # sign-sgd on the rows this optimizer step touched. scale the puzzle lr
        # by the main schedule's current factor so warmup/decay applies here too.
        if self.puzzle_emb is None:
            return
        cur = optimizer.param_groups[0].get('lr', self.lr)
        scale = (cur / self.lr) if self.lr else 1.0
        self.puzzle_emb.apply_update(
            lr=self.puzzle_emb_lr * scale,
            weight_decay=self.puzzle_emb_weight_decay)

    def _loss(self, x0, valid, prompt_len=None, weighted=True):
        loss_pos, active = self.loss(x0, valid, prompt_len, weighted=weighted)
        active = active.float()
        if weighted and getattr(self, 'token_type_weight', False):
            w = self._token_weight(x0, active)
            loss = (loss_pos * active * w).sum() / (active * w).sum().clamp(min=1)
        else:
            loss = (loss_pos * active).sum() / active.sum().clamp(min=1)
        extra = self._extra_loss(x0)
        if extra is not None:
            loss = loss + extra
        return loss

    def _extra_loss(self, x0):
        """Optional sequence-level term added to the per-position mean. Override
        in subclasses; return None for no extra term."""
        return None

    def loss(self, x0, valid, prompt_len=None, weighted=True):
        """Override in subclasses. Returns (loss_pos (B, L), active (B, L)).
        ``weighted`` toggles loss-only reweighting that makes the reported scalar
        non-stationary; pass False for a stable monitoring loss."""
        raise NotImplementedError

    def _eval_mode(self):
        if self.ema and not getattr(self.config.eval, 'disable_ema', False):
            self.ema.store(self._get_parameters())
            self.ema.copy_to(self._get_parameters())
        self.backbone.eval()

    def _train_mode(self):
        if self.ema:
            self.ema.restore(self._get_parameters())
        self.backbone.train()

    def restore_model_and_sample(self, num_steps=None, **kwargs):
        """Generate samples using EMA parameters (for evaluation)."""
        self._eval_mode()
        try:
            samples = self.generate_samples(
                num_samples=self.config.loader.eval_batch_size,
                num_steps=num_steps, **kwargs)
        finally:
            self._train_mode()
        return samples

    def generate_samples(self, num_samples, num_steps=None,
                         prefix_tokens=None, prefix_lengths=None):
        raise NotImplementedError

    def configure_optimizers(self):
        # the puzzle table is a buffer updated by sign-sgd in
        # on_before_zero_grad, so it is deliberately absent here.
        groups = [{'params': self._get_parameters() + self._extra_parameters()}]
        optimizer = torch.optim.AdamW(
            groups, lr=self.lr,
            betas=(0.9, 0.999), eps=1e-8,
            weight_decay=self.config.optim.weight_decay)
        scheduler = hydra.utils.instantiate(
            self.config.lr_scheduler, optimizer=optimizer)
        return {
            'optimizer': optimizer,
            'lr_scheduler': {'scheduler': scheduler, 'interval': 'step'},
        }

    def on_before_optimizer_step(self, optimizer):
        if self.ema:
            self.ema.update(self._get_parameters())

    def on_load_checkpoint(self, checkpoint):
        self._is_resuming = True
        if self.ema:
            self._pending_ema_state = checkpoint.get('ema', None)

    def on_save_checkpoint(self, checkpoint):
        if self.ema:
            checkpoint['ema'] = self.ema.state_dict()

    def on_train_start(self):
        if self.ema:
            # load pending state before the device move: load_state_dict
            # overwrites shadow_params with cpu tensors, so the move must come
            # after it (else resume leaves them on cpu).
            if self._pending_ema_state is not None:
                # the ema zips shadows positionally with no length check, so a
                # checkpoint saved with a different backbone parameter set would
                # silently pair every shadow with the wrong param. fail loud.
                saved = self._pending_ema_state.get('shadow_params', [])
                assert len(saved) == len(self._get_parameters()), (
                    f'map ema length mismatch: checkpoint has {len(saved)} '
                    f'shadows, model has {len(self._get_parameters())} params. '
                    'a knob that adds backbone parameters (e.g. '
                    'model.recursion_router=learned) needs a fresh run, not a '
                    'warm start onto this checkpoint.')
                self.ema.load_state_dict(self._pending_ema_state)
                self._pending_ema_state = None
            self.ema.move_shadow_params_to_device(self.device)

    def load_state_dict(self, state_dict, strict=True):
        return super().load_state_dict(state_dict, strict=False)


class GenPPLEvalMixin:
    """Generative-perplexity / sample-entropy validation (lm, gsm8k). Samples on
    the first N val batches and tracks gen-ppl + entropy per sampling-step
    bucket. Prefix-aware: no prompt_len samples unconditionally (lm), a
    prompt_len conditions on the question prefix (gsm8k)."""

    def _init_eval(self):
        val_ppl_model = getattr(self.config.eval, 'val_gen_ppl_model', 'gpt2')
        self.metrics = flm_metrics.Metrics(
            gen_ppl_eval_model_name_or_path=val_ppl_model,
            eval_ppl_batch_size=getattr(
                self.config.eval, 'perplexity_batch_size', 8))
        self._gen_ppl_by_steps: dict = {}
        self._entropy_by_steps: dict = {}
        for i, k in enumerate(self._eval_step_counts):
            if i == 0:
                self._gen_ppl_by_steps[k] = self.metrics.gen_ppl
                self._entropy_by_steps[k] = self.metrics.sample_entropy
            else:
                self._gen_ppl_by_steps[k] = copy.deepcopy(self.metrics.gen_ppl)
                self._entropy_by_steps[k] = copy.deepcopy(
                    self.metrics.sample_entropy)
        self._last_val_samples_by_steps: dict = {}
        self._last_val_text_by_steps: dict = {}

    def validation_step(self, batch, batch_idx):
        x0 = batch['input_ids']
        valid = batch.get('attention_mask', torch.ones_like(x0))
        prompt_len = batch.get('prompt_len', None)
        loss = self._loss(x0, valid, prompt_len)
        self.log('val/loss', loss, prog_bar=True, sync_dist=True)
        # stationary monitoring loss: strip the edm learned weighting whose +w(t)
        # term drives val/loss negative and non-monotone, and the phi/ril terms
        # whose wandering makes val/loss useless as a checkpoint selector.
        if (getattr(self, 'learned_weighting', False)
                or getattr(self, 'quality_lambda', 0.0) > 0):
            loss_eval = self._loss(x0, valid, prompt_len, weighted=False)
        else:
            loss_eval = loss
        self.log('val/loss_eval', loss_eval, prog_bar=True, sync_dist=True)

        # gen-ppl / entropy on the first N val batches, run on every rank in
        # lockstep so torchmetrics' cross-rank .compute() reduction can't nccl
        # hang (no rank-0 gating).
        if (getattr(self.config.eval, 'gen_ppl_in_val', False)
                and self.global_step > 0
                and batch_idx < int(getattr(
                    self.config.eval, 'gen_ppl_val_batches', 1))):
            gen_bs = int(getattr(
                self.config.eval, 'gen_ppl_batch_size',
                self.config.loader.eval_batch_size))
            prefix_tokens, prefix_lengths = self._val_prefixes(batch, gen_bs)
            self._record_gen_ppl_and_entropy(
                gen_bs, prefix_tokens, prefix_lengths)
        return loss

    def _val_prefixes(self, batch, n):
        """Question prefixes from a val batch for conditional val sampling.
        Returns (None, None) when the batch has no prompt_len (unconditional)."""
        prompt_len = batch.get('prompt_len', None)
        if prompt_len is None:
            return None, None
        ids = batch['input_ids']
        n = min(n, ids.shape[0])
        lengths = prompt_len[:n]
        P = int(lengths.max())
        return ids[:n, :P], lengths

    @torch.no_grad()
    def _record_gen_ppl_and_entropy(self, gen_bs, prefix_tokens=None,
                                    prefix_lengths=None):
        """Sample at every configured step count and update gen-PPL /
        entropy metrics per bucket (lockstep across ranks)."""
        self.metrics.to(self.device)
        for k in self._eval_step_counts:
            self._gen_ppl_by_steps[k] = self._gen_ppl_by_steps[k].to(self.device)
            self._entropy_by_steps[k] = self._entropy_by_steps[k].to(self.device)
        num_samples = (prefix_lengths.shape[0]
                       if prefix_lengths is not None else gen_bs)
        self._eval_mode()
        try:
            saved_gp = self.metrics.gen_ppl
            saved_se = self.metrics.sample_entropy
            try:
                for k in self._eval_step_counts:
                    self.metrics.gen_ppl = self._gen_ppl_by_steps[k]
                    self.metrics.sample_entropy = self._entropy_by_steps[k]
                    samples = self.generate_samples(
                        num_samples=num_samples, num_steps=k,
                        prefix_tokens=prefix_tokens,
                        prefix_lengths=prefix_lengths)
                    self.metrics.record_entropy(samples)
                    text = self.tokenizer.batch_decode(samples)
                    self._last_val_samples_by_steps[k] = samples.detach().cpu()
                    self._last_val_text_by_steps[k] = text
                    self.metrics.record_generative_perplexity(
                        text, self.config.model.length,
                        retokenize=True, device=self.device)
            finally:
                self.metrics.gen_ppl = saved_gp
                self.metrics.sample_entropy = saved_se
        finally:
            self._train_mode()

    def on_validation_epoch_start(self):
        if getattr(self.config.eval, 'gen_ppl_in_val', False):
            for k in self._eval_step_counts:
                self._gen_ppl_by_steps[k].reset()
                self._entropy_by_steps[k].reset()

    def on_validation_epoch_end(self):
        if (not getattr(self.config.eval, 'gen_ppl_in_val', False)
                or self.global_step == 0):
            return
        # .compute() triggers torchmetrics' cross-rank all_reduce, so all ranks
        # must reach every bucket in lockstep.
        first_k = self._eval_step_counts[0]
        for k in self._eval_step_counts:
            gen_ppl_k = self._gen_ppl_by_steps[k].compute()
            entropy_k = self._entropy_by_steps[k].compute()
            self.log(f'val/gen_ppl_steps_{k}', gen_ppl_k, rank_zero_only=False)
            self.log(f'val/sample_entropy_steps_{k}', entropy_k,
                     rank_zero_only=False)
            if k == first_k:
                self.log('val/gen_ppl', gen_ppl_k, prog_bar=True,
                         rank_zero_only=False)
                self.log('val/sample_entropy', entropy_k, rank_zero_only=False)
                # entropy-gated selection metric: collapsed (low-entropy) evals
                # score a huge penalty so a min-monitored checkpoint never tracks
                # a degenerate model.
                gate = float(getattr(
                    self.config.eval, 'entropy_gate_threshold', 3.0))
                gated = (gen_ppl_k if float(entropy_k) >= gate
                         else gen_ppl_k.new_tensor(1e9))
                self.log('val/gen_ppl_gated', gated, rank_zero_only=False)
            self._print_val_samples(k, gen_ppl_k, entropy_k)
        sys.stdout.flush()

    def _print_val_samples(self, num_steps, gen_ppl, entropy):
        """Print generated samples + mode-collapse diagnostics for a single
        sampling-step configuration."""
        if self.trainer.global_rank != 0:
            return
        samples = self._last_val_samples_by_steps.get(num_steps)
        text = self._last_val_text_by_steps.get(num_steps)
        if samples is None or not text:
            return

        eos_id = self.tokenizer.eos_token_id
        pad_id = getattr(self.tokenizer, 'pad_token_id', None)
        n_show = min(8, len(text))
        L_total = samples.shape[-1]

        # per-sample eos position (first occurrence; -1 if none). ignore column
        # 0: it's the leading bos, which equals eos_id when bos==eos (smollm's
        # <|endoftext|>=0), so argmax would always return 0 and hide termination.
        eos_mask = (samples == eos_id) if eos_id is not None else \
            torch.zeros_like(samples, dtype=torch.bool)
        if eos_mask.shape[-1] > 0:
            eos_mask[:, 0] = False
        any_eos = eos_mask.any(dim=-1)
        first_eos = torch.where(
            any_eos,
            eos_mask.float().argmax(dim=-1),
            torch.full((samples.shape[0],), -1,
                       dtype=torch.long, device=samples.device))

        # per-sample active length. only trust a non-pad count when pad is a
        # distinct token; when pad is absent or collides with eos/bos, derive
        # length from the first real eos (full length if it never terminates).
        pad_distinct = pad_id is not None and pad_id != eos_id
        if pad_distinct:
            active_lens = (samples != pad_id).long().sum(dim=-1)
        elif eos_id is not None:
            active_lens = torch.where(
                any_eos, first_eos + 1,
                torch.full((samples.shape[0],), L_total,
                           dtype=torch.long, device=samples.device))
        else:
            active_lens = torch.full(
                (samples.shape[0],), L_total,
                dtype=torch.long, device=samples.device)

        # mode-collapse signals over the full batch.
        flat = samples.flatten()
        uniq, counts = torch.unique(flat, return_counts=True)
        top_k = min(5, uniq.numel())
        top_counts, top_idx = torch.topk(counts, top_k)
        top_tokens = uniq[top_idx]
        total = flat.numel()
        top_share = (top_counts.float() / total).tolist()
        top_decoded = [
            self.tokenizer.decode([int(t)]).replace('\n', '\\n')
            for t in top_tokens.tolist()]
        unique_frac = uniq.numel() / total

        # per-sample repetition: largest single-token share within a row
        per_row_max_share = []
        for row in samples:
            _, c = torch.unique(row, return_counts=True)
            per_row_max_share.append((c.max().float() / row.numel()).item())
        per_row_max_share = torch.tensor(per_row_max_share)

        tag = f'val/samples step={self.global_step} num_steps={num_steps}'
        print(f'\n[{tag}] '
              f'gen_ppl={float(gen_ppl):.3f} '
              f'sample_entropy={float(entropy):.3f} '
              f'unique_token_frac={unique_frac:.4f} '
              f'mean_per_row_top1_share={per_row_max_share.mean():.3f} '
              f'max_per_row_top1_share={per_row_max_share.max():.3f}')
        print(f'[{tag}] top tokens (share): ' + ', '.join(
            f'{repr(tok)}={share:.3f}'
            for tok, share in zip(top_decoded, top_share)))
        print(f'[{tag}] '
              f'first_eos_pos (L={L_total}): {first_eos.tolist()[:n_show]}')
        al = active_lens.float()
        print(f'[{tag}] '
              f'active_len (L={L_total}): '
              f'mean={al.mean():.1f} min={al.min().long()} '
              f'max={al.max().long()} '
              f'first_{n_show}={active_lens.tolist()[:n_show]}')
        for i in range(n_show):
            snippet = text[i].replace('\n', '\\n')
            if len(snippet) > 240:
                snippet = snippet[:240] + '...'
            print(f'[{tag}] [{i}] {snippet}')


class SolveAccEvalMixin:
    """Exact-match solve-accuracy validation (sudoku). Samples solutions
    conditioned on the puzzle prefix for the first N val batches and measures
    exact token match against ground truth, for checkpoint selection."""

    _MAZE_KEYS = ('path_prec', 'path_rec', 'wall_viol', 'cells_emitted',
                  'valid_path', 'valid_shortest')

    def _init_eval(self):
        self.solve_acc = torchmetrics.MeanMetric()
        self._solve_acc_in_val = bool(getattr(
            self.config.eval, 'solve_acc_in_val', True))
        self._solve_acc_val_batches = int(getattr(
            self.config.eval, 'solve_acc_val_batches', 4))
        # maze path metrics: exact match sits at a hard 0 on maze for tens of
        # thousands of steps, so best_solve_acc selects nothing and the run
        # sails past its own peak (btm_rm/plan_maze.md P0). off unless the data
        # yaml sets maze_metrics.
        self._maze_eval = bool(getattr(self.config.data, 'maze_metrics', False))
        self.maze_meters = ({k: torchmetrics.MeanMetric()
                             for k in self._MAZE_KEYS}
                            if self._maze_eval else {})

    def validation_step(self, batch, batch_idx):
        # deterministic validation: fix the rng per (rank, batch) so the metrics
        # reuse the same noise realization every eval (no monte-carlo jitter
        # across steps). fork_rng restores the training rng on exit.
        devices = [self.device.index] if self.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(1234 + batch_idx + 100003 * self.global_rank)
            return self._sudoku_validation_step(batch, batch_idx)

    def _sudoku_validation_step(self, batch, batch_idx):
        x0 = batch['input_ids']
        valid = batch.get('attention_mask', torch.ones_like(x0))
        prompt_len = batch.get('prompt_len', None)
        self._set_puzzle_cond(batch)
        loss = self._loss(x0, valid, prompt_len)
        self.log('val/loss', loss, prog_bar=True, sync_dist=True)
        # stationary monitoring loss: strip the edm learned weighting whose +w(t)
        # term drives val/loss negative and non-monotone.
        if getattr(self, 'learned_weighting', False):
            loss_eval = self._loss(x0, valid, prompt_len, weighted=False)
        else:
            loss_eval = loss
        self.log('val/loss_eval', loss_eval, prog_bar=True, sync_dist=True)

        # solve-accuracy on the first N val batches, run on every rank in
        # lockstep so torchmetrics' cross-rank .compute() reduction can't nccl
        # hang (no rank-0 gating).
        if (self._solve_acc_in_val and self.global_step > 0
                and prompt_len is not None
                and batch_idx < self._solve_acc_val_batches):
            self._record_solve_acc(batch, prompt_len)
        return loss

    @torch.no_grad()
    def _record_solve_acc(self, batch, prompt_len):
        """Sample solutions conditioned on the puzzle prefix and update the
        exact-match solve-accuracy metric (lockstep across ranks)."""
        self.solve_acc = self.solve_acc.to(self.device)
        x0 = batch['input_ids']
        scattered = prompt_len.dim() == 2
        # scattered pins (path-only): the whole row is the canvas, so hand the
        # sampler the full ids + mask and score every non-pinned cell.
        P = 0 if scattered else int(prompt_len.max())
        prefix = x0 if scattered else x0[:, :P]
        self._eval_mode()
        try:
            samples = self.generate_samples(
                num_samples=x0.shape[0],
                num_steps=self._eval_step_counts,
                prefix_tokens=prefix, prefix_lengths=prompt_len)
        finally:
            self._train_mode()
        gt = x0[:, P:]
        gen = samples[:, P:]
        hit = gen == gt
        # mask-aware exact match (hrm protocol): positions the loss mask drops
        # (arc's ignore_label_id pad tails, and the pinned givens of the
        # path-only tasks) do not count. sudoku/maze answers are fully active,
        # so this is a no-op there.
        valid = batch.get('attention_mask', None)
        if valid is not None:
            hit = hit | ~valid[:, P:].bool()
        correct = hit.all(dim=1).float()
        self.solve_acc.update(correct)
        if self._maze_eval:
            self._record_maze_metrics(gt, gen)
        self._last_val_samples = samples.detach().cpu()

    def _record_maze_metrics(self, gt, gen):
        """path precision/recall, wall violations and shortest-path validity
        on the sampled grids (btm_rm/maze_metrics.py). nan rows (nothing
        emitted) are skipped per key rather than poisoning the mean."""
        from btm_rm import maze_metrics
        gt_np = gt.detach().cpu().numpy()
        gen_np = gen.detach().cpu().numpy()
        for i in range(gt_np.shape[0]):
            row = maze_metrics.row_metrics(gt_np[i], gen_np[i])
            for k, meter in self.maze_meters.items():
                v = row[k]
                if v == v:
                    meter.to(self.device).update(
                        torch.tensor(v, device=self.device))

    def on_validation_epoch_start(self):
        if self._solve_acc_in_val:
            self.solve_acc.reset()
            for meter in self.maze_meters.values():
                meter.reset()

    def on_validation_epoch_end(self):
        if not self._solve_acc_in_val or self.global_step == 0:
            return
        # .compute() triggers torchmetrics' cross-rank all_reduce, so all ranks
        # must reach it in lockstep.
        acc = self.solve_acc.compute()
        self.log('val/solve_acc', acc, prog_bar=True, rank_zero_only=False)
        if self._maze_eval:
            vals = {k: float(m.to(self.device).compute())
                    for k, m in self.maze_meters.items()}
            pr, rc, wv = (vals['path_prec'], vals['path_rec'],
                          vals['wall_viol'])
            f1 = 2 * pr * rc / (pr + rc) if pr > 0 and rc > 0 else 0.0
            # the checkpoint monitor: path quality discounted by illegal cells.
            # moves long before exact match or valid_shortest leave 0. an
            # all-nan key means nothing was emitted at all, which scores 0
            # rather than poisoning the monitor with a nan.
            vals['score'] = f1 * (1.0 - wv) if wv == wv else 0.0
            for k, v in vals.items():
                self.log(f'val/maze_{k}', v,
                         prog_bar=(k == 'score'), rank_zero_only=False)
        self._print_val_samples(acc)

    def _print_val_samples(self, acc, n_show=4):
        """Print a few sampled solutions next to their ground truth."""
        if self.trainer.global_rank != 0:
            return
        samples = getattr(self, '_last_val_samples', None)
        if samples is None:
            return
        P = self.tokenizer.prompt_len
        tag = f'val/samples step={self.global_step}'
        print(f'\n[{tag}] solve_acc={float(acc):.4f}')
        for i in range(min(n_show, samples.shape[0])):
            gen = self.tokenizer.decode(samples[i, P:].tolist())
            print(f'[{tag}] [{i}] {gen}')


class GSM8KTestAccMixin:
    """In-training accuracy on the real GSM8K test set, mirroring
    posterior-refinement's ``eval.gsm8k_test_n`` hook (trainer_base.py:767):
    sample the first N test prompts, execute the completion, and log
    ``val/gsm8k_acc_test_T{k}``. Runs once per entry in ``_eval_step_counts``,
    so a refinement run scores every round count it validates at.

    Off unless ``eval.gsm8k_test_n > 0``. Every rank evaluates the same N (as
    upstream does) and the log is sync_dist-averaged.
    """

    _gsm8k_test_ds = None

    def _load_gsm8k_test(self):
        if self._gsm8k_test_ds is None:
            import btm_lm.dataloader_gsm8k as dl_gsm8k
            cfg = copy.deepcopy(self.config)
            with omegaconf.open_dict(cfg):
                cfg.data.data_path = getattr(
                    self.config.eval, 'gsm8k_test_json', None)
            self._gsm8k_test_ds = dl_gsm8k.get_gsm8k_test_dataset(
                cfg, self.tokenizer)
        return self._gsm8k_test_ds

    @torch.no_grad()
    def _evaluate_gsm8k_test(self, n):
        import btm_lm.sandbox_gsm8k as sandbox_gsm8k
        ds = self._load_gsm8k_test()
        N = min(int(n), len(ds))
        if N == 0:
            return
        timeout_s = float(getattr(
            self.config.eval, 'gsm8k_exec_timeout', 5.0) or 5.0)
        bsz = max(1, int(self.config.loader.eval_batch_size))
        self._eval_mode()
        try:
            for k in self._eval_step_counts:
                n_correct, preview = 0, None
                for start in range(0, N, bsz):
                    idxs = range(start, min(start + bsz, N))
                    ids = [torch.as_tensor(ds[i]['input_ids']) for i in idxs]
                    lengths = torch.tensor([len(t) for t in ids],
                                           device=self.device)
                    padded = torch.zeros(len(ids), int(lengths.max()),
                                         dtype=torch.long, device=self.device)
                    for j, t in enumerate(ids):
                        padded[j, :len(t)] = t.to(self.device)
                    samples = self.generate_samples(
                        num_samples=len(ids), num_steps=k,
                        prefix_tokens=padded, prefix_lengths=lengths)
                    for j, i_ds in enumerate(idxs):
                        resp = self.tokenizer.decode(
                            samples[j, int(lengths[j]):].cpu().tolist(),
                            skip_special_tokens=True)
                        ok = bool(sandbox_gsm8k.evaluate_samples(
                            resp, ds[i_ds]['response_ground_truth'],
                            timeout_s=timeout_s))
                        n_correct += int(ok)
                        if preview is None:
                            preview = (ok, resp)
                acc = n_correct / float(N)
                self.log(f'val/gsm8k_acc_test_T{k}',
                         torch.tensor(acc, device=self.device),
                         on_epoch=True, on_step=False, sync_dist=True)
                if self.trainer.global_rank == 0:
                    print(f'[gsm8k_test step={self.global_step} T{k}] '
                          f'acc={acc:.4f} ({n_correct}/{N})')
                    if preview is not None:
                        mark = 'correct' if preview[0] else 'wrong'
                        print(f'  first sample ({mark}): '
                              f'{preview[1][:300]!r}')
                    sys.stdout.flush()
        finally:
            self._train_mode()

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        n = int(getattr(self.config.eval, 'gsm8k_test_n', 0) or 0)
        if n <= 0:
            return
        if (self.trainer.sanity_checking
                and not self.config.eval.compute_perplexity_on_sanity):
            return
        self._evaluate_gsm8k_test(n)


class AFM(BTMBase):
    """Autonomous discrete flow on token sequences (fixed length L). Time-
    independent net learning the occupancy-averaged field F0. Two formulations
    via ``algo.parameterization``: 'endpoint' (autonomous denoiser, endpoint-
    reconstruction ce loss, sampling integrates (X_pred-X)/(1-t)) and 'velocity'
    (regresses the conditional velocity, sampling integrates dX/ds = net(X))."""

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self.parameterization = getattr(
            config.algo, 'parameterization', 'endpoint')
        assert self.parameterization in ('endpoint', 'velocity')
        self.label_smoothing = float(
            getattr(config.algo, 'label_smoothing', 0.0))
        # integration horizon for the velocity (autonomous-field) sampler
        self.field_horizon = float(getattr(config.algo, 'field_horizon', 1.0))

    def loss(self, x0, valid, prompt_len=None, weighted=True):
        active = valid.bool()
        if self.pertoken_alpha:
            return self._loss_pertoken(x0, active, prompt_len)
        t = self._sample_t(x0.shape[0])
        X1 = F.one_hot(x0, self.vocab_size).float()
        # relax the one-hot endpoint off the vertex (out of the numerically
        # singular regime); same eps as the ce.
        if self.label_smoothing > 0:
            X1 = ((1.0 - self.label_smoothing) * X1
                  + self.label_smoothing / self.vocab_size)
        X_t = self.interpolate(X1, t)
        # pin the question prefix to its clean one-hot (inpainting)
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        if prefix_mask is not None:
            pm = prefix_mask.unsqueeze(-1)
            X_t = torch.where(pm, X1, X_t)
        out = self.forward_net(X_t, t)

        if self.parameterization == 'endpoint':
            loss_pos = F.cross_entropy(
                out.transpose(-1, -2), x0,
                label_smoothing=self.label_smoothing, reduction='none')
        else:
            # autonomous field: regress the conditional velocity (X1 - X_t)
            loss_pos = ((out - (X1 - X_t)) ** 2).sum(-1)
        return loss_pos, active

    def _loss_pertoken(self, x0, active, prompt_len=None):
        """Per-token interpolant (multitask SI, option B). Each token gets an
        independent noise level so the net sees mixed clean/noisy sequences; the
        prefix stays pinned clean and the net never reads alpha (stays
        autonomous)."""
        B = x0.shape[0]
        X1 = F.one_hot(x0, self.vocab_size).float()
        if self.label_smoothing > 0:
            X1 = ((1.0 - self.label_smoothing) * X1
                  + self.label_smoothing / self.vocab_size)
        t = self._sample_t_schedule(B, self.num_tokens, prompt_len)  # (B, L)
        a_t, _ = self._interp_coeffs(t.unsqueeze(-1), self.schedule_exponent)
        z = self.noise_scale * torch.randn_like(X1)
        X_t = (1.0 - a_t) * X1 + a_t * z
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        if prefix_mask is not None:
            X_t = torch.where(prefix_mask.unsqueeze(-1), X1, X_t)
        t_net = torch.zeros(B, device=self.device)
        out = self.forward_net(X_t, t_net)

        if self.parameterization == 'endpoint':
            loss_pos = F.cross_entropy(
                out.transpose(-1, -2), x0,
                label_smoothing=self.label_smoothing, reduction='none')
        else:
            loss_pos = ((out - (X1 - X_t)) ** 2).sum(-1)
        return loss_pos, active

    @torch.no_grad()
    def generate_samples(self, num_samples, num_steps=None,
                         prefix_tokens=None, prefix_lengths=None):
        if getattr(self.config.sampling, 'autoregressive', False):
            return self.generate_autoregressive(
                num_samples, prefix_tokens=prefix_tokens,
                prefix_lengths=prefix_lengths)
        if num_steps is None:
            num_steps = self.config.sampling.steps
        if isinstance(num_steps, (list, omegaconf.ListConfig)):
            num_steps = num_steps[0]
        if self.parameterization == 'endpoint':
            if getattr(self.config.sampling, 'autonomous_field', False):
                return self._generate_endpoint_field(
                    num_samples, int(num_steps), prefix_tokens, prefix_lengths)
            return self._generate_denoiser(
                num_samples, int(num_steps), prefix_tokens, prefix_lengths)
        return self._generate_field(
            num_samples, int(num_steps), prefix_tokens, prefix_lengths)

    @torch.no_grad()
    def _generate_denoiser(self, B, num_steps, prefix_tokens, prefix_lengths):
        """Autonomous denoiser: Euler ODE with v = (X_pred - X)/(1-t)."""
        V, L = self.vocab_size, self.num_tokens
        device = self.device
        prefix_mask, prefix_oh = self._build_prefix(
            B, prefix_tokens, prefix_lengths, device)

        X = self.noise_scale * torch.randn(B, L, V, device=device,
                                           dtype=self.dtype)
        if prefix_mask is not None:
            X = torch.where(prefix_mask, prefix_oh, X)
        t_grid = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
        for i in range(num_steps):
            t_curr = t_grid[i].expand(B)
            X_pred = self._pred_probs(self.forward_net(X, t_curr))
            if i == num_steps - 1:
                X = X_pred
                if prefix_mask is not None:
                    X = torch.where(prefix_mask, prefix_oh, X)
                break
            dt = t_grid[i + 1] - t_grid[i]
            v = self._vel_ratio(t_curr.view(-1, 1, 1)) * (X_pred - X)
            X = X + dt * v
            if prefix_mask is not None:
                X = torch.where(prefix_mask, prefix_oh, X)
        return X.argmax(dim=-1)

    @torch.no_grad()
    def _generate_endpoint_field(self, B, num_steps, prefix_tokens,
                                 prefix_lengths):
        """Autonomous relaxation field for an endpoint map: integrate the time-
        independent velocity dX/ds = X_pred(X) - X over field_horizon (drops the
        1/(1-t) factor of _generate_denoiser). fixed points are the map's self-
        consistent endpoints X=X_pred(X)."""
        V, L = self.vocab_size, self.num_tokens
        device = self.device
        prefix_mask, prefix_oh = self._build_prefix(
            B, prefix_tokens, prefix_lengths, device)

        X = self.noise_scale * torch.randn(B, L, V, device=device,
                                           dtype=self.dtype)
        if prefix_mask is not None:
            X = torch.where(prefix_mask, prefix_oh, X)
        dt = self.field_horizon / num_steps
        t_dummy = torch.zeros(B, device=device)
        for _ in range(num_steps):
            X_pred = self._pred_probs(self.forward_net(X, t_dummy))
            X = X + dt * (X_pred - X)
            if prefix_mask is not None:
                X = torch.where(prefix_mask, prefix_oh, X)
        if self._content_pad_id is not None:
            X = X.clone()
            X[..., self._content_pad_id] = self.neg_infinity
        if prefix_mask is not None:
            X = torch.where(prefix_mask, prefix_oh, X)
        return X.argmax(dim=-1)

    @torch.no_grad()
    def _generate_field(self, B, num_steps, prefix_tokens, prefix_lengths):
        """Integrate the autonomous field dX/ds = net(X) from Gaussian noise."""
        V, L = self.vocab_size, self.num_tokens
        device = self.device
        prefix_mask, prefix_oh = self._build_prefix(
            B, prefix_tokens, prefix_lengths, device)

        X = self.noise_scale * torch.randn(B, L, V, device=device,
                                           dtype=self.dtype)
        if prefix_mask is not None:
            X = torch.where(prefix_mask, prefix_oh, X)
        dt = self.field_horizon / num_steps
        t_dummy = torch.zeros(B, device=device)
        for _ in range(num_steps):
            X = X + dt * self.forward_net(X, t_dummy)
            if prefix_mask is not None:
                X = torch.where(prefix_mask, prefix_oh, X)
        if self._content_pad_id is not None:
            X = X.clone()
            X[..., self._content_pad_id] = self.neg_infinity
        if prefix_mask is not None:
            X = torch.where(prefix_mask, prefix_oh, X)
        return X.argmax(dim=-1)

    @torch.no_grad()
    def remap(self, x_ids, mask, num_steps):
        """Renoise only the masked token positions and transport them back to an
        endpoint while the rest stay frozen. Needs ``pertoken_alpha`` training.
        mask (L,) or (B, L): 1 = regenerate, 0 = keep; observed positions come
        back bit-identical to x_ids."""
        self.backbone.eval()
        V, L = self.vocab_size, self.num_tokens
        device = self.device
        x_ids = x_ids.to(device)
        B = x_ids.shape[0]
        X = F.one_hot(x_ids, V).to(self.dtype)
        m = mask.to(device)
        if m.dim() == 1:
            m = m.view(1, L).expand(B, L)
        m_bool = m > 0.5
        m = m.to(self.dtype).unsqueeze(-1)
        z = self.noise_scale * torch.randn(B, L, V, device=device,
                                           dtype=self.dtype)
        X = (1.0 - m) * X + m * z                                # renoise masked only
        t_net = torch.zeros(B, device=device)

        if self.parameterization == 'endpoint':
            t_grid = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
            for i in range(num_steps):
                t_curr = t_grid[i]
                X_pred = self._pred_probs(self.forward_net(X, t_net))
                if i == num_steps - 1:
                    X = (1.0 - m) * X + m * X_pred
                    break
                dt = t_grid[i + 1] - t_grid[i]
                v = self._vel_ratio(t_curr) * (X_pred - X)
                X = X + dt * v * m                              # update masked only
        else:
            dt = self.field_horizon / num_steps
            for _ in range(num_steps):
                X = X + dt * self.forward_net(X, t_net) * m
            if self._content_pad_id is not None:
                X = X.clone()
                X[..., self._content_pad_id] = self.neg_infinity

        ids = X.argmax(dim=-1)
        return torch.where(m_bool, ids, x_ids)                  # freeze observed

    @torch.no_grad()
    def generate_autoregressive(self, num_samples, block_size=None,
                                steps_per_block=None, prefix_tokens=None,
                                prefix_lengths=None):
        """Commit the answer left-to-right in blocks, each denoised given the
        clean prefix and already-committed blocks (noise-schedule ar). Needs
        ``pertoken_schedule='ar'`` training."""
        V, L = self.vocab_size, self.num_tokens
        device = self.device
        B = num_samples
        sc = self.config.sampling
        block_size = int(block_size or getattr(sc, 'ar_block_size', 32))
        steps_per_block = int(
            steps_per_block or getattr(sc, 'ar_steps_per_block', 8))
        prefix_mask, prefix_oh = self._build_prefix(
            B, prefix_tokens, prefix_lengths, device)

        X = self.noise_scale * torch.randn(B, L, V, device=device,
                                           dtype=self.dtype)
        if prefix_mask is not None:
            X = torch.where(prefix_mask, prefix_oh, X)
            committed = prefix_mask.clone()
            start = int(prefix_lengths.min())
        else:
            committed = torch.zeros(B, L, 1, dtype=torch.bool, device=device)
            start = 0
        pos = torch.arange(L, device=device).view(1, L, 1)
        t_net = torch.zeros(B, device=device)

        s = start
        while s < L:
            in_block = (pos >= s) & (pos < s + block_size)
            active = in_block & (~committed)
            am = active.to(self.dtype)
            if self.parameterization == 'endpoint':
                t_grid = torch.linspace(0.0, 1.0, steps_per_block + 1,
                                        device=device)
                for i in range(steps_per_block):
                    X_pred = self._pred_probs(self.forward_net(X, t_net))
                    if i == steps_per_block - 1:
                        X = (1.0 - am) * X + am * X_pred
                        break
                    dt = t_grid[i + 1] - t_grid[i]
                    v = self._vel_ratio(t_grid[i]) * (X_pred - X)
                    X = X + dt * v * am
                    if prefix_mask is not None:
                        X = torch.where(prefix_mask, prefix_oh, X)
            else:
                dt = self.field_horizon / steps_per_block
                for _ in range(steps_per_block):
                    X = X + dt * self.forward_net(X, t_net) * am
                    if prefix_mask is not None:
                        X = torch.where(prefix_mask, prefix_oh, X)
            # commit the block to its argmax one-hot (clean context downstream)
            ids = X.argmax(dim=-1)
            X = torch.where(active, F.one_hot(ids, V).to(self.dtype), X)
            committed = committed | active
            s += block_size
        if self._content_pad_id is not None:
            X = X.clone()
            X[..., self._content_pad_id] = self.neg_infinity
        return X.argmax(dim=-1)


class ATM(BTMBase):
    """Autonomous transport map T on token sequences (Algorithm 2). Learns a
    time-independent T: R^V -> R^V constant along the linear interpolant and
    fixing the data endpoints; prefix pinned clean with zero tangent. Generation
    is one-shot x1 ~ T(z | prefix). Self-consistency target is the autonomous
    directional derivative T_hat = T(I) + Idot . grad T(I) via forward-mode ad;
    at the fixed point d/dt T(I_t)=0."""

    _force_single_step = True

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        # the transport map is time-independent; force the constant time token
        # regardless of the algo.autonomous flag.
        self.backbone.autonomous = True
        self.boundary_lambda = float(
            getattr(config.algo, 'boundary_lambda', 1.0))
        # 0 turns the transport loss off and skips the jvp entirely
        self.transport_lambda = float(
            getattr(config.algo, 'transport_lambda', 1.0))

        # all-time endpoint anchor (anti-collapse): pins T(I_t) -> x1 for every
        # t >= anchor_t_min, not just the t=1 boundary.
        self.anchor_lambda = float(getattr(config.algo, 'anchor_lambda', 0.0))
        self.anchor_t_min = float(getattr(config.algo, 'anchor_t_min', 0.0))

        # repair (rebuttals/iteration_convergence_plan.md, M1): apply the map to
        # its own soft predictions and pin the result to x1 for t >= repair_t_min
        self.repair_lambda = float(getattr(config.algo, 'repair_lambda', 0.0))
        self.repair_depth = int(getattr(config.algo, 'repair_depth', 1))
        repair_t_min = getattr(config.algo, 'repair_t_min', None)
        self.repair_t_min = (self.anchor_t_min if repair_t_min is None
                             else float(repair_t_min))
        if self.repair_lambda > 0 and not self.pertoken_alpha:
            raise ValueError('repair_lambda needs pertoken_alpha=true')

        # minibatch ot coupling: pair each gaussian latent z with a nearby data
        # endpoint x1 (emd on ||z - x1||^2), removing the regression-to-the-mean
        # that caps one-shot quality.
        self.ot_coupling = bool(getattr(config.algo, 'ot_coupling', False))

        # endpoint supervision for the boundary/anchor terms. 'mse' regresses T
        # toward the one-hot x1; 'ce' treats T as logits (sharper).
        self.endpoint_loss = str(getattr(config.algo, 'endpoint_loss', 'mse'))
        assert self.endpoint_loss in ('mse', 'ce', 'adaptive', 'ce_adaptive')

        # self-consistency form: 'mse' squared error to the detached pred+jvp
        # teacher; 'ce' soft cross-entropy to it (same jvp->0 fixed point).
        self.consistency_loss = str(
            getattr(config.algo, 'consistency_loss', 'mse'))
        assert self.consistency_loss in ('mse', 'ce', 'adaptive', 'ce_adaptive')
        # adaptive loss: detached focal reweighting w=(delta_sq+c)^-p on the
        # squared-error terms. transport p weights consistency, endpoint p the
        # boundary/anchor terms.
        self.transport_adaptive_p = float(
            getattr(config.algo, 'transport_adaptive_p', 1.0))
        self.endpoint_adaptive_p = float(
            getattr(config.algo, 'endpoint_adaptive_p', 0.5))
        self.adaptive_c = float(getattr(config.algo, 'adaptive_c', 1.0))

        # semigroup / idempotency penalty pulling T(I_t) toward the detached
        # second map application sg(T^2(I_t)) (the generation-time op X<-T(X)): a
        # finite complement to the infinitesimal jvp self-consistency; both hold
        # at the fixed point. added with semigroup_lambda (0 = off).
        self.semigroup_loss = str(getattr(config.algo, 'semigroup_loss', 'ce'))
        assert self.semigroup_loss in ('mse', 'ce', 'adaptive', 'ce_adaptive')
        self.semigroup_lambda = float(
            getattr(config.algo, 'semigroup_lambda', 0.0))
        self.semigroup_adaptive_p = float(
            getattr(config.algo, 'semigroup_adaptive_p', 1.0))
        # self-stopping interpolant: alpha_t=(1-t)^a with a>1, so the interpolant
        # velocity vanishes at the data manifold (t->1).
        self.self_stopping = bool(getattr(config.algo, 'self_stopping', False))

        # edm-style learned loss weighting (karras edm2): rescale the squared-
        # error consistency/anchor terms as delta_sq/exp(w(t)) + w(t). only the
        # mse/adaptive forms (ce stays unweighted). build a weight net only for
        # squared-error terms (ce terms would leave unused params -> ddp aborts).
        self.learned_weighting = bool(
            getattr(config.algo, 'learned_weighting', False))
        self.consistency_weight_net = None
        self.anchor_weight_net = None
        if self.learned_weighting:
            if self.consistency_loss not in ('ce', 'ce_adaptive'):
                self.consistency_weight_net = LossWeightingNetwork()
            if self.endpoint_loss not in ('ce', 'ce_adaptive'):
                self.anchor_weight_net = LossWeightingNetwork()

        # gradient-adaptive weighting (gradnorm-style): rescale a loss term so
        # its output-layer grad norm matches another term's (weight = ||grad
        # num|| / (||grad denom|| + eps), detached). training-only (needs grad).
        self.gradient_adaptive_weighting = bool(
            getattr(config.algo, 'gradient_adaptive_weighting', False))
        # apply_to may be a single term or a list; each is rescaled to the
        # numerator (reference) term's grad norm. the numerator keeps weight 1.
        apply_to = getattr(config.algo, 'gaw_apply_to', 'transport')
        if isinstance(apply_to, (list, omegaconf.ListConfig)):
            self.gaw_apply_to = [str(a) for a in apply_to]
        else:
            self.gaw_apply_to = str(apply_to)
        self.gaw_numerator = str(getattr(config.algo, 'gaw_numerator', 'endpoint'))
        self.gaw_eps = float(getattr(config.algo, 'gaw_eps', 1e-8))
        cmin = getattr(config.algo, 'gaw_clamp_min', None)
        cmax = getattr(config.algo, 'gaw_clamp_max', None)
        self.gaw_clamp_min = None if cmin is None else float(cmin)
        self.gaw_clamp_max = None if cmax is None else float(cmax)
        self._gaw_param_cache = None

        # joint moment-matching: match the one-shot generation's feature-space
        # n-gram moments to the data's precomputed M_data, injecting the token-
        # token joint signal the per-position terms lack. needs M_data from
        # scripts/precompute_joint_mdata.py.
        self.joint_lambda = float(getattr(config.algo, 'joint_lambda', 0.0))
        if self.joint_lambda > 0:
            self.joint_offsets = [int(o) for o in
                                  getattr(config.algo, 'joint_offsets', [1])]
            d = int(getattr(config.algo, 'joint_proj_dim', 128))
            seed = int(getattr(config.algo, 'joint_proj_seed', 0))
            g = torch.Generator().manual_seed(seed)
            P = torch.randn(self.vocab_size, d, generator=g) / (d ** 0.5)
            self.register_buffer('joint_proj', P, persistent=False)
            md = torch.load(config.algo.joint_mdata_path, map_location='cpu')
            assert [int(o) for o in md['offsets']] == self.joint_offsets, \
                'M_data offsets do not match joint_offsets'
            assert md['proj_dim'] == d and md['proj_seed'] == seed, \
                'M_data projection (dim/seed) does not match config'
            assert md['vocab_size'] == self.vocab_size, \
                'M_data vocab_size does not match tokenizer'
            self.register_buffer('joint_mdata', md['M_data'].float(),
                                 persistent=False)

        # token-type importance weighting (gsm8k code loss, phase 1): reweight
        # the per-token map loss by token role. execution-critical code tokens
        # get token_code_weight, the docstring region token_docstring_weight,
        # words/pad stay 1.0. renormalized to mean 1 over the answer region so
        # the loss magnitude (and quality_lambda's meaning) is unchanged.
        self.token_type_weight = bool(
            getattr(config.algo, 'token_type_weight', False))
        # phi can reuse the same weight (quality_token_type_weight, refine only);
        # build the buffers if either the map or phi uses them.
        _need_tok_w = self.token_type_weight or bool(
            getattr(config.algo, 'quality_token_type_weight', False))
        if _need_tok_w:
            import btm_lm.token_weights as _tw
            code_w = float(getattr(config.algo, 'token_code_weight', 2.0))
            self.token_docstring_weight = float(
                getattr(config.algo, 'token_docstring_weight', 0.3))
            base, quote = _tw.build_token_type_weights(
                self.tokenizer, self.vocab_size, code_w)
            self.register_buffer('_tok_base_w', base, persistent=False)
            self.register_buffer('_tok_quote_ind', quote, persistent=False)

        # self-distillation: train the one-shot map to reproduce the output of
        # the multi-round refinement sampler run under frozen (teacher) weights
        # from the SAME noise draw. unlike ril's map_ce against x0, the target
        # here is a deterministic function of z, so the objective's optimum is
        # the teacher map rather than the unconditional marginal.
        ac = config.algo
        self.self_distill = bool(getattr(ac, 'self_distill', False))
        self.distill_lambda = float(getattr(ac, 'distill_lambda', 1.0))
        self.distill_teacher_rounds = int(
            getattr(ac, 'distill_teacher_rounds', 8))
        self.distill_student_rounds = int(
            getattr(ac, 'distill_student_rounds', 1))
        dt = getattr(ac, 'distill_threshold', 0.9)
        self.distill_threshold = None if dt is None else float(dt)
        # progressive mode: start each step from a partially-committed state at a
        # random depth instead of pure noise, so the student's one round matches
        # the teacher's two at the same commit budget.
        self.distill_depth_sampling = bool(
            getattr(ac, 'distill_depth_sampling', False))
        self.distill_teacher_ema = bool(getattr(ac, 'distill_teacher_ema', True))
        # pin the teacher to a fixed checkpoint. required for any run that can
        # resume: lightning restores the student's weights before on_train_start,
        # so building the teacher from self.backbone would silently re-anchor it
        # to the student on every restart, turning a fixed distillation target
        # into a bootstrapping one. null keeps the warm-start weights.
        tp = getattr(ac, 'distill_teacher_path', None)
        self.distill_teacher_path = None if not tp else str(tp)
        # iterated distillation: refresh the frozen teacher every N steps instead
        # of pinning it forever. within a window the target is fixed, which is
        # the property that keeps the constant map expensive; across windows the
        # teacher tracks the improving student and the compression compounds.
        # 0 = never refresh = the pinned-teacher behaviour, unchanged.
        self.distill_teacher_refresh = int(
            getattr(ac, 'distill_teacher_refresh', 0))
        self.distill_refresh_ema = bool(getattr(ac, 'distill_refresh_ema', True))
        # hold the distillation term off until the map is worth distilling. with
        # no teacher checkpoint the teacher IS the student, so before this gate
        # the target is a near-random map's k-round output, which is the
        # configuration that collapsed the trajectory arms. 0 = on from step 0.
        self.distill_start_step = int(getattr(ac, 'distill_start_step', 0))
        self.distill_warmup_steps = int(getattr(ac, 'distill_warmup_steps', 0))
        # depths of the teacher's chain at which to supervise the student. null
        # means [0] only, the pure one-shot arm. a list supervises every listed
        # intermediate state against the SAME teacher final answer, so the map
        # learns to jump to the answer from anywhere on the trajectory, not only
        # from pure noise.
        # soft targets: match softmax(T(x_last)/tau), the teacher's LAST map
        # application, instead of the one-hot token it committed. false = hard
        # ce, unchanged. distill_temp is the dial: tau -> 0 recovers the hard
        # target exactly, tau > 1 flattens it and hands the student the teacher's
        # runners-up, which is the entropy the hard target discards.
        self.distill_soft = bool(getattr(ac, 'distill_soft', False))
        self.distill_temp = float(getattr(ac, 'distill_temp', 1.0))
        if self.distill_soft and self.distill_temp <= 0:
            raise ValueError('distill_temp must be > 0')
        # how the teacher builds the states the student is supervised on.
        # 'commit' is the sampler's rollout: argmax, freeze, dense elsewhere, so
        # deeper states carry hard committed context. 'remap' is the dense ladder
        # X <- softmax(T(X)) with nothing committed and nothing frozen, so the
        # depths differ only by how many map applications they have seen. the
        # pair isolates whether committed context is what buys the compression.
        self.distill_chain = str(getattr(ac, 'distill_chain', 'commit'))
        if self.distill_chain not in ('commit', 'remap'):
            raise ValueError('distill_chain must be commit|remap')
        # 0 = off, which is the default and reproduces every run before this
        # knob existed. see the yaml for why the commit chain wants it.
        self.distill_rollout_rep_pen = float(
            getattr(ac, 'distill_rollout_rep_pen', 0.0))
        if self.distill_rollout_rep_pen < 0:
            raise ValueError('distill_rollout_rep_pen must be >= 0')
        if self.distill_chain == 'remap' and self.distill_depth_sampling:
            raise ValueError(
                'distill_depth_sampling rolls the start state with the commit '
                'sampler, which is not on the remap chain; use one or the other')
        dd = getattr(ac, 'distill_depths', None)
        self.distill_depths = None if dd is None else sorted({int(d) for d in dd})
        self.distill_depth_mode = str(getattr(ac, 'distill_depth_mode', 'one'))
        if self.distill_depth_mode not in ('all', 'one'):
            raise ValueError('distill_depth_mode must be all|one')
        if self.self_distill and self.distill_depths is not None:
            bad = [d for d in self.distill_depths
                   if d < 0 or d >= self.distill_teacher_rounds]
            if bad:
                raise ValueError(
                    f'distill_depths {bad} outside [0, '
                    f'{self.distill_teacher_rounds - 1}]: the floor commits every '
                    f'cell on the last round, so depth '
                    f'{self.distill_teacher_rounds} has an empty loss mask')

        # trajectory curriculum (the ril-integrated arm). one chain per step, each
        # row supervised at its OWN depth, matched to that chain's own commit-time
        # decisions. no teacher module: the target is the model's own map after
        # deeper refinement, detached. deep -> shallow is what keeps it from being
        # degenerate self-agreement.
        self.distill_traj = bool(getattr(ac, 'distill_traj', False))
        self.distill_traj_lambda = float(getattr(ac, 'distill_traj_lambda', 0.5))
        self.distill_traj_rounds = int(getattr(ac, 'distill_traj_rounds', 8))
        self.distill_traj_hard = bool(getattr(ac, 'distill_traj_hard', False))
        # renoise un-committed cells between rollout rounds. false keeps the
        # coupled draw so the ot pairing to x0 survives the whole rollout; true
        # matches the sampler's refinement_fresh_noise=true and destroys it.
        self.traj_fresh_noise = bool(getattr(ac, 'traj_fresh_noise', True))
        # commit rule for the chain. 'conf' is the sampler's own rule (on-policy,
        # commits can be wrong). 'oracle' is rilD's: rank cells by the map's
        # probability ON x0 so the retained context is correct by construction.
        # oracle needs a meaningful x0 pairing, so it applies only to the coupled
        # rows; the independent-noise rows always fall back to confidence.
        self.distill_traj_commit = str(
            getattr(ac, 'distill_traj_commit', 'conf'))
        if self.distill_traj_commit not in ('conf', 'oracle'):
            raise ValueError('distill_traj_commit must be conf|oracle')
        # which token lands in an oracle-committed cell. rilD commits x1.
        self.distill_traj_commit_token = str(
            getattr(ac, 'distill_traj_commit_token', 'x1'))
        if self.distill_traj_commit_token not in ('x1', 'argmax'):
            raise ValueError('distill_traj_commit_token must be x1|argmax')
        # explicit set of rollout depths to supervise. 'all' stacks every listed
        # depth (grad batch len(depths)*B, rilD's ril_oracle_depths=all); 'one'
        # keeps one random listed depth per row so the grad batch stays B.
        dl = getattr(ac, 'distill_traj_depths', None)
        self.distill_traj_depths = (None if dl is None
                                    else sorted({int(d) for d in dl}))
        self.distill_traj_depth_mode = str(
            getattr(ac, 'distill_traj_depth_mode', 'one'))
        if self.distill_traj_depth_mode not in ('all', 'one'):
            raise ValueError('distill_traj_depth_mode must be all|one')
        # weight on the ce against x0 at the same states. this is ril's own loss;
        # 0 gives pure self-consistency with no rollout data term.
        self.traj_data_lambda = float(getattr(ac, 'traj_data_lambda', 0.0))
        # curriculum: fraction of rows whose noise is drawn INDEPENDENTLY (the
        # inference distribution) rather than ot-coupled to x0. ramps up so the
        # map is coherent before it is asked to agree with itself on free noise.
        self.distill_mix_start_step = int(
            getattr(ac, 'distill_mix_start_step', 0))
        self.distill_mix_warmup_steps = int(
            getattr(ac, 'distill_mix_warmup_steps', 0))
        self.distill_mix_final = float(getattr(ac, 'distill_mix_final', 0.5))
        # weight warmup, separate from the coupled/uncoupled mix ramp. from
        # scratch the map is near-random for a long while, its rollout is
        # meaningless, and pulling it toward agreement with its own noise is
        # exactly the constant-map attractor with no good solution to hold it.
        # hold the term off until the map produces coherent text, then ramp.
        self.distill_traj_start_step = int(
            getattr(ac, 'distill_traj_start_step', 0))
        self.distill_traj_warmup_steps = int(
            getattr(ac, 'distill_traj_warmup_steps', 0))
        if self.distill_traj:
            if not 0.0 <= self.distill_mix_final <= 1.0:
                raise ValueError('distill_mix_final must be in [0, 1]')
            if self.distill_traj_depths is not None:
                bad = [d for d in self.distill_traj_depths
                       if d < 0 or d >= self.distill_traj_rounds]
                if bad:
                    # the floor commits every remaining cell on the last round,
                    # so a state at depth == rounds is fully frozen and its loss
                    # mask is empty: those rows would train on nothing.
                    raise ValueError(
                        f'distill_traj_depths {bad} are outside '
                        f'[0, {self.distill_traj_rounds - 1}]. depth '
                        f'{self.distill_traj_rounds} is fully committed (empty '
                        f'mask); raise distill_traj_rounds to supervise it')
            # with a rollout data term, coupled rows are the only thing anchoring
            # the target to real data, so some must always survive.
            if self.traj_data_lambda > 0 and self.distill_mix_final >= 1.0:
                raise ValueError(
                    'distill_mix_final must be < 1 when traj_data_lambda > 0: '
                    'an all-uncoupled batch has no data anchor')
            if bool(getattr(ac, 'refinement_in_loop', False)) or bool(
                    getattr(ac, 'ril_oracle', False)):
                raise ValueError(
                    'distill_traj subsumes the ril rollout supervision; set '
                    'traj_data_lambda instead of enabling ril alongside it')
        if self.self_distill and self.distill_traj:
            raise ValueError('self_distill and distill_traj are separate arms; '
                             'enable exactly one')
        if self.self_distill and self.distill_student_rounds < 1:
            raise ValueError('distill_student_rounds must be >= 1')
        self._distill_teacher = []

    def _token_weight(self, x0, active):
        """Per-token (B, L) loss weight from token type + docstring region,
        renormalized to mean 1 over the active (answer) tokens."""
        w = self._tok_base_w[x0]
        if self.token_docstring_weight != 1.0:
            # docstring = tokens between the 1st and 2nd triple-quote (cumsum==1).
            cum = self._tok_quote_ind[x0].long().cumsum(dim=1)
            doc = (cum == 1) & active.bool()
            w = torch.where(doc, w.new_full((), self.token_docstring_weight), w)
        af = active.float()
        mean = (w * af).sum() / af.sum().clamp(min=1)
        return w / mean.clamp(min=1e-6)

    def _extra_loss(self, x0):
        if self.joint_lambda <= 0:
            return None
        jl = self._joint_loss(x0)
        self.log('train/joint_loss', jl.detach(), sync_dist=True)
        return self.joint_lambda * jl

    @torch.enable_grad()
    def _joint_loss(self, x0):
        """Feature-space n-gram moment matching on the one-shot generation:
        mean_offset ||E[f_j f_{j+d}] - M_data[d]||^2 / ||M_data[d]||^2 with f =
        softmax(T(z)) @ P. fresh uncoupled noise z matches inference; collapse ->
        rank-1 moment -> large penalty, so the term is anti-collapse too."""
        B, L = x0.shape
        z = self.noise_scale * torch.randn(
            B, L, self.vocab_size, device=self.device, dtype=self.dtype)
        zeros = torch.zeros(B, device=self.device)
        logits = self.forward_net(z, zeros)
        if self._content_pad_id is not None:
            logits = logits.clone()
            logits[..., self._content_pad_id] = self.neg_infinity
        Xhat = logits.softmax(dim=-1)
        f = Xhat.float() @ self.joint_proj
        terms = []
        for i, delta in enumerate(self.joint_offsets):
            fa = f[:, :-delta].reshape(-1, f.shape[-1])
            fb = f[:, delta:].reshape(-1, f.shape[-1])
            m_model = (fa.t() @ fb) / fa.shape[0]
            md = self.joint_mdata[i]
            terms.append(((m_model - md) ** 2).sum()
                         / (md ** 2).sum().clamp_min(1e-8))
        return torch.stack(terms).mean()

    def _extra_parameters(self):
        params = []
        if self.consistency_weight_net is not None:
            params += list(self.consistency_weight_net.parameters())
        if self.anchor_weight_net is not None:
            params += list(self.anchor_weight_net.parameters())
        return params

    def on_train_start(self):
        super().on_train_start()
        # build the teacher here, after the pending ema state is applied, so it
        # carries the weights eval measures. it is built fresh + load_state_dict
        # rather than deepcopy'd: the consistency jvp leaves functorch dual
        # tensors cached on the live backbone (the sanity-check val is enough to
        # do it), and deepcopy of those raises "Cannot access storage of
        # TensorWrapper". state_dict holds only the registered params, which
        # stay real tensors.
        if self.self_distill and not self._distill_teacher:
            teacher = BTMDIT(self.config, vocab_size=self.vocab_size)
            teacher.autonomous = self.backbone.autonomous
            # the numbers this distills toward (c2fin nfe-8 = 69.8 @ 4.013) were
            # measured under ema weights, so the teacher must use them too.
            if self.distill_teacher_path:
                ck = torch.load(self.distill_teacher_path, map_location='cpu',
                                weights_only=False)
                pre = 'backbone.'
                teacher.load_state_dict({
                    k[len(pre):]: v for k, v in ck['state_dict'].items()
                    if k.startswith(pre)})
                shadow = (ck.get('ema') or {}).get('shadow_params')
                if self.distill_teacher_ema and shadow is not None:
                    for p, s in zip(teacher.parameters(), shadow):
                        p.data.copy_(s.data.to(p.data.device))
            else:
                teacher.load_state_dict(self.backbone.state_dict())
                if self.distill_teacher_ema and self.ema is not None:
                    self.ema.copy_to(teacher.parameters())
            teacher = teacher.to(self.device).eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            self._distill_teacher.append(teacher)

    def on_train_batch_end(self, *args, **kwargs):
        super().on_train_batch_end(*args, **kwargs)
        self._maybe_refresh_teacher()

    @torch.no_grad()
    def _maybe_refresh_teacher(self):
        """Iterated distillation: copy the student into the frozen teacher every
        distill_teacher_refresh steps. 0 disables it entirely.

        Called from on_train_batch_end, NOT from inside the loss: reading
        state_dict is only safe where no autograd transform is active, and the
        consistency jvp is exactly such a transform. That is the same hazard
        that produced the original "Cannot access storage of TensorWrapper".
        The copy is in place, so the teacher module is never reallocated."""
        if (not self.self_distill or self.distill_teacher_refresh <= 0
                or not self._distill_teacher):
            return
        if int(self.global_step) % self.distill_teacher_refresh != 0:
            return
        teacher = self._distill_teacher[0]
        if self.distill_refresh_ema and self.ema is not None:
            # NOT ema.copy_to: it drops every param with requires_grad=false,
            # and on_train_start froze all of them, so copy_to silently refreshes
            # nothing and the teacher stays pinned at its build-time weights.
            for s_param, p in zip(self.ema.shadow_params, teacher.parameters()):
                p.data.copy_(s_param.data)
        else:
            teacher.load_state_dict(self.backbone.state_dict())
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    def _teacher_net(self):
        """Frozen copy of the map, built once in on_train_start and refreshed
        only on the distill_teacher_refresh schedule. Held in a plain list so it
        is not a registered submodule: it must stay out of self.parameters()
        (the optimizer), _get_parameters() (the ema set) and state_dict(), so
        distilled checkpoints stay loadable by every existing eval script."""
        if not self._distill_teacher:
            raise RuntimeError(
                'self_distill teacher is missing; on_train_start did not run')
        return self._distill_teacher[0]

    def _self_distill_loss(self, x0, valid, prompt_len=None):
        """CE of the student's one-shot map against the teacher sampler's output
        from the same noise draw.

        direct mode (distill_depth_sampling=false, S=1, T=8) starts both at pure
        noise: the teacher commits every cell, so the student is supervised on
        the whole sequence. progressive mode starts both from a state rolled r
        rounds forward under the student's own budget S, where the student's one
        round at rounds_left=S-r commits the same cell count as the teacher's two
        rounds at rounds_left=2(S-r)."""
        B, L, V = x0.shape[0], self.num_tokens, self.vocab_size
        dev = self.device
        S = self.distill_student_rounds
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        prefix_oh = None

        X = self.noise_scale * torch.randn(B, L, V, device=dev, dtype=self.dtype)
        frozen = torch.zeros(B, L, dtype=torch.bool, device=dev)
        if prefix_mask is not None:
            prefix_oh = F.one_hot(x0, V).to(self.dtype)
            X = torch.where(prefix_mask.unsqueeze(-1), prefix_oh, X)
            frozen = frozen | prefix_mask

        # progressive: advance to a random depth under the student's own weights.
        if self.distill_depth_sampling and S > 1:
            r = int(torch.randint(0, S, ()))
            if r > 0:
                X, frozen, _ = self._refine_from(
                    X, frozen, S, r_stop=r,
                    threshold=self.distill_threshold, fresh_noise=False,
                    prefix_mask=prefix_mask, prefix_oh=prefix_oh)

        # teacher: same state, frozen weights, no renoise so the target is a
        # function of X alone. snapshots every supervised depth on the way and
        # returns the logits of its LAST map application, T(x_last).
        depth_list = ([0] if self.distill_depths is None
                      else self.distill_depths)
        chain = (self._teacher_chain_remap if self.distill_chain == 'remap'
                 else self._teacher_chain)
        snaps, t_frozen, y, t_last = chain(
            X, frozen, self.distill_teacher_rounds, depth_list,
            prefix_mask, prefix_oh)

        # assemble the supervised states. 'all' stacks every depth (grad batch
        # len(depths)*B); 'one' keeps a random listed depth per row (batch B).
        ds = sorted(snaps)
        if len(ds) == 1:
            X_sel = snaps[ds[0]][0]
            f_sel = snaps[ds[0]][1]
            rows = torch.arange(B, device=dev)
        elif self.distill_depth_mode == 'all':
            X_sel = torch.cat([snaps[d][0] for d in ds], 0)
            f_sel = torch.cat([snaps[d][1] for d in ds], 0)
            rows = torch.arange(B, device=dev).repeat(len(ds))
        else:
            pick = torch.randint(0, len(ds), (B,), device=dev)
            ar = torch.arange(B, device=dev)
            X_sel = torch.stack([snaps[d][0] for d in ds], 0)[pick, ar]
            f_sel = torch.stack([snaps[d][1] for d in ds], 0)[pick, ar]
            rows = ar

        # student: one grad forward over the (possibly stacked) states.
        out = self.forward_net(X_sel, torch.zeros(X_sel.shape[0], device=dev))

        # every supervised cell is one the teacher decided and the state had not
        # yet committed, so the target is the teacher's final answer everywhere.
        # on the remap chain nothing ever freezes, so f_sel carries the prefix
        # only and t_frozen is all-true: every valid answer cell is supervised.
        mask = valid[rows].bool() & t_frozen[rows] & (~f_sel)
        if prefix_mask is not None:
            mask = mask & (~prefix_mask[rows])
        maskf = mask.float()
        denom = maskf.sum().clamp(min=1)
        if self.distill_soft:
            ce = self._soft_ce(out, t_last[rows])
        else:
            ce = F.cross_entropy(out.transpose(-1, -2), y[rows],
                                 reduction='none')
        return (ce * maskf).sum() / denom

    def _soft_ce(self, student_logits, teacher_logits, tau=None):
        """Per-cell cross-entropy against the teacher's tempered final
        distribution, H(softmax(T(x_last)/tau), softmax(student/tau)) * tau^2.

        The hard path is the tau -> 0 limit of this (the teacher's distribution
        collapses onto its argmax), so distill_temp is the dial between the two:
        hard CE is mode-seeking, which is the mechanism that costs entropy
        (247.1 @ 4.115 -> 112.0 @ 3.950 on the direct arm) and compounds across
        teacher refreshes. tau^2 is the standard KD rescaling that keeps the
        gradient magnitude comparable across tau. Constant in the student, so
        the logged value carries the teacher's entropy and does not go to 0."""
        tau = self.distill_temp if tau is None else float(tau)
        t = teacher_logits.float() / tau
        if self._content_pad_id is not None:
            # match the sampler, which zeroes the pad probability (algo.py:2387)
            t = t.clone()
            t[..., self._content_pad_id] = self.neg_infinity
        tgt = t.softmax(dim=-1)
        logp = (student_logits.float() / tau).log_softmax(dim=-1)
        return -(tgt * logp).sum(dim=-1) * (tau ** 2)

    @torch.no_grad()
    def _teacher_chain(self, X, frozen, num_rounds, depth_list, prefix_mask,
                       prefix_oh):
        """Run the teacher's commit loop from X, snapshotting the state entering
        each depth in depth_list, and return (snaps, final_frozen, final_ids,
        last_logits).

        fresh_noise is off throughout, so the whole trajectory and its answer are
        a deterministic function of the initial X. Every snapshot is a state ON
        the teacher's own path to that answer, which is what lets all of them be
        supervised against the same target. last_logits is None unless
        distill_soft is on; when it is, it holds T(x_last), the logits of the
        final map application, whose argmax on the still-uncommitted cells is
        exactly the answer the hard target uses."""
        net = self._teacher_net()
        want = set(depth_list)
        snaps = {}
        buf = (torch.zeros_like(X) if self.distill_soft else None)
        cur_X, cur_f = X, frozen
        prev = 0
        for d in sorted(want):
            if d > prev:
                cur_X, cur_f, _ = self._refine_from(
                    cur_X, cur_f, num_rounds, r_stop=d - prev,
                    start_round=prev, threshold=self.distill_threshold,
                    fresh_noise=False, prefix_mask=prefix_mask,
                    prefix_oh=prefix_oh, net=net, last_logits=buf,
                    rep_pen=self.distill_rollout_rep_pen)
                prev = d
            snaps[d] = (cur_X.clone(), cur_f.clone())
        # finish the chain from the deepest snapshot to get the answer
        _, t_frozen, y = self._refine_from(
            cur_X, cur_f, num_rounds, r_stop=num_rounds - prev,
            start_round=prev, threshold=self.distill_threshold,
            fresh_noise=False, prefix_mask=prefix_mask, prefix_oh=prefix_oh,
            net=net, last_logits=buf,
            rep_pen=self.distill_rollout_rep_pen)
        return snaps, t_frozen, y, buf

    @torch.no_grad()
    def _teacher_chain_remap(self, X, frozen, num_rounds, depth_list,
                             prefix_mask, prefix_oh):
        """Dense teacher chain: X <- softmax(T(X)), no commit, no renoise, which
        is the state a num_steps>1 sampler run actually feeds the map
        (_ril_remap_rollout runs the same loop). Returns the same 4-tuple as
        _teacher_chain.

        Nothing here is ever decoded to argmax, so nothing freezes and every
        valid answer cell is supervised: the depths differ only by how many map
        applications they have seen, where the commit chain's depths differ by
        how much hard context they carry. The target is T(x_last), the last
        application's logits, so the early depths are matched to the deepest one
        without any of them being decoded."""
        net = self._teacher_net()
        zeros = torch.zeros(X.shape[0], device=X.device)
        want = set(depth_list)
        snaps = {}
        cur, out = X, None
        for d in range(num_rounds):
            if d in want:
                snaps[d] = (cur.clone(), frozen)
            out = net(cur, zeros)
            cur = out.softmax(dim=-1)
            if prefix_mask is not None:
                cur = torch.where(prefix_mask.unsqueeze(-1), prefix_oh, cur)
        # the hard target on this chain is the same distribution's argmax, pad
        # suppressed as the sampler does at its final decode.
        probs = out.softmax(dim=-1)
        if self._content_pad_id is not None:
            probs = probs.clone()
            probs[..., self._content_pad_id] = 0.0
        return snaps, torch.ones_like(frozen), probs.argmax(dim=-1), out

    def _distill_weight(self):
        """distill_lambda after the start gate and linear warmup."""
        st = int(self.global_step)
        if st < self.distill_start_step:
            return 0.0
        if self.distill_warmup_steps <= 0:
            return self.distill_lambda
        f = (st - self.distill_start_step) / self.distill_warmup_steps
        return self.distill_lambda * min(1.0, max(0.0, f))

    def _traj_weight(self):
        """consistency weight after the start-step gate and linear warmup."""
        st = int(self.global_step)
        if st < self.distill_traj_start_step:
            return 0.0
        if self.distill_traj_warmup_steps <= 0:
            return self.distill_traj_lambda
        f = (st - self.distill_traj_start_step) / self.distill_traj_warmup_steps
        return self.distill_traj_lambda * min(1.0, max(0.0, f))

    def _traj_mix_fraction(self):
        """curriculum ramp: fraction of rows drawn from independent noise."""
        s = int(self.global_step)
        if s < self.distill_mix_start_step:
            return 0.0
        if self.distill_mix_warmup_steps <= 0:
            return self.distill_mix_final
        f = (s - self.distill_mix_start_step) / self.distill_mix_warmup_steps
        return self.distill_mix_final * min(1.0, max(0.0, f))

    @torch.no_grad()
    def _traj_chain_multi(self, x0, prompt_len, num_rounds, depth_list, coupled):
        """One chain, snapshotted at every depth in ``depth_list``.

        Returns (X_sel, frozen_sel, q, rows) where X_sel/frozen_sel are stacked
        over depths (len(depth_list) * B rows in 'all' mode, B in 'one'), q is
        per ORIGINAL row (the commit-time target is a property of the chain, not
        of the depth, so it is not duplicated), and rows indexes back into the
        batch for x0 / valid / coupled lookups.

        With distill_traj_commit='oracle' the commit ranking is the map's
        probability ON x0 (rilD's rule), so retained context is correct by
        construction. Note q still records the map's own softmax row at commit
        time, NOT the committed token: if it recorded the token, an oracle chain
        would commit x0 and the consistency target would collapse into the data
        ce, leaving no self-consistency signal at all."""
        B, L, V = x0.shape[0], self.num_tokens, self.vocab_size
        dev = self.device
        oracle = self.distill_traj_commit == 'oracle'
        X = self.noise_scale * torch.randn(B, L, V, device=dev, dtype=self.dtype)
        if self.ot_coupling and bool(coupled.any()):
            idx = coupled.nonzero(as_tuple=True)[0]
            if idx.numel() > 1:
                X[idx] = self._couple_noise(X[idx], x0[idx])
        frozen = torch.zeros(B, L, dtype=torch.bool, device=dev)
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        x0_oh = F.one_hot(x0, V).to(self.dtype)
        if prefix_mask is not None:
            X = torch.where(prefix_mask.unsqueeze(-1), x0_oh, X)
            frozen = frozen | prefix_mask

        arangeL = torch.arange(L, device=dev).view(1, L).expand(B, L)
        zeros = torch.zeros(B, device=dev)
        shared = self._conf_needs_hidden()
        q = torch.zeros(B, L, V, device=dev, dtype=self.dtype)
        want = set(depth_list)
        snaps = {}

        for r in range(num_rounds):
            if r in want:
                snaps[r] = (X.clone(), frozen.clone())
            out = self.forward_net(X, zeros, return_hidden=shared)
            out, hidden = out if shared else (out, None)
            probs = out.softmax(dim=-1)
            if self._content_pad_id is not None:
                probs = probs.clone()
                probs[..., self._content_pad_id] = 0.0
            pred = probs.argmax(dim=-1)
            score = self._refinement_conf(probs, hidden)
            if oracle:
                # rank by p(x0): the cells the map already agrees with the data
                # on. only meaningful where z was matched to x0.
                agree = probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
                score = torch.where(coupled.unsqueeze(1), agree, score)
            rounds_left = num_rounds - r
            unfrozen = (~frozen).sum(dim=1)
            kmin = torch.div(unfrozen + rounds_left - 1, rounds_left,
                             rounding_mode='floor')
            if r == num_rounds - 1:
                kmin = unfrozen
            commit = self._floored_commit(score, frozen, kmin, arangeL,
                                          self.distill_threshold)
            q = torch.where(commit.unsqueeze(-1), probs, q)
            if oracle and self.distill_traj_commit_token == 'x1':
                tok = torch.where(coupled.unsqueeze(1), x0, pred)
            else:
                tok = pred
            X = torch.where(commit.unsqueeze(-1),
                            F.one_hot(tok, V).to(self.dtype), X)
            frozen = frozen | commit
            # fresh=False keeps the ORIGINAL coupled draw on the un-committed
            # cells, so the ot pairing to x0 survives the rollout instead of
            # being destroyed after round 0. that pairing is the only thing
            # identifying x0 at an un-committed cell, so resampling here quietly
            # removes what makes map_ce well posed there.
            if r < num_rounds - 1 and self.traj_fresh_noise:
                znew = self.noise_scale * torch.randn_like(X)
                X = torch.where(frozen.unsqueeze(-1), X, znew)
                if prefix_mask is not None:
                    X = torch.where(prefix_mask.unsqueeze(-1), x0_oh, X)

        ds = sorted(want)
        if self.distill_traj_depth_mode == 'all':
            X_sel = torch.cat([snaps[d][0] for d in ds], 0)
            frozen_sel = torch.cat([snaps[d][1] for d in ds], 0)
            rows = torch.arange(B, device=dev).repeat(len(ds))
        else:
            pick = torch.randint(0, len(ds), (B,), device=dev)
            X_sel = torch.stack([snaps[d][0] for d in ds], 0)[
                pick, torch.arange(B, device=dev)]
            frozen_sel = torch.stack([snaps[d][1] for d in ds], 0)[
                pick, torch.arange(B, device=dev)]
            rows = torch.arange(B, device=dev)
        return X_sel, frozen_sel, q, rows

    def _traj_curriculum_loss(self, x0, valid, prompt_len=None):
        """One chain, one grad forward, two losses. Returns (data_ce, cons_ce).

        cons_ce matches the map at a shallow state to the same chain's decisions
        at deeper rounds (always the chain's own final answer, never another
        intermediate). data_ce is ril's ce against x0 at the same states, scored
        on coupled rows only: an uncoupled row's x0 pairing is arbitrary, and
        that is precisely the independence that makes ril's map_ce collapse to
        the unigram on unconditional lm1b."""
        B = x0.shape[0]
        dev = self.device
        N = self.distill_traj_rounds

        n_unc = int(round(self._traj_mix_fraction() * B))
        coupled = torch.ones(B, dtype=torch.bool, device=dev)
        if n_unc > 0:
            coupled[torch.randperm(B, device=dev)[:n_unc]] = False

        depth_list = (self.distill_traj_depths
                      if self.distill_traj_depths is not None
                      else list(range(N)))
        X_sel, frozen_sel, q_row, rows = self._traj_chain_multi(
            x0, prompt_len, N, depth_list, coupled)
        out = self.forward_net(X_sel,
                               torch.zeros(X_sel.shape[0], device=dev))

        # expand the per-batch tensors to the stacked rows
        x0_s, valid_s, q = x0[rows], valid[rows], q_row[rows]
        mask = valid_s.bool() & (~frozen_sel)
        prefix_mask = self._prefix_mask_from_len(x0_s, None if prompt_len is None
                                                else prompt_len[rows])
        if prefix_mask is not None:
            mask = mask & (~prefix_mask)

        if self.distill_traj_hard:
            cons = F.cross_entropy(out.transpose(-1, -2), q.argmax(dim=-1),
                                   reduction='none')
        else:
            cons = -(q * out.log_softmax(dim=-1)).sum(dim=-1)
        mf = mask.float()
        cons_ce = (cons * mf).sum() / mf.sum().clamp(min=1)

        data_ce = out.new_zeros(())
        if self.traj_data_lambda > 0:
            dm = (mask & coupled[rows].unsqueeze(1)).float()
            ce = F.cross_entropy(out.transpose(-1, -2), x0_s, reduction='none')
            data_ce = (ce * dm).sum() / dm.sum().clamp(min=1)
        return data_ce, cons_ce

    def _loss(self, x0, valid, prompt_len=None, weighted=True):
        loss = super()._loss(x0, valid, prompt_len, weighted=weighted)
        # training-only. weighted=false is the stationary val/loss_eval path, and
        # self.training excludes val/loss, which calls this weighted: the term
        # costs T extra forwards and its teacher is not built until
        # on_train_start, which the sanity-check val runs before.
        if weighted and self.self_distill and self.training:
            w = self._distill_weight()
            if w > 0:                      # gated off: skip the teacher chain too
                distill_ce = self._self_distill_loss(x0, valid, prompt_len)
                self.log('train/distill_ce', distill_ce.detach(), sync_dist=True)
                loss = loss + w * distill_ce
            self.log('train/distill_weight', w, sync_dist=True)
        if weighted and self.distill_traj and self.training:
            data_ce, cons_ce = self._traj_curriculum_loss(x0, valid, prompt_len)
            self.log('train/traj_cons_ce', cons_ce.detach(), sync_dist=True)
            self.log('train/traj_mix_frac', self._traj_mix_fraction(),
                     sync_dist=True)
            self.log('train/traj_weight', self._traj_weight(), sync_dist=True)
            loss = loss + self._traj_weight() * cons_ce
            if self.traj_data_lambda > 0:
                self.log('train/traj_data_ce', data_ce.detach(), sync_dist=True)
                loss = loss + self.traj_data_lambda * data_ce
        return loss

    def _edm_weighted(self, net, base, t):
        # edm uncertainty weighting: base / exp(w(t)) + w(t), broadcast over
        # base's trailing dims.
        t_flat = t.reshape(-1)
        w = net(t_flat, torch.ones_like(t_flat)).reshape(t.shape)
        if w.dim() < base.dim():
            w = w.unsqueeze(-1)
        w = w.to(base.dtype)
        return base / w.exp() + w

    def _semigroup(self, pred_X, t_arg):
        # idempotency penalty between pred_X=T(I_t) and the detached T^2(I_t).
        # 'ce' soft cross-entropy to that teacher; 'mse'/'adaptive' squared error.
        # no_grad on the teacher avoids retaining the second forward's
        # activations (the with-grad version ooms at batch 128).
        with torch.no_grad():
            tgt = self.forward_net(pred_X, t_arg).softmax(dim=-1)
        if self.semigroup_loss in ('ce', 'ce_adaptive'):
            ce = -(tgt * pred_X.clamp_min(1e-9).log()).sum(-1)
            if self.semigroup_loss == 'ce_adaptive':
                sg_sq = ((pred_X - tgt) ** 2).sum(-1)
                ce = ce * _adaptive_weight(
                    sg_sq, self.semigroup_adaptive_p, self.adaptive_c)
            return ce
        sg_sq = ((pred_X - tgt) ** 2).sum(-1)
        if self.semigroup_loss == 'adaptive':
            return sg_sq * _adaptive_weight(
                sg_sq, self.semigroup_adaptive_p, self.adaptive_c)
        return sg_sq

    def _gaw_params(self):
        # output-layer params used to measure per-term gradient norms (cached).
        if self._gaw_param_cache is None:
            self._gaw_param_cache = tuple(
                p for p in self.backbone.output_layer.parameters()
                if p.requires_grad)
        return self._gaw_param_cache

    @staticmethod
    def _grad_norm(loss_scalar, params):
        # ||d loss_scalar / d params||_2. retain_graph so the main backward and
        # the other term's grad-norm can reuse the shared graph.
        grads = torch.autograd.grad(
            loss_scalar, params, retain_graph=True, allow_unused=True)
        sq = torch.zeros((), device=loss_scalar.device, dtype=torch.float32)
        for g in grads:
            if g is not None:
                sq = sq + g.detach().float().pow(2).sum()
        return torch.sqrt(sq)

    def _gradient_adaptive_weight(self, terms, active):
        # rescale each apply_to term by the detached ratio ||grad numerator|| /
        # ||grad term||. the numerator term is skipped (weight 1). no-op unless
        # enabled and grad is on (skips validation's no_grad path).
        if not (self.gradient_adaptive_weighting and torch.is_grad_enabled()):
            return {}
        apply_to = (self.gaw_apply_to if isinstance(self.gaw_apply_to, list)
                    else [self.gaw_apply_to])
        for name in {self.gaw_numerator, *apply_to}:
            if name not in terms:
                raise ValueError(
                    f'gradient_adaptive_weighting term {name!r} not in '
                    f'{sorted(terms)}')
        params = self._gaw_params()
        denom = active.float().sum().clamp(min=1)

        def grad_norm(name):
            return self._grad_norm((terms[name] * active).sum() / denom, params)

        num_norm = grad_norm(self.gaw_numerator)
        self.log('train/gaw_num_grad_norm', num_norm.detach(), sync_dist=True)
        weights = {}
        for name in apply_to:
            if name == self.gaw_numerator:
                continue  # reference term stays at weight 1
            den_norm = grad_norm(name)
            w = num_norm / (den_norm + self.gaw_eps)
            if self.gaw_clamp_min is not None:
                w = torch.clamp_min(w, self.gaw_clamp_min)
            if self.gaw_clamp_max is not None:
                w = torch.clamp_max(w, self.gaw_clamp_max)
            weights[name] = w.detach()
            self.log(f'train/gaw_{name}_weight', weights[name], sync_dist=True)
            self.log(f'train/gaw_{name}_grad_norm', den_norm.detach(),
                     sync_dist=True)
        return weights

    def _combine_loss(self, cons_X, bnd_X, anc_X, pred_X, t_arg, active):
        # weighted sum of the per-position terms with optional gradnorm-style
        # rescaling (gradient_adaptive_weighting).
        terms = {'transport': cons_X, 'endpoint': bnd_X, 'anchor': anc_X}
        if self.semigroup_lambda > 0:
            terms['semigroup'] = self._semigroup(pred_X, t_arg)
        w = self._gradient_adaptive_weight(terms, active)
        loss_pos = (self.transport_lambda * w.get('transport', 1.0) * cons_X
                    + self.boundary_lambda * w.get('endpoint', 1.0) * bnd_X
                    + self.anchor_lambda * w.get('anchor', 1.0) * anc_X)
        if self.semigroup_lambda > 0:
            loss_pos = loss_pos + (self.semigroup_lambda
                                   * w.get('semigroup', 1.0) * terms['semigroup'])
        return loss_pos

    def _couple_noise(self, z, x0):
        """Permute z to OT-match the data endpoints: balanced emd under uniform
        marginals with cost ||z_i - x1_j||^2 (optimum is a permutation). x1 is
        one-hot, so the (b, b) cost is built on-device from token ids without
        materializing the (b, l, v) one-hot."""
        import ot
        B, L, _ = z.shape
        # fp32 accumulation: the rollout caller passes bf16, and summing ~L*V
        # terms in bf16 quantizes the cost matrix enough to randomize the match.
        zsq = (z ** 2).sum(dim=(1, 2), dtype=torch.float32)
        # cross[i, j] = <z_i, x1_j> = sum_l z[i, l, x0[j, l]] via one fused
        # gather along V with index[i, l, j] = x0[j, l] (no python loop over L).
        idx = x0.t().unsqueeze(0).expand(B, L, B)
        cross = torch.gather(z, 2, idx).sum(dim=1)
        M = zsq[:, None] + float(L) - 2.0 * cross       # ||z_i - x1_j||^2
        a = np.full(B, 1.0 / B)
        G = ot.emd(a, a, M.float().cpu().numpy())
        perm = torch.as_tensor(G.argmax(axis=0), device=z.device)
        return z[perm]

    def loss(self, x0, valid, prompt_len=None, weighted=True):
        active = valid.bool()
        if self.pertoken_alpha:
            return self._loss_pertoken(x0, active, prompt_len, weighted=weighted)
        B = x0.shape[0]
        t = self._sample_t(B)
        X1 = F.one_hot(x0, self.vocab_size).float()

        # gaussian latent z; interpolant I = (1-alpha)x1 + alpha*z with
        # alpha = (1-t)^a. a=1 is linear; self-stopping (a>1) makes idot vanish
        # as t->1.
        z = self.noise_scale * torch.randn_like(X1)
        if self.ot_coupling:
            z = self._couple_noise(z, x0)
        a = self.schedule_exponent if self.self_stopping else 1.0
        t_x = t.view(-1, 1, 1)
        alpha, idot_coef = self._interp_coeffs(t_x, a)
        I_X = (1.0 - alpha) * X1 + alpha * z
        idot_X = idot_coef * (X1 - z)  # interpolant velocity

        # pin the question prefix clean with zero tangent (inpainting)
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        if prefix_mask is not None:
            pm = prefix_mask.unsqueeze(-1)
            I_X = torch.where(pm, X1, I_X)
            idot_X = torch.where(pm, torch.zeros_like(idot_X), idot_X)

        # transport output is the softmax probability (bounded simplex), so the
        # self-consistency residual stays in [0,1] and cannot explode the way raw
        # logits do (diagnosed collapse: ||T(I_t)-x1||^2 ~1e12, grad T ~1e6).
        def _fn(Xs):
            return self.forward_net(Xs, t, use_jvp_attn=True).softmax(dim=-1)

        # autonomous directional derivative via forward-mode ad: primal = T(I)
        # (used as prediction), tangent = Idot . grad T(I).
        if self.transport_lambda > 0:
            pred_X, jvp_X = torch.func.jvp(_fn, (I_X,), (idot_X,))
        else:
            # zero tangent keeps the term in the graph (ddp) at no jvp cost
            pred_X = self.forward_net(I_X, t).softmax(dim=-1)
            jvp_X = torch.zeros_like(pred_X)
        tgt_X = (pred_X + jvp_X).detach()
        if self.consistency_loss in ('ce', 'ce_adaptive'):
            cons_X = -(tgt_X * pred_X.clamp_min(1e-9).log()).sum(-1)
            if self.consistency_loss == 'ce_adaptive':
                delta_sq = ((pred_X - tgt_X) ** 2).sum(-1)
                cons_X = cons_X * _adaptive_weight(
                    delta_sq, self.transport_adaptive_p, self.adaptive_c)
        elif self.consistency_loss == 'adaptive':
            delta_sq = ((pred_X - tgt_X) ** 2).sum(-1)
            cons_X = delta_sq * _adaptive_weight(
                delta_sq, self.transport_adaptive_p, self.adaptive_c)
        else:
            cons_X = ((pred_X - tgt_X) ** 2).sum(-1)
        if (self.learned_weighting and weighted
                and self.consistency_loss not in ('ce', 'ce_adaptive')):
            cons_X = self._edm_weighted(self.consistency_weight_net, cons_X, t)

        # boundary: T(x1) = x1
        b_X = self.forward_net(X1, t)  # logits

        # all-time endpoint anchor: pin T(I_t) -> x1 for t >= anchor_t_min.
        anc_gate = (t >= self.anchor_t_min).float().view(-1, 1)

        if self.endpoint_loss in ('ce', 'ce_adaptive'):
            # boundary ce on logits; anchor ce = nll on the softmax prob.
            bnd_X = F.cross_entropy(
                b_X.transpose(-1, -2), x0, reduction='none')
            anc_X = F.nll_loss(
                pred_X.clamp_min(1e-9).log().transpose(-1, -2), x0,
                reduction='none')
            if self.endpoint_loss == 'ce_adaptive':
                bnd_sq = ((b_X.softmax(-1) - X1) ** 2).sum(-1)
                bnd_X = bnd_X * _adaptive_weight(
                    bnd_sq, self.endpoint_adaptive_p, self.adaptive_c)
                anc_sq = ((pred_X - X1) ** 2).sum(-1)
                anc_X = anc_X * _adaptive_weight(
                    anc_sq, self.endpoint_adaptive_p, self.adaptive_c)
            anc_X = anc_X * anc_gate
        else:
            if self.endpoint_loss == 'adaptive':
                bnd_sq = ((b_X.softmax(-1) - X1) ** 2).sum(-1)
                bnd_X = bnd_sq * _adaptive_weight(
                    bnd_sq, self.endpoint_adaptive_p, self.adaptive_c)
                anc_sq = ((pred_X - X1) ** 2).sum(-1)
                anc_base = anc_sq * _adaptive_weight(
                    anc_sq, self.endpoint_adaptive_p, self.adaptive_c)
            else:
                bnd_X = ((b_X.softmax(-1) - X1) ** 2).sum(-1)
                anc_base = ((pred_X - X1) ** 2).sum(-1)
            # weight the ungated anchor base, then gate (so +w(t) only enters
            # where the anchor is active).
            if self.learned_weighting and weighted:
                anc_base = self._edm_weighted(
                    self.anchor_weight_net, anc_base, t)
            anc_X = anc_base * anc_gate

        loss_pos = self._combine_loss(cons_X, bnd_X, anc_X, pred_X, t, active)
        return loss_pos, active

    def _loss_pertoken(self, x0, active, prompt_len=None, weighted=True):
        """Per-token interpolant (multitask SI, option B). Each token draws an
        independent time, so the terms train on mixed clean/noisy sequences; the
        prefix is pinned clean with zero tangent and the net never reads alpha
        (stays autonomous)."""
        B, L = x0.shape[0], self.num_tokens
        X1 = F.one_hot(x0, self.vocab_size).float()

        z = self.noise_scale * torch.randn_like(X1)
        if self.ot_coupling:
            z = self._couple_noise(z, x0)
        a = self.schedule_exponent if self.self_stopping else 1.0
        t = self._sample_t_schedule(B, L, prompt_len)    # (B, L)
        t_x = t.view(B, L, 1)
        alpha, idot_coef = self._interp_coeffs(t_x, a)
        I_X = (1.0 - alpha) * X1 + alpha * z
        idot_X = idot_coef * (X1 - z)                    # per-token velocity

        # pin the question prefix clean with zero tangent (inpainting)
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        if prefix_mask is not None:
            pm = prefix_mask.unsqueeze(-1)
            I_X = torch.where(pm, X1, I_X)
            idot_X = torch.where(pm, torch.zeros_like(idot_X), idot_X)
        zeros = torch.zeros(B, device=self.device)

        def _fn(Xs):
            return self.forward_net(Xs, zeros, use_jvp_attn=True).softmax(dim=-1)

        if self.transport_lambda > 0:
            pred_X, jvp_X = torch.func.jvp(_fn, (I_X,), (idot_X,))
        else:
            # zero tangent keeps the term in the graph (ddp) at no jvp cost
            pred_X = self.forward_net(I_X, zeros).softmax(dim=-1)
            jvp_X = torch.zeros_like(pred_X)
        tgt_X = (pred_X + jvp_X).detach()
        if self.consistency_loss in ('ce', 'ce_adaptive'):
            cons_X = -(tgt_X * pred_X.clamp_min(1e-9).log()).sum(-1)
            if self.consistency_loss == 'ce_adaptive':
                delta_sq = ((pred_X - tgt_X) ** 2).sum(-1)
                cons_X = cons_X * _adaptive_weight(
                    delta_sq, self.transport_adaptive_p, self.adaptive_c)
        elif self.consistency_loss == 'adaptive':
            delta_sq = ((pred_X - tgt_X) ** 2).sum(-1)
            cons_X = delta_sq * _adaptive_weight(
                delta_sq, self.transport_adaptive_p, self.adaptive_c)
        else:
            cons_X = ((pred_X - tgt_X) ** 2).sum(-1)
        if (self.learned_weighting and weighted
                and self.consistency_loss not in ('ce', 'ce_adaptive')):
            cons_X = self._edm_weighted(self.consistency_weight_net, cons_X, t)

        b_X = self.forward_net(X1, zeros)  # logits
        anc_gate = (t >= self.anchor_t_min).float()

        if self.endpoint_loss in ('ce', 'ce_adaptive'):
            bnd_X = F.cross_entropy(
                b_X.transpose(-1, -2), x0, reduction='none')
            anc_X = F.nll_loss(
                pred_X.clamp_min(1e-9).log().transpose(-1, -2), x0,
                reduction='none')
            if self.endpoint_loss == 'ce_adaptive':
                bnd_sq = ((b_X.softmax(-1) - X1) ** 2).sum(-1)
                bnd_X = bnd_X * _adaptive_weight(
                    bnd_sq, self.endpoint_adaptive_p, self.adaptive_c)
                anc_sq = ((pred_X - X1) ** 2).sum(-1)
                anc_X = anc_X * _adaptive_weight(
                    anc_sq, self.endpoint_adaptive_p, self.adaptive_c)
            anc_X = anc_X * anc_gate
        else:
            if self.endpoint_loss == 'adaptive':
                bnd_sq = ((b_X.softmax(-1) - X1) ** 2).sum(-1)
                bnd_X = bnd_sq * _adaptive_weight(
                    bnd_sq, self.endpoint_adaptive_p, self.adaptive_c)
                anc_sq = ((pred_X - X1) ** 2).sum(-1)
                anc_base = anc_sq * _adaptive_weight(
                    anc_sq, self.endpoint_adaptive_p, self.adaptive_c)
            else:
                bnd_X = ((b_X.softmax(-1) - X1) ** 2).sum(-1)
                anc_base = ((pred_X - X1) ** 2).sum(-1)
            if self.learned_weighting and weighted:
                anc_base = self._edm_weighted(
                    self.anchor_weight_net, anc_base, t)
            anc_X = anc_base * anc_gate

        loss_pos = self._combine_loss(cons_X, bnd_X, anc_X, pred_X, zeros, active)
        if self.repair_lambda > 0:
            loss_pos = loss_pos + self.repair_lambda * self._repair_loss(
                pred_X, x0, t, zeros)
        return loss_pos, active

    def _repair_loss(self, pred_X, x0, t, zeros):
        """ce of T applied to its own detached soft predictions, rolled
        repair_depth times, against the clean x1, on positions with
        t >= repair_t_min. trains the map on the simplex-interior inputs that
        plain iteration feeds back."""
        B = x0.shape[0]
        ys = [pred_X.detach()]
        with torch.no_grad():
            for _ in range(self.repair_depth - 1):
                ys.append(self.forward_net(ys[-1], zeros).softmax(dim=-1))
        D = len(ys)
        logits = self.forward_net(torch.cat(ys, 0), zeros.repeat(D))
        ce = F.cross_entropy(logits.transpose(-1, -2), x0.repeat(D, 1),
                             reduction='none')
        return ce.view(D, B, -1).mean(0) * (t >= self.repair_t_min).float()

    @torch.no_grad()
    def remap(self, x_ids, mask, num_steps=1):
        """Renoise only the masked positions and apply the transport map to them
        while the rest stay frozen. Needs ``pertoken_alpha`` training. mask (L,)
        or (B, L): 1 = regenerate, 0 = keep; observed positions come back
        bit-identical to x_ids."""
        self.backbone.eval()
        V, L = self.vocab_size, self.num_tokens
        device = self.device
        x_ids = x_ids.to(device)
        B = x_ids.shape[0]
        X = F.one_hot(x_ids, V).to(self.dtype)
        m = mask.to(device)
        if m.dim() == 1:
            m = m.view(1, L).expand(B, L)
        m_bool = m > 0.5
        m = m.to(self.dtype).unsqueeze(-1)
        z = self.noise_scale * torch.randn(B, L, V, device=device,
                                           dtype=self.dtype)
        X = (1.0 - m) * X + m * z                               # renoise masked only
        zeros = torch.zeros(B, device=device)
        for _ in range(max(1, int(num_steps))):
            out = self.forward_net(X, zeros).softmax(dim=-1)
            X = (1.0 - m) * X + m * out                         # update masked only
        if self._content_pad_id is not None:
            X = X.clone()
            X[..., self._content_pad_id] = self.neg_infinity
        ids = X.argmax(dim=-1)
        return torch.where(m_bool, ids, x_ids)                  # freeze observed

    @torch.no_grad()
    def generate_samples(self, num_samples, num_steps=None,
                         prefix_tokens=None, prefix_lengths=None):
        """Generation: x1 ~ T(z | prefix). ``num_steps`` is the number of map
        applications (X <- T(X)); a well-trained map is (near-)idempotent, so
        num_steps=1 recovers one-shot transport."""
        if getattr(self.config.sampling, 'refinement', False):
            # only honor the caller's count when multi-round eval is on; every
            # other caller's num_steps means map applications, not rounds.
            rounds = (num_steps if self._refinement_eval_rounds is not None
                      else None)
            return self.generate_refinement(
                num_samples, num_rounds=rounds, prefix_tokens=prefix_tokens,
                prefix_lengths=prefix_lengths)
        if getattr(self.config.sampling, 'autoregressive', False):
            return self.generate_autoregressive(
                num_samples, prefix_tokens=prefix_tokens,
                prefix_lengths=prefix_lengths)
        if num_steps is None:
            num_steps = 1
        if isinstance(num_steps, (list, omegaconf.ListConfig)):
            num_steps = num_steps[0]
        num_steps = max(1, int(num_steps))

        V, L = self.vocab_size, self.num_tokens
        device = self.device
        B = num_samples
        prefix_mask, prefix_oh = self._build_prefix(
            B, prefix_tokens, prefix_lengths, device)

        X = self.noise_scale * torch.randn(B, L, V, device=device,
                                           dtype=self.dtype)
        if prefix_mask is not None:
            X = torch.where(prefix_mask, prefix_oh, X)
        zeros = torch.zeros(B, device=device)
        for _ in range(num_steps):
            X = self.forward_net(X, zeros).softmax(dim=-1)
            if prefix_mask is not None:
                X = torch.where(prefix_mask, prefix_oh, X)
        if self._content_pad_id is not None:
            X = X.clone()
            X[..., self._content_pad_id] = self.neg_infinity
        if prefix_mask is not None:
            X = torch.where(prefix_mask, prefix_oh, X)
        return X.argmax(dim=-1)

    def _refinement_conf(self, probs, hidden=None):
        """Per-token commit score for generate_refinement. Base = softmax peak;
        refine_atm overrides this with the learned quality predictor. hidden is
        the trunk state from the same forward, used only by the shared head."""
        return probs.max(dim=-1).values

    def _freq_debias(self, conf, probs):
        """sampling.refinement_freq_debias: add lam * per-row standardised
        corpus surprisal of each cell's argmax to the commit score, so content
        words commit before function words. identity at lam=0 or with no
        unigram table (set as self._unigram_logp by the sample_eval path)."""
        lam = float(getattr(self.config.sampling, 'refinement_freq_debias', 0.0))
        logp = getattr(self, '_unigram_logp', None)
        if not lam or logp is None:
            return conf
        s = -logp[probs.argmax(dim=-1)]
        s = (s - s.mean(dim=1, keepdim=True)) / (
            s.std(dim=1, keepdim=True).clamp(min=1e-6))
        return conf + lam * s

    def _conf_needs_hidden(self):
        """Whether the samplers must thread the trunk hidden to
        _refinement_conf: the shared phi head and the lookahead commit score
        both read it."""
        if getattr(self, 'predictor_shared', False):
            return True
        return (str(getattr(self.config.sampling, 'refinement_conf', ''))
                == 'lookahead_agree')

    def _log_refine_round(self, r, n_resampled):
        """Log the mean number of un-committed tokens entering refinement round
        r. Validation only, no-op when no trainer is attached; rank-0 only so the
        variable per-round count can't desync ddp."""
        trainer = getattr(self, '_trainer', None)
        if trainer is None or not (
                trainer.validating or trainer.sanity_checking):
            return
        self.log(f'val/refine_resampled_round{r}', n_resampled,
                 on_step=False, on_epoch=True, rank_zero_only=True)

    @torch.no_grad()
    def generate_refinement(self, num_samples, num_rounds=None,
                            prefix_tokens=None, prefix_lengths=None):
        """Posterior-refinement sampler (FMLM+ style). Each round applies the map
        once, commits the tokens whose softmax confidence clears
        ``refinement_threshold`` (frozen as clean context), renoises the rest,
        and repeats, so later tokens are denoised given the already-decided ones.
        A per-round top-k floor commits ceil(remaining / rounds_left) tokens so
        all positions finish within ``num_rounds``. Needs ``pertoken_alpha`` +
        ``pertoken_schedule='clean_context'`` training. A prefix is committed from
        round 0 (excluded from the commit budget)."""
        sc = self.config.sampling
        if num_rounds is None:
            num_rounds = int(getattr(sc, 'refinement_rounds', 8))
        if isinstance(num_rounds, (list, omegaconf.ListConfig)):
            num_rounds = num_rounds[0]
        num_rounds = max(1, int(num_rounds))
        p = float(getattr(sc, 'refinement_threshold', 0.9))
        fresh = bool(getattr(sc, 'refinement_fresh_noise', True))
        # commit ordering: 'confidence' commits the highest-scoring tokens
        # anywhere; 'left_to_right' commits the leftmost un-committed each round
        # (ar-ordered refinement for code coherence).
        order_mode = str(getattr(sc, 'refinement_order', 'confidence'))
        # commit-token decode: 0 = argmax; >0 = categorical sample from
        # softmax(probs/temp). only the token identity is stochastic; the commit
        # ranking/threshold is unchanged.
        temp = float(getattr(sc, 'temperature', 0.0))
        # experiment: drop the top-k floor so commits are threshold-only (mu>=p);
        # un-committed tokens take their last-round argmax at the end.
        no_floor = bool(getattr(sc, 'refinement_no_floor', False))
        # within-sequence repetition penalty: divide each token's prob by
        # (1 + times already committed in THIS sequence)^lambda. sample_entropy
        # is the token-count entropy within one sequence (flm/metrics.py:306),
        # and the gap to real lm1b is carried by over-emitted function words, so
        # this targets the metric directly instead of randomizing identities the
        # way temperature does. 0 = off. needs rounds > 1: nothing is committed
        # when round 0 runs.
        rep_pen = float(getattr(sc, 'repetition_penalty', 0.0))
        # eval-only noise scale for the sampler's own draws (eqr-style langevin
        # exploration for breadth); unset = the training noise_scale.
        ns = getattr(sc, 'refinement_noise_scale', None)
        ns = self.noise_scale if ns is None else float(ns)

        V, L = self.vocab_size, self.num_tokens
        device = self.device
        B = num_samples
        prefix_mask, prefix_oh = self._build_prefix(
            B, prefix_tokens, prefix_lengths, device)

        X = ns * torch.randn(B, L, V, device=device, dtype=self.dtype)
        zeros = torch.zeros(B, device=device)
        frozen = torch.zeros(B, L, dtype=torch.bool, device=device)
        ids = torch.zeros(B, L, dtype=torch.long, device=device)
        arangeL = torch.arange(L, device=device).view(1, L).expand(B, L)

        # commit the prefix from round 0: pin its one-hot, mark frozen, seed ids.
        if prefix_mask is not None:
            pm2 = prefix_mask.squeeze(-1)
            X = torch.where(prefix_mask, prefix_oh, X)
            frozen = frozen | pm2
            ids = torch.where(pm2, prefix_oh.argmax(dim=-1), ids)

        pred = ids
        for r in range(num_rounds):
            self._log_refine_round(r, (~frozen).sum(dim=1).float().mean())
            shared = self._conf_needs_hidden()
            out = self.forward_net(X, zeros, return_hidden=shared)
            out, hidden = out if shared else (out, None)
            probs = out.softmax(dim=-1)
            if self._content_pad_id is not None:
                probs = probs.clone()
                probs[..., self._content_pad_id] = 0.0
            if rep_pen > 0:
                # count each vocab id's committed occurrences per sequence; the
                # unfrozen cells carry weight 0 so their stale ids don't count.
                cnt = torch.zeros(B, V, device=device, dtype=probs.dtype)
                cnt.scatter_add_(1, ids, frozen.to(probs.dtype))
                probs = probs / (1.0 + cnt).unsqueeze(1).pow(rep_pen)
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            if temp > 0:
                tp = probs.pow(1.0 / temp)
                tp = tp / tp.sum(dim=-1, keepdim=True)
                pred = torch.multinomial(tp.view(-1, V), 1).view(B, L)
            else:
                pred = probs.argmax(dim=-1)
            conf = self._refinement_conf(probs, hidden)
            conf = self._freq_debias(conf, probs)
            conf = conf.masked_fill(frozen, -1.0)                # frozen sort last

            if no_floor:
                commit = (conf >= p) & (~frozen)                 # threshold-only, no floor
            else:
                # top-k floor: force enough commits to finish within the budget.
                rounds_left = num_rounds - r
                unfrozen = (~frozen).sum(dim=1)
                kmin = torch.div(unfrozen + rounds_left - 1, rounds_left,
                                 rounding_mode='floor')          # ceil division
                if r == num_rounds - 1:
                    kmin = unfrozen                              # decide all last round
                # rank tokens for the floor: by confidence, or by position for
                # left_to_right. frozen tokens sort last.
                if order_mode == 'left_to_right':
                    rank_score = (L - arangeL).float().masked_fill(frozen, -1.0)
                else:
                    rank_score = conf
                order = rank_score.argsort(dim=1, descending=True)
                rank = torch.empty_like(order)
                rank.scatter_(1, order, arangeL)
                force = rank < kmin.unsqueeze(1)
                if order_mode == 'left_to_right':
                    commit = force & (~frozen)                   # strict positional
                else:
                    commit = ((conf >= p) | force) & (~frozen)   # threshold or floor

            ids = torch.where(commit, pred, ids)
            X = torch.where(commit.unsqueeze(-1),
                            F.one_hot(pred, V).to(self.dtype), X)
            frozen = frozen | commit
            if bool(frozen.all()):
                break
            if fresh:
                znew = ns * torch.randn(
                    B, L, V, device=device, dtype=self.dtype)
                X = torch.where(frozen.unsqueeze(-1), X, znew)
                if prefix_mask is not None:
                    X = torch.where(prefix_mask, prefix_oh, X)

        return torch.where(frozen, ids, pred)

    @torch.no_grad()
    def generate_breadth(self, num_samples, n, num_steps=None,
                         prefix_tokens=None, prefix_lengths=None,
                         chunk_size=None):
        """n independent sampler rollouts per row (eqr-style breadth) plus
        per-rollout selection scores from ONE extra forward on each final
        committed grid. returns (ids (B, n, L), scores) with scores
        'self_consistency' = mean prob T(X) gives the committed token over the
        answer cells (the convergence analog), and 'phi_mean' (mean quality
        head output) when a phi head exists. the eval side supplies task
        validity and does the picking (btm_rm/select.py)."""
        assert getattr(self, 'puzzle_emb', None) is None, (
            'generate_breadth does not repeat the puzzle conditioning stash')
        B, L, V = num_samples, self.num_tokens, self.vocab_size
        device = self.device
        rep = lambda t: None if t is None else t.repeat_interleave(n, dim=0)
        p_tok, p_len = rep(prefix_tokens), rep(prefix_lengths)
        Bn = B * n
        chunk = Bn if not chunk_size else int(chunk_size)
        outs = []
        for s in range(0, Bn, chunk):
            e = min(Bn, s + chunk)
            outs.append(self.generate_samples(
                e - s, num_steps=num_steps,
                prefix_tokens=None if p_tok is None else p_tok[s:e],
                prefix_lengths=None if p_len is None else p_len[s:e]))
        ids = torch.cat(outs, dim=0)                          # (Bn, L)

        prefix_mask, _ = self._build_prefix(Bn, p_tok, p_len, device)
        answer = (torch.ones(Bn, L, dtype=torch.bool, device=device)
                  if prefix_mask is None else ~prefix_mask.squeeze(-1))
        af = answer.float()
        denom = af.sum(dim=1).clamp(min=1)

        shared = getattr(self, 'predictor_shared', False)
        predictor = getattr(self, 'predictor', None)
        sc, pm = [], []
        for s in range(0, Bn, chunk):
            e = min(Bn, s + chunk)
            X = F.one_hot(ids[s:e], V).to(self.dtype)
            zeros = torch.zeros(e - s, device=device)
            out = self.forward_net(X, zeros, return_hidden=shared)
            out, hidden = out if shared else (out, None)
            Y = out.softmax(dim=-1)
            agree = Y.gather(-1, ids[s:e].unsqueeze(-1)).squeeze(-1).float()
            sc.append((agree * af[s:e]).sum(1) / denom[s:e])
            if predictor is not None:
                inp = hidden if shared else Y
                mu = predictor(inp).squeeze(-1).sigmoid().float()
                pm.append((mu * af[s:e]).sum(1) / denom[s:e])
        scores = {'self_consistency': torch.cat(sc).view(B, n)}
        if predictor is not None:
            scores['phi_mean'] = torch.cat(pm).view(B, n)
        return ids.view(B, n, L), scores

    @staticmethod
    def _floored_commit(score, frozen, kmin, arangeL, threshold):
        """(conf >= p) | top-kmin commit mask, the rule generate_refinement uses.
        score is masked to -1 on frozen cells so they sort last."""
        score = score.masked_fill(frozen, -1.0)
        order = score.argsort(dim=1, descending=True)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, arangeL)
        force = rank < kmin.unsqueeze(1)
        if threshold is not None:
            force = force | (score >= threshold)
        return force & (~frozen)

    @torch.no_grad()
    def _refine_from(self, X, frozen, num_rounds, r_stop=None, threshold=None,
                     fresh_noise=True, prefix_mask=None, prefix_oh=None,
                     net=None, start_round=0, last_logits=None, rep_pen=0.0):
        """Run the floored refinement commit loop from a GIVEN state under a
        given net, and return (X, frozen, ids). Shared by the sampler-shaped
        rollouts: ril's on-policy state builder and the distillation teacher.
        net=None runs self.backbone; passing a backbone runs the same loop under
        those weights instead. r_stop=None runs the full num_rounds budget.

        With fresh_noise=False the un-committed cells keep the state they were
        handed, so the output is a deterministic function of the initial X. That
        is what makes it usable as a distillation target."""
        B, L, V = X.shape[0], self.num_tokens, self.vocab_size
        if r_stop is None:
            r_stop = num_rounds
        arangeL = torch.arange(L, device=X.device).view(1, L).expand(B, L)
        zeros = torch.zeros(B, device=X.device)
        shared = self._conf_needs_hidden()
        pred = torch.zeros(B, L, dtype=torch.long, device=X.device)
        for step in range(r_stop):
            r = start_round + step          # absolute round index
            out = (self.forward_net(X, zeros, return_hidden=shared)
                   if net is None
                   else net(X, zeros, return_hidden=shared))
            out, hidden = out if shared else (out, None)
            probs = out.softmax(dim=-1)
            if self._content_pad_id is not None:
                probs = probs.clone()
                probs[..., self._content_pad_id] = 0.0
            if rep_pen > 0:
                # same operator as the sampler's sampling.repetition_penalty
                # (algo.py:2379), applied here so the SUPERVISED states carry
                # it. committed ids are read off X (a committed cell holds its
                # one-hot), which is how the return line recovers them, so this
                # composes across a split chain. unfrozen cells weigh 0 so their
                # stale ids do not count. it lands before both the decode and
                # _refinement_conf, so it demotes an over-emitted token in the
                # COMMIT ORDERING too, which is the part that matters: the
                # teacher freezes by confidence, so function words go first and
                # become the context every deeper depth is supervised on.
                cur_ids = X.argmax(dim=-1)
                cnt = torch.zeros(B, V, device=X.device, dtype=probs.dtype)
                cnt.scatter_add_(1, cur_ids, frozen.to(probs.dtype))
                probs = probs / (1.0 + cnt).unsqueeze(1).pow(rep_pen)
                probs = probs / probs.sum(dim=-1,
                                          keepdim=True).clamp_min(1e-12)
            pred = probs.argmax(dim=-1)
            conf = self._refinement_conf(probs, hidden)
            rounds_left = num_rounds - r
            unfrozen = (~frozen).sum(dim=1)
            kmin = torch.div(unfrozen + rounds_left - 1, rounds_left,
                             rounding_mode='floor')
            if r == num_rounds - 1:
                kmin = unfrozen
            commit = self._floored_commit(conf, frozen, kmin, arangeL, threshold)
            if last_logits is not None:
                # keep the most recent application's logits. written in place so
                # it composes across a split chain: after the final leg it holds
                # T(x_last), the soft distillation target.
                last_logits.copy_(out)
            X = torch.where(commit.unsqueeze(-1),
                            F.one_hot(pred, V).to(self.dtype), X)
            frozen = frozen | commit
            if fresh_noise:
                znew = self.noise_scale * torch.randn_like(X)
                X = torch.where(frozen.unsqueeze(-1), X, znew)
                if prefix_mask is not None:
                    X = torch.where(prefix_mask.unsqueeze(-1), prefix_oh, X)
        # read the committed tokens off the STATE, not a call-local id buffer:
        # a committed cell holds its one-hot in X, so this composes across a
        # split chain, where a local buffer would lose the earlier leg's commits
        # (and would also return 0 at pinned prefix cells).
        return X, frozen, torch.where(frozen, X.argmax(dim=-1), pred)

    @torch.no_grad()
    def generate_autoregressive(self, num_samples, block_size=None,
                                steps_per_block=None, prefix_tokens=None,
                                prefix_lengths=None):
        """Commit the answer left-to-right in blocks, applying the transport map
        to each block given the clean prefix and already-committed blocks (noise-
        schedule ar). Needs ``pertoken_schedule='ar'`` training."""
        V, L = self.vocab_size, self.num_tokens
        device = self.device
        B = num_samples
        sc = self.config.sampling
        block_size = int(block_size or getattr(sc, 'ar_block_size', 32))
        steps_per_block = int(
            steps_per_block or getattr(sc, 'ar_steps_per_block', 1))
        prefix_mask, prefix_oh = self._build_prefix(
            B, prefix_tokens, prefix_lengths, device)

        X = self.noise_scale * torch.randn(B, L, V, device=device,
                                           dtype=self.dtype)
        if prefix_mask is not None:
            X = torch.where(prefix_mask, prefix_oh, X)
            committed = prefix_mask.clone()
            start = int(prefix_lengths.min())
        else:
            committed = torch.zeros(B, L, 1, dtype=torch.bool, device=device)
            start = 0
        pos = torch.arange(L, device=device).view(1, L, 1)
        zeros = torch.zeros(B, device=device)

        s = start
        while s < L:
            in_block = (pos >= s) & (pos < s + block_size)
            active = in_block & (~committed)
            am = active.to(self.dtype)
            for _ in range(max(1, steps_per_block)):
                out = self.forward_net(X, zeros).softmax(dim=-1)
                X = (1.0 - am) * X + am * out
                if prefix_mask is not None:
                    X = torch.where(prefix_mask, prefix_oh, X)
            ids = X.argmax(dim=-1)
            X = torch.where(active, F.one_hot(ids, V).to(self.dtype), X)
            committed = committed | active
            s += block_size
        if self._content_pad_id is not None:
            X = X.clone()
            X[..., self._content_pad_id] = self.neg_infinity
        return X.argmax(dim=-1)


class REFINE_ATM(NextLatMixin, ATM):
    """ATM co-trained with a REFINE-style learnable self-correction predictor. A
    small autonomous quality head phi reads the one-shot map output T(z) and
    predicts per-token mu = p(correct), trained by bce against 1[argmax T(z)==x]
    over the answer region (detached from the map, so it never perturbs T). The
    branch is gated by ``quality_lambda`` (0 reproduces ATM exactly). At sampling,
    ``generate_refinement`` commits by mu instead of softmax confidence; needs
    ``ot_coupling`` for a meaningful label."""

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        ac = config.algo
        self.quality_lambda = float(getattr(ac, 'quality_lambda', 0.0))
        self.quality_reweight = bool(getattr(ac, 'quality_reweight', False))
        # lever 1: train phi on the refinement rollout (clean-context states the
        # sampler queries), scoring only noisy tokens, instead of the one-shot
        # pure-noise output. lever 2: weight the bce by token info (-log unigram
        # freq) so phi ranks rare content tokens. both default off.
        self.quality_clean_context = bool(
            getattr(ac, 'quality_clean_context', False))
        self.quality_info_weight = bool(
            getattr(ac, 'quality_info_weight', False))
        # lever 3: reuse the phase-1 token-type weight on phi's bce so it ranks
        # execution-critical code tokens.
        self.quality_token_type_weight = bool(
            getattr(ac, 'quality_token_type_weight', False))
        # optional quality_lambda warmup: hold phi off for quality_start_step,
        # then linearly ramp over quality_warmup_steps. 0/0 = full from step 0.
        self.quality_start_step = int(getattr(ac, 'quality_start_step', 0))
        self.quality_warmup_steps = int(getattr(ac, 'quality_warmup_steps', 0))
        self.predictor = None
        self.predictor_ema = None
        self._pending_predictor_ema_state = None
        # shared head: score the map trunk's own hidden state instead of running a
        # second network over the map output, so phi costs no extra backbone nfe.
        self.predictor_shared = bool(getattr(ac, 'predictor_shared', False))
        # head_only refit: warm-start a trained map, freeze it, and fit only phi.
        # valid because the quality grad is already detached from the map.
        self.head_only = bool(getattr(ac, 'head_only', False))
        # refinement-in-the-loop: additionally train the map to recover from its
        # OWN partial commits. each step rolls the floored mu-ranked sampler a few
        # rounds under no_grad (on-policy, commits may be wrong), then supervises
        # the map (endpoint ce) + the detached phi (bce) on that committed state.
        # attacks the low-nfe collapse the head-refit cannot: at r2/r4 the map
        # commits half the grid at once and must complete a possibly-wrong context.
        self.refinement_in_loop = bool(getattr(ac, 'refinement_in_loop', False))
        self.ril_lambda = float(getattr(ac, 'ril_lambda', 1.0))
        self.ril_commit_lambda = float(getattr(ac, 'ril_commit_lambda', 1.0))
        self.ril_quality_lambda = float(getattr(ac, 'ril_quality_lambda', 1.0))
        self.ril_start_step = getattr(ac, 'ril_start_step', None)
        self.ril_warmup_steps = int(getattr(ac, 'ril_warmup_steps', 0))
        if self.ril_commit_lambda < 0 or self.ril_quality_lambda < 0:
            raise ValueError('ril component weights must be nonnegative')
        rr = getattr(ac, 'ril_rounds', [2, 4, 8])
        self.ril_rounds = [int(x) for x in rr]
        # ot-couple the rollout's initial noise to x0. worth it only where the
        # match carries information: at lm1b's (l, v) the minibatch cost matrix
        # concentrates and the emd solution is a random permutation.
        self.ril_ot_coupling = bool(getattr(ac, 'ril_ot_coupling', True))
        # probability of drawing r_stop=0, the pure-noise state the 1-nfe sampler
        # actually starts from. 0.0 reproduces the old never-zero behaviour.
        self.ril_r_stop_zero_p = float(getattr(ac, 'ril_r_stop_zero_p', 0.0))
        # commit threshold for the rollout. none keeps the floor-only rule; a
        # float mirrors generate_refinement's (conf >= p) | floor.
        rt = getattr(ac, 'ril_rollout_threshold', None)
        self.ril_rollout_threshold = None if rt is None else float(rt)
        # oracle-agreement arm (separate comparison to ril). same rollout loop,
        # but the state handed to the loss commits the tokens that best AGREE
        # with x0 rather than the ones the map is most confident about, so the
        # retained context is always correct and the map only ever learns to
        # complete valid partial solutions. phi is the learned proxy for that
        # agreement score, so it is what carries the commit ordering to eval.
        self.ril_oracle = bool(getattr(ac, 'ril_oracle', False))
        if self.ril_oracle and self.refinement_in_loop:
            raise ValueError(
                'ril_oracle and refinement_in_loop are separate arms; '
                'enable exactly one')
        self.ril_oracle_rounds = int(getattr(ac, 'ril_oracle_rounds', 4))
        self.ril_oracle_samples = int(getattr(ac, 'ril_oracle_samples', 1))
        # which token lands in the committed cell: 'x1' is the ground-truth token
        # (it need not be the map's argmax), 'argmax' keeps the map's own token
        # and uses the agreement only to pick positions.
        self.ril_oracle_commit = str(getattr(ac, 'ril_oracle_commit', 'x1'))
        if self.ril_oracle_commit not in ('x1', 'argmax'):
            raise ValueError(
                f'ril_oracle_commit must be x1|argmax, got '
                f'{self.ril_oracle_commit}')
        ot_ = getattr(ac, 'ril_oracle_threshold', None)
        self.ril_oracle_threshold = None if ot_ is None else float(ot_)
        # the n-1 commits BEFORE the branch. 'onpolicy' is the written algorithm
        # (the sampler's own quality-head/confidence rule, so those commits can
        # be wrong until phi is trained); 'oracle' commits by agreement there
        # too, making the context correct by construction from the start.
        self.ril_oracle_chain = str(getattr(ac, 'ril_oracle_chain', 'onpolicy'))
        if self.ril_oracle_chain not in ('onpolicy', 'oracle'):
            raise ValueError(
                f'ril_oracle_chain must be onpolicy|oracle, got '
                f'{self.ril_oracle_chain}')
        # 'all' supervises every depth n=1..rounds each step (grad batch is
        # rounds*samples*B); 'one' keeps one random depth per row so the grad
        # cost matches ril.
        # ril_ot_coupling pairs the INITIAL noise draw to x0, but every rollout
        # round then overwrote the un-committed cells with a fresh uncoupled
        # draw, so the pairing survived zero rounds and map_ce was scored against
        # an x0 the state no longer identifies. false keeps the coupled z on the
        # un-committed cells (only committed cells are overwritten), which is the
        # sampler's sampling.refinement_fresh_noise=false mode, so the rollout
        # stays on-policy for a sampler run that way.
        self.ril_fresh_noise = bool(getattr(ac, 'ril_fresh_noise', True))
        # alternative fix for the same defect: keep the fresh noise but re-pair
        # each rollout state to the batch x0 it actually matches, by balanced ot
        # on the same cost _couple_noise uses.
        self.ril_recouple = bool(getattr(ac, 'ril_recouple', False))
        self.ril_oracle_depths = str(getattr(ac, 'ril_oracle_depths', 'all'))
        if self.ril_oracle_depths not in ('all', 'one'):
            raise ValueError(
                f'ril_oracle_depths must be all|one, got '
                f'{self.ril_oracle_depths}')
        # rilE (remap self-correction): no commit and no renoise. the state is
        # the map's OWN dense output softmax(T(z)), which is what a 2nd sampler
        # application sees and which the interpolant (a one-hot/gaussian mixture)
        # never produces at any t, so the map has never been trained to correct
        # it. the target is the batch row that output matches under balanced ot,
        # and that is what makes the ce well-posed where rilC/rilD's was not:
        # their x0 was drawn independently of the rollout, so the minimizer was
        # the marginal, whereas here n collapsed outputs must cover b distinct
        # targets and can reconstruct at most one.
        self.ril_remap = bool(getattr(ac, 'ril_remap', False))
        rd = getattr(ac, 'ril_remap_depths', [1])
        self.ril_remap_depths = [int(x) for x in rd]
        if min(self.ril_remap_depths) < 1:
            raise ValueError(
                f'ril_remap_depths must be >= 1, got {self.ril_remap_depths}')
        if sum([self.refinement_in_loop, self.ril_oracle, self.ril_remap]) > 1:
            raise ValueError(
                'refinement_in_loop, ril_oracle and ril_remap are separate '
                'arms; enable at most one')
        # lopd: privileged-teacher on-policy self-distillation (after LOPD,
        # arXiv 2608.13040; see btm_rm/plan_maze.md section 4). 0 = off, and
        # off is byte-identical to before.
        self.lopd_lambda = float(getattr(ac, 'lopd_lambda', 0.0))
        self.lopd_seed_max = float(getattr(ac, 'lopd_seed_max', 0.25))
        self.lopd_seed_min = float(getattr(ac, 'lopd_seed_min', 0.0))
        self.lopd_anneal_steps = int(getattr(ac, 'lopd_anneal_steps', 0))
        self.lopd_temp = float(getattr(ac, 'lopd_temp', 1.0))
        self.lopd_start_step = int(getattr(ac, 'lopd_start_step', 0))
        self.lopd_warmup_steps = int(getattr(ac, 'lopd_warmup_steps', 0))
        self.lopd_r_stop_zero_p = float(getattr(ac, 'lopd_r_stop_zero_p', 0.25))
        self.lopd_hard_lambda = float(getattr(ac, 'lopd_hard_lambda', 0.0))
        if not 0.0 <= self.lopd_seed_max <= 1.0:
            raise ValueError(
                f'lopd_seed_max must be in [0, 1], got {self.lopd_seed_max}')
        if self.lopd_seed_min > self.lopd_seed_max:
            raise ValueError(
                'lopd_seed_min must not exceed lopd_seed_max '
                f'({self.lopd_seed_min} > {self.lopd_seed_max})')
        self._nextlat_init(config)
        if self.quality_lambda > 0:
            if self.predictor_shared:
                self.predictor = SharedQualityHead(
                    config, dim_in=int(config.model.hidden_size))
            else:
                self.predictor = QualityPredictor(
                    config, vocab_size=self.vocab_size)
        # phi (and the lookahead head, which shares this ema) gets its own ema;
        # separate decay allowed, defaulting to the map's training.ema.
        if config.training.ema > 0 and len(self._predictor_parameters()) > 0:
            qd = getattr(ac, 'quality_ema_decay', None)
            decay = (float(qd) if qd is not None
                     else float(config.training.ema))
            self.predictor_ema = models.ema.ExponentialMovingAverage(
                self._predictor_parameters(), decay=decay)

    def _predictor_parameters(self):
        # phi plus the lookahead head: everything the predictor_ema shadows and
        # the head_only optimizer trains. none-safe so a lookahead-only fit
        # (quality_lambda=0) works.
        params = ([] if self.predictor is None
                  else list(self.predictor.parameters()))
        lah = getattr(self.backbone, 'lookahead_head', None)
        if lah is not None:
            params = params + list(lah.parameters())
        return params

    def configure_optimizers(self):
        if not self.head_only:
            return super().configure_optimizers()
        # freeze everything but phi so the pinned map cannot move.
        for p in self.parameters():
            p.requires_grad_(False)
        for p in self._predictor_parameters():
            p.requires_grad_(True)
        optimizer = torch.optim.AdamW(
            self._predictor_parameters(), lr=self.lr,
            betas=(0.9, 0.999), eps=1e-8,
            weight_decay=self.config.optim.weight_decay)
        scheduler = hydra.utils.instantiate(
            self.config.lr_scheduler, optimizer=optimizer)
        return {
            'optimizer': optimizer,
            'lr_scheduler': {'scheduler': scheduler, 'interval': 'step'},
        }

    def _extra_parameters(self):
        params = super()._extra_parameters()
        if self.predictor is not None:
            params = params + self._predictor_parameters()
        return params

    def _loss(self, x0, valid, prompt_len=None, weighted=True):
        if self.head_only:
            if self.lookahead_lambda > 0:
                # frozen trunk, lookahead head fit (optionally alongside phi)
                ll = self._lookahead_loss(x0, valid, prompt_len)
                self.log('train/lookahead_loss', ll.detach(), sync_dist=True)
                total = self.lookahead_lambda * ll
                if self.predictor is not None and self.quality_lambda > 0:
                    ql = self._quality_loss(x0, valid, prompt_len)
                    self.log('train/quality_loss', ql.detach(), sync_dist=True)
                    total = total + ql
                return total
            # frozen trunk: only phi trains, so skip the map loss (and its jvp)
            # entirely. the map forward still happens inside _quality_loss.
            ql = self._quality_loss(x0, valid, prompt_len)
            self.log('train/quality_loss', ql.detach(), sync_dist=True)
            return ql
        loss = super()._loss(x0, valid, prompt_len, weighted=weighted)
        # weighted=False is the stationary eval-report path (val/loss_eval):
        # pure edm-stripped transport loss, no phi term.
        if weighted and self.quality_lambda > 0:
            # always compute the term (phi stays in the graph -> ddp-safe even
            # during the warmup delay where the factor is 0).
            ql = self._quality_loss(x0, valid, prompt_len)
            factor = self._quality_factor()
            self.log('train/quality_loss', ql.detach(), sync_dist=True)
            self.log('train/quality_factor', factor, sync_dist=True)
            loss = loss + factor * self.quality_lambda * ql
        # lookahead head co-training (stop-grad into the trunk, so it carries
        # no collapse pressure; see btm_lm/nextlat.py).
        if weighted and self.lookahead_lambda > 0:
            ll = self._lookahead_loss(x0, valid, prompt_len)
            self.log('train/lookahead_loss', ll.detach(), sync_dist=True)
            loss = loss + self.lookahead_lambda * ll
        # lever 1: on-policy refinement-in-the-loop term (map recovery + phi
        # calibration on the map's own partial commits). gated by the phi warmup
        # so it starts once the map is non-degenerate.
        if weighted and self.refinement_in_loop:
            map_ce, phi_bce = self._refinement_in_loop_loss(x0, valid, prompt_len)
            factor = self._ril_factor()
            self.log('train/ril_map_ce', map_ce.detach(), sync_dist=True)
            self.log('train/ril_phi_bce', phi_bce.detach(), sync_dist=True)
            self.log('train/ril_factor', factor, sync_dist=True)
            loss = loss + self._combine_ril_terms(map_ce, phi_bce)
        # oracle-agreement arm: same supervision, but on rollout states whose
        # committed context is correct by construction.
        if weighted and self.ril_oracle:
            map_ce, phi_bce = self._ril_oracle_loss(x0, valid, prompt_len)
            factor = self._quality_factor()
            self.log('train/rilD_map_ce', map_ce.detach(), sync_dist=True)
            self.log('train/rilD_phi_bce', phi_bce.detach(), sync_dist=True)
            loss = loss + factor * self.ril_lambda * (
                map_ce + self.quality_lambda * phi_bce)
        # remap arm: same supervision, but on the map's own dense output with
        # the target picked by balanced ot instead of a commit rollout.
        if weighted and self.ril_remap:
            map_ce, phi_bce = self._ril_remap_loss(x0, valid, prompt_len)
            factor = self._quality_factor()
            self.log('train/rilE_map_ce', map_ce.detach(), sync_dist=True)
            self.log('train/rilE_phi_bce', phi_bce.detach(), sync_dist=True)
            loss = loss + factor * self.ril_lambda * (
                map_ce + self.quality_lambda * phi_bce)
        # lopd: privileged-teacher distillation on the student's own rollout
        # states. always computed when enabled (the term stays in the graph
        # through the gate, so ddp sees the same params every step).
        if weighted and self.lopd_lambda > 0:
            soft, hard, gain, frac = self._lopd_loss(x0, valid, prompt_len)
            factor = self._lopd_weight()
            self.log('train/lopd_soft_ce', soft.detach(), sync_dist=True)
            self.log('train/lopd_hard_ce', hard.detach(), sync_dist=True)
            self.log('train/lopd_teacher_gain', gain.detach(), sync_dist=True)
            self.log('train/lopd_seed_frac', frac, sync_dist=True)
            loss = loss + factor * self.lopd_lambda * (
                soft + self.lopd_hard_lambda * hard)
        return loss

    def _ril_factor(self):
        if self.ril_start_step is None:
            return self._quality_factor()
        elapsed = int(self.global_step) - int(self.ril_start_step)
        if elapsed < 0:
            return 0.0
        if self.ril_warmup_steps <= 0:
            return 1.0
        return min(1.0, elapsed / self.ril_warmup_steps)

    def _combine_ril_terms(self, map_ce, phi_bce):
        return self._ril_factor() * self.ril_lambda * (
            self.ril_commit_lambda * map_ce
            + self.ril_quality_lambda * self.quality_lambda * phi_bce)

    def _quality_factor(self):
        """quality_lambda warmup multiplier from the global step: 0 before
        quality_start_step, then a linear ramp to 1 over quality_warmup_steps
        (0 warmup = step on at quality_start_step)."""
        step = int(self.global_step)
        if step < self.quality_start_step:
            return 0.0
        if self.quality_warmup_steps <= 0:
            return 1.0
        return min(1.0, (step - self.quality_start_step)
                   / self.quality_warmup_steps)

    def _quality_preds(self, x0, valid, prompt_len=None):
        """one map-forward + phi over the scored mask. returns (logit, label,
        mask) all (B, L): phi's raw logit, the target 1[argmax T(z) == x], and
        the answer-region noisy-token mask. shared by the bce loss and val-auc."""
        B, L = x0.shape[0], self.num_tokens
        X1 = F.one_hot(x0, self.vocab_size).float()
        z = self.noise_scale * torch.randn_like(X1)
        if self.ot_coupling:
            z = self._couple_noise(z, x0)
        zeros = torch.zeros(B, device=self.device)

        # lever 1: query the map on the partially-committed states the refinement
        # sampler produces (a bernoulli subset clean, the rest noisy) so phi is
        # in-distribution; only the noisy (un-committed) tokens are scored.
        noisy_mask = None
        if self.quality_clean_context:
            a = self.schedule_exponent if self.self_stopping else 1.0
            t = self._sample_t_clean_context(B, L, prompt_len)   # (B, L)
            alpha, _ = self._interp_coeffs(t.view(B, L, 1), a)
            I_X = (1.0 - alpha) * X1 + alpha * z
            noisy_mask = t < self.t_max
        else:
            I_X = z

        # map output, detached (the quality grad must not touch T), pad-suppressed
        # to match the refinement sampler's scored simplex. the shared head reads
        # the trunk state from this same forward, so no second map call is needed.
        with torch.no_grad():
            out = self.forward_net(I_X, zeros,
                                   return_hidden=self.predictor_shared)
            out, hidden = out if self.predictor_shared else (out, None)
            Y = out.softmax(dim=-1)
            if self._content_pad_id is not None:
                Y = Y.clone()
                Y[..., self._content_pad_id] = 0.0
        label = (Y.argmax(dim=-1) == x0).float()
        inp = hidden if self.predictor_shared else Y
        logit = self.predictor(inp).squeeze(-1).float()

        # answer region only (exclude the pinned prefix) + valid tokens.
        mask = valid.bool()
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        if prefix_mask is not None:
            mask = mask & (~prefix_mask)
        if noisy_mask is not None:
            mask = mask & noisy_mask
        return logit, label, mask

    def _quality_loss(self, x0, valid, prompt_len=None):
        logit, label, mask = self._quality_preds(x0, valid, prompt_len)
        pos_weight = None
        if self.quality_reweight:
            # correct tokens are typically sparse; upweight the positive term.
            n_pos = (label.bool() & mask).sum().clamp(min=1)
            n_neg = ((~label.bool()) & mask).sum().clamp(min=1)
            pos_weight = n_neg.float() / n_pos.float()
        bce = F.binary_cross_entropy_with_logits(
            logit, label, pos_weight=pos_weight, reduction='none')

        maskf = mask.float()
        if self.quality_info_weight:
            # lever 2: per-token info weight -log p_unigram(token), unigram
            # estimated from the scored tokens this batch (add-one smoothing),
            # normalized to mean 1 over the mask so it re-ranks without rescaling.
            with torch.no_grad():
                ids = x0[mask]
                counts = torch.bincount(
                    ids, minlength=self.vocab_size).float()
                p = (counts + 1.0) / (counts.sum() + self.vocab_size)
                w = (-p.clamp_min(1e-12).log())[x0]
                denom = (w * maskf).sum().clamp(min=1e-6)
                w = w * (maskf.sum() / denom)
            bce = bce * w
        if self.quality_token_type_weight:
            # lever 3: reuse the phase-1 token-type weight, normalized to mean 1
            # over the scored mask (composes with quality_info_weight).
            tw = self._token_weight(x0, maskf)
            bce = bce * tw
        return (bce * maskf).sum() / maskf.sum().clamp(min=1)

    @torch.no_grad()
    def _rollout_state(self, x0, prompt_len, r_stop, num_rounds):
        """on-policy partial refinement rollout (no grad). runs r_stop rounds of
        the floored mu-ranked commit loop from noise, committing the map's OWN
        argmax each round (may be wrong), and returns (X, frozen): the committed
        state and its frozen mask. mirrors generate_refinement's floored default
        (the top-k floor sets kmin=ceil(remaining/rounds_left) so num_rounds
        controls how aggressive each round's commit is; ril_rollout_threshold
        additionally commits conf>=p like the sampler does). r_stop=0 returns the
        pure-noise start state unchanged."""
        B, L, V = x0.shape[0], self.num_tokens, self.vocab_size
        dev = self.device
        X = self.noise_scale * torch.randn(B, L, V, device=dev, dtype=self.dtype)
        # pair the rollout with x0 like every other noise draw does. without it
        # the trajectory is independent of the target, and the map_ce scored
        # against x0 is minimized by the unconditional marginal.
        if self.ot_coupling and self.ril_ot_coupling:
            X = self._couple_noise(X, x0)
        frozen = torch.zeros(B, L, dtype=torch.bool, device=dev)
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        prefix_oh = None
        if prefix_mask is not None:
            prefix_oh = F.one_hot(x0, V).to(self.dtype)
            X = torch.where(prefix_mask.unsqueeze(-1), prefix_oh, X)
            frozen = frozen | prefix_mask
        # ril_fresh_noise=false leaves the un-committed cells at the coupled draw.
        X, frozen, _ = self._refine_from(
            X, frozen, num_rounds, r_stop=r_stop,
            threshold=self.ril_rollout_threshold,
            fresh_noise=self.ril_fresh_noise,
            prefix_mask=prefix_mask, prefix_oh=prefix_oh)
        return X, frozen

    def _refinement_in_loop_loss(self, x0, valid, prompt_len=None):
        """lever 1: supervise the map to recover from its own partial commits.
        roll r_stop rounds (no grad) under a randomly chosen nfe schedule, then
        one grad forward on the committed state: endpoint ce trains the map on the
        un-committed answer cells, and the detached phi bce calibrates the 1-nfe
        head on the same on-policy trajectory state. returns (map_ce, phi_bce)."""
        # sample an nfe schedule and how much on-policy context is already
        # committed.
        k = self.ril_rounds[int(torch.randint(0, len(self.ril_rounds), ()))]
        # r_stop=0 is the pure-noise state the 1-nfe sampler starts from, which
        # the floored rollout never reaches on its own.
        if float(torch.rand(())) < self.ril_r_stop_zero_p:
            r_stop = 0
        else:
            r_stop = int(torch.randint(1, max(k, 2), ()))
        X, frozen = self._rollout_state(x0, prompt_len, r_stop, k)
        if self.ril_recouple:
            rows = self._recouple_targets(X, x0)
            pl = None if prompt_len is None else prompt_len[rows]
            return self._ril_supervise(X, frozen, x0[rows], valid[rows], pl)
        return self._ril_supervise(X, frozen, x0, valid, prompt_len)

    def _ril_supervise(self, X, frozen, x0, valid, prompt_len=None):
        """one grad forward on a rollout state: endpoint ce trains the map on the
        un-committed answer cells, and the detached phi bce calibrates the head on
        the same state. shared by the on-policy (ril) and oracle-agreement
        (ril_oracle) arms. returns (map_ce, phi_bce)."""
        B = X.shape[0]
        zeros = torch.zeros(B, device=self.device)
        out = self.forward_net(X, zeros, return_hidden=self.predictor_shared)
        out, hidden = out if self.predictor_shared else (out, None)

        # scored region: un-committed answer cells (exclude prefix + frozen).
        mask = valid.bool() & (~frozen)
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        if prefix_mask is not None:
            mask = mask & (~prefix_mask)
        maskf = mask.float()
        denom = maskf.sum().clamp(min=1)

        # map endpoint ce (same convention as ATM's boundary ce), masked.
        ce = F.cross_entropy(out.transpose(-1, -2), x0, reduction='none')
        map_ce = (ce * maskf).sum() / denom

        # detached phi bce on the same state (map grad must not touch phi's path).
        phi_bce = out.new_zeros(())
        if self.quality_lambda > 0:
            with torch.no_grad():
                probs = out.softmax(dim=-1)
                if self._content_pad_id is not None:
                    probs = probs.clone()
                    probs[..., self._content_pad_id] = 0.0
                label = (probs.argmax(dim=-1) == x0).float()
            inp = hidden.detach() if self.predictor_shared else probs
            logit = self.predictor(inp).squeeze(-1).float()
            pos_weight = None
            if self.quality_reweight:
                n_pos = (label.bool() & mask).sum().clamp(min=1)
                n_neg = ((~label.bool()) & mask).sum().clamp(min=1)
                pos_weight = n_neg.float() / n_pos.float()
            b = F.binary_cross_entropy_with_logits(
                logit, label, pos_weight=pos_weight, reduction='none')
            phi_bce = (b * maskf).sum() / denom
        return map_ce, phi_bce

    @torch.no_grad()
    def _oracle_rollout_set(self, x0, prompt_len, num_rounds, num_samples):
        """build the oracle-agreement rollout set (no grad). one refinement chain
        per noise sample, run on the num_rounds commit schedule; at round n the
        map output (the n-th map application, preceded by n-1 commits under the
        rule ril_oracle_chain selects) is branched: the cells whose agreement
        with the data p_T(x0) is highest are committed, the rest are renoised,
        and that state joins the rollout set paired with x0. the chain itself
        then continues under the on-policy rule, so the depth-n and depth-(n+1)
        branches share their prefix and the whole sweep costs R-1 forwards rather
        than R(R+1)/2. depth R is skipped: the floor fills every remaining cell on
        the last round, leaving that branch nothing to reconstruct.

        returns (X, frozen, rows): the stacked states, their committed masks, and
        the index of the data row each came from."""
        B, L, V = x0.shape[0], self.num_tokens, self.vocab_size
        dev = self.device
        arangeL = torch.arange(L, device=dev).view(1, L).expand(B, L)
        arangeB = torch.arange(B, device=dev)
        zeros = torch.zeros(B, device=dev)
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        x0_oh = F.one_hot(x0, V).to(self.dtype)
        # the floor fills every remaining cell on the last round, so the depth-R
        # branch has nothing left to reconstruct (empty loss mask). the usable
        # sweep is n=1..R-1, which is also exactly ril's r_stop range.
        if num_rounds < 2:
            raise ValueError('ril_oracle_rounds must be >= 2')
        n_depths = num_rounds - 1
        # 'one' keeps a single random depth per row so the grad batch stays B.
        pick = (torch.randint(0, n_depths * num_samples, (B,), device=dev)
                if self.ril_oracle_depths == 'one' else None)

        states, masks, rows = [], [], []
        chunk = 0
        for _ in range(num_samples):
            X = self.noise_scale * torch.randn(B, L, V, device=dev,
                                               dtype=self.dtype)
            if self.ot_coupling and self.ril_ot_coupling:
                X = self._couple_noise(X, x0)
            frozen = torch.zeros(B, L, dtype=torch.bool, device=dev)
            if prefix_mask is not None:
                X = torch.where(prefix_mask.unsqueeze(-1), x0_oh, X)
                frozen = frozen | prefix_mask
            for r in range(n_depths):
                shared = self._conf_needs_hidden()
                out = self.forward_net(X, zeros, return_hidden=shared)
                out, hidden = out if shared else (out, None)
                probs = out.softmax(dim=-1)
                if self._content_pad_id is not None:
                    probs = probs.clone()
                    probs[..., self._content_pad_id] = 0.0
                rounds_left = num_rounds - r
                unfrozen = (~frozen).sum(dim=1)
                kmin = torch.div(unfrozen + rounds_left - 1, rounds_left,
                                 rounding_mode='floor')

                # branch: commit by agreement with the data instead of by the
                # map's own score. the committed token is x0 itself (which need
                # not be the argmax), so the retained context is correct.
                agree = probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
                sel = self._floored_commit(agree, frozen, kmin, arangeL,
                                           self.ril_oracle_threshold)
                tok_oh = (x0_oh if self.ril_oracle_commit == 'x1'
                          else F.one_hot(probs.argmax(dim=-1), V).to(self.dtype))
                Xb = torch.where(sel.unsqueeze(-1), tok_oh, X)
                fb = frozen | sel
                if self.ril_fresh_noise:
                    Xb = torch.where(fb.unsqueeze(-1), Xb,
                                     self.noise_scale * torch.randn_like(Xb))
                    if prefix_mask is not None:
                        Xb = torch.where(prefix_mask.unsqueeze(-1), x0_oh, Xb)
                keep = arangeB if pick is None else arangeB[pick == chunk]
                if keep.numel() > 0:
                    states.append(Xb[keep])
                    masks.append(fb[keep])
                    rows.append(keep)
                chunk += 1

                # continue the chain on-policy: same commit rule ril uses, so the
                # depth-n branch is preceded by n-1 quality-head/confidence commits.
                if r == n_depths - 1:
                    break
                if self.ril_oracle_chain == 'oracle':
                    commit, tok = sel, x0_oh
                else:
                    conf = self._refinement_conf(probs, hidden)
                    commit = self._floored_commit(conf, frozen, kmin, arangeL,
                                                  self.ril_rollout_threshold)
                    tok = F.one_hot(probs.argmax(dim=-1), V).to(self.dtype)
                X = torch.where(commit.unsqueeze(-1), tok, X)
                frozen = frozen | commit
                if self.ril_fresh_noise:
                    X = torch.where(frozen.unsqueeze(-1), X,
                                    self.noise_scale * torch.randn_like(X))
                    if prefix_mask is not None:
                        X = torch.where(prefix_mask.unsqueeze(-1), x0_oh, X)
        return (torch.cat(states, 0), torch.cat(masks, 0), torch.cat(rows, 0))

    @torch.no_grad()
    def _recouple_targets(self, X, x0):
        """re-pair each rollout state with the batch x0 it matches, by balanced
        ot on _couple_noise's cost ||X_i - x1_j||^2. on a committed cell X_i is a
        one-hot, so the cross term counts token agreement; on an un-committed
        cell it is the gaussian coupling score. returns the target row per state.
        the marginals are uniform, so the n states spread evenly over the b
        targets instead of piling onto whichever x0 is most generic."""
        import ot
        n, L, _ = X.shape
        B = x0.shape[0]
        xsq = (X ** 2).sum(dim=(1, 2), dtype=torch.float32)
        idx = x0.t().unsqueeze(0).expand(n, L, B)
        cross = torch.gather(X, 2, idx).sum(dim=1)
        M = xsq[:, None] + float(L) - 2.0 * cross
        G = ot.emd(np.full(n, 1.0 / n), np.full(B, 1.0 / B),
                   M.float().cpu().numpy())
        return torch.as_tensor(G.argmax(axis=1), device=X.device)

    def _lopd_seed_frac(self):
        """privileged-seed fraction: lopd_seed_max, annealed linearly toward
        lopd_seed_min over lopd_anneal_steps once the term is live. annealing
        keeps the teacher one step ahead of the student instead of ten: a
        teacher that is handed most of the answer is unreachable, and its
        target is a wall rather than a gradient."""
        if self.lopd_anneal_steps <= 0:
            return self.lopd_seed_max
        st = max(0, int(self.global_step) - self.lopd_start_step)
        f = min(1.0, st / self.lopd_anneal_steps)
        return self.lopd_seed_max + f * (self.lopd_seed_min - self.lopd_seed_max)

    def _lopd_weight(self):
        """lopd gate: 0 before lopd_start_step, then a linear ramp to 1."""
        st = int(self.global_step)
        if st < self.lopd_start_step:
            return 0.0
        if self.lopd_warmup_steps <= 0:
            return 1.0
        return min(1.0, (st - self.lopd_start_step) / self.lopd_warmup_steps)

    def _lopd_loss(self, x0, valid, prompt_len=None):
        """privileged-teacher on-policy self-distillation (btm_rm/plan_maze.md
        section 4.4, after LOPD arXiv 2608.13040).

        roll the STUDENT forward under its own commits, which at sampling time
        are wrong about half the cells. then build a TEACHER state from that
        same rollout by additionally pinning a random fraction of true answer
        cells, and supervise the student's per-cell distribution against the
        teacher's. the teacher is the same weights with privileged context, so
        its answer from a partly-wrong state is a target the student can
        actually reach, where hard ce to x0 from that state often is not.

        this differs from rilD, which supervises at states whose committed
        cells are correct by construction (ril_oracle_commit=x1), i.e. states
        the sampler never visits.

        LOPD carries the privilege as retrieved-and-compressed latent tokens;
        here it is pinned cells instead, because the information the maze
        student is missing is the search result (~400 bits of which cells lie
        on a shortest path) rather than a compressible procedure, and a
        bottlenecked latent measurably cannot carry it (plan_maze.md 4.3). the
        privileged margin is therefore diagnostic: with a data seed there is
        nothing to learn about the privilege itself, so the teacher's gain is
        logged and not optimized.

        returns (soft_ce, hard_ce, teacher_gain, seed_frac)."""
        B, L, V = x0.shape[0], self.num_tokens, self.vocab_size
        dev = self.device
        zeros = torch.zeros(B, device=dev)

        # same rollout schedule the ril arms use: a random nfe budget and a
        # random depth within it, plus the pure-noise state the 1-nfe sampler
        # starts from, which the floored rollout never reaches on its own.
        k = self.ril_rounds[int(torch.randint(0, len(self.ril_rounds), ()))]
        if float(torch.rand(())) < self.lopd_r_stop_zero_p:
            r_stop = 0
        else:
            r_stop = int(torch.randint(1, max(k, 2), ()))
        X, frozen = self._rollout_state(x0, prompt_len, r_stop, k)

        # cells still open: not committed by the rollout, not pinned, in the
        # answer region.
        free = valid.bool() & (~frozen)
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        if prefix_mask is not None:
            free = free & (~prefix_mask)

        frac = self._lopd_seed_frac()
        seed = free & (torch.rand(B, L, device=dev) < frac)
        with torch.no_grad():
            x0_oh = F.one_hot(x0, V).to(self.dtype)
            Xt = torch.where(seed.unsqueeze(-1), x0_oh, X)
            t_logits = self.forward_net(Xt, zeros)

        s_logits = self.forward_net(X, zeros)

        # scored region: open cells the teacher was NOT handed, so the student
        # is never asked to match a cell it can read off its own input.
        mask = free & (~seed)
        maskf = mask.float()
        denom = maskf.sum().clamp(min=1)
        soft = (self._soft_ce(s_logits, t_logits, tau=self.lopd_temp)
                * maskf).sum() / denom
        out_ce = F.cross_entropy(
            s_logits.transpose(-1, -2), x0, reduction='none')
        hard = (out_ce * maskf).sum() / denom
        with torch.no_grad():
            ce_t = F.cross_entropy(t_logits.transpose(-1, -2), x0,
                                   reduction='none')
            gain = ((out_ce.detach() - ce_t) * maskf).sum() / denom
        return soft, hard, gain, frac

    def _ril_oracle_loss(self, x0, valid, prompt_len=None):
        """oracle-agreement arm: supervise the map to complete correct partial
        contexts drawn from its own trajectory, at every commit depth n=1..R.
        phi is fit on the same states, so it learns to rank commits by the token
        difficulty the agreement score defines. returns (map_ce, phi_bce)."""
        X, frozen, rows = self._oracle_rollout_set(
            x0, prompt_len, self.ril_oracle_rounds, self.ril_oracle_samples)
        if self.ril_recouple:
            rows = self._recouple_targets(X, x0)
        pl = None if prompt_len is None else prompt_len[rows]
        return self._ril_supervise(X, frozen, x0[rows], valid[rows], pl)

    @torch.no_grad()
    def _ril_remap_rollout(self, x0, prompt_len):
        """rilE rollout (no grad): m applications of the map from UNcoupled
        noise, X <- softmax(T(X)), with no commit and no renoise. mirrors
        generate_samples' num_steps loop exactly (pad suppression there happens
        only at the final argmax, not inside the loop), so the returned state is
        the one a k>1 sampler run actually feeds the map. returns (X, frozen)
        with frozen all-false outside the prefix: nothing is committed, so every
        valid cell is scored."""
        B, L, V = x0.shape[0], self.num_tokens, self.vocab_size
        dev = self.device
        X = self.noise_scale * torch.randn(B, L, V, device=dev, dtype=self.dtype)
        frozen = torch.zeros(B, L, dtype=torch.bool, device=dev)
        zeros = torch.zeros(B, device=dev)
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        prefix_oh = None
        if prefix_mask is not None:
            prefix_oh = F.one_hot(x0, V).to(self.dtype)
            X = torch.where(prefix_mask.unsqueeze(-1), prefix_oh, X)
            frozen = frozen | prefix_mask
        m = self.ril_remap_depths[
            int(torch.randint(0, len(self.ril_remap_depths), ()))]
        for _ in range(m):
            out = self.forward_net(X, zeros, return_hidden=self.predictor_shared)
            out = out[0] if self.predictor_shared else out
            X = out.softmax(dim=-1)
            if prefix_mask is not None:
                X = torch.where(prefix_mask.unsqueeze(-1), prefix_oh, X)
        return X, frozen

    @torch.no_grad()
    def _remap_agreement(self, X, x0, rows):
        """diagnostic for the ot match: mean token agreement between argmax(X)
        and its matched target, against a fixed non-identity pairing. the arm is
        only meaningful while matched > shifted; equality means the match is
        uninformative and the ce is scored against an effectively random row.
        this is the check the RECOUPLE arm failed at real (l, v)."""
        pred = X.argmax(dim=-1)
        shift = torch.roll(torch.arange(x0.shape[0], device=X.device), 1)
        return ((pred == x0[rows]).float().mean(),
                (pred == x0[shift]).float().mean())

    def _ril_remap_loss(self, x0, valid, prompt_len=None):
        """remap self-correction: supervise the map to reconstruct data from its
        OWN output. the target is the batch row that output matches under
        balanced ot, which is what keeps the ce well-posed (see the ctor note).
        returns (map_ce, phi_bce)."""
        X, frozen = self._ril_remap_rollout(x0, prompt_len)
        # a prompt already makes the rollout depend on x0 (the prefix is pinned
        # from the row's own data), so the row's own target is the correct one
        # and re-matching would pair one row's prefix with another's completion.
        if prompt_len is not None:
            return self._ril_supervise(X, frozen, x0, valid, prompt_len)
        rows = self._recouple_targets(X, x0)
        matched, shifted = self._remap_agreement(X, x0, rows)
        self.log('train/rilE_match_agree', matched, sync_dist=True)
        self.log('train/rilE_shift_agree', shifted, sync_dist=True)
        return self._ril_supervise(X, frozen, x0[rows], valid[rows], None)

    def on_before_optimizer_step(self, optimizer):
        # head_only freezes the trunk, so skip the map ema too: otherwise its
        # shadow would drift and the eval-time map would not be the pinned one.
        if not self.head_only:
            super().on_before_optimizer_step(optimizer)
        if self.predictor_ema is not None:
            self.predictor_ema.update(self._predictor_parameters())

    def on_train_start(self):
        super().on_train_start()
        if self.predictor_ema is not None:
            # same ordering as the map ema: load before moving to device
            if self._pending_predictor_ema_state is not None:
                # the ema zips shadows positionally with no length check, so a
                # checkpoint saved with a different head set would silently
                # truncate every ema op. fail loud instead.
                saved = self._pending_predictor_ema_state.get(
                    'shadow_params', [])
                assert len(saved) == len(self._predictor_parameters()), (
                    f'predictor_ema length mismatch: checkpoint has '
                    f'{len(saved)} shadows, model has '
                    f'{len(self._predictor_parameters())} head params. '
                    'warm-starting a lookahead-on model from a pre-lookahead '
                    'checkpoint needs algo.head_only=true (fresh head ema).')
                self.predictor_ema.load_state_dict(self._pending_predictor_ema_state)
                self._pending_predictor_ema_state = None
            self.predictor_ema.move_shadow_params_to_device(self.device)

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        if self.predictor_ema is not None:
            checkpoint['predictor_ema'] = self.predictor_ema.state_dict()

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        if self.predictor_ema is not None:
            # head_only warm-starts a fresh phi, so the pinned ckpt's phi ema
            # belongs to the old head and must not be loaded into it.
            self._pending_predictor_ema_state = (
                None if self.head_only
                else checkpoint.get('predictor_ema', None))

    def _eval_mode(self):
        # apply any pending phi ema before the swap (eval-only modes never run
        # on_train_start).
        if (self.predictor_ema is not None
                and self._pending_predictor_ema_state is not None):
            # positional zip: a shorter saved shadow list would silently copy
            # onto the wrong params (e.g. lookahead-only shadows onto phi).
            saved = self._pending_predictor_ema_state.get('shadow_params', [])
            assert len(saved) == len(self._predictor_parameters()), (
                f'predictor_ema length mismatch at eval: checkpoint has '
                f'{len(saved)} shadows, model has '
                f'{len(self._predictor_parameters())} head params. evaluate a '
                'lookahead-only checkpoint with algo.quality_lambda=0.')
            self.predictor_ema.load_state_dict(self._pending_predictor_ema_state)
            self.predictor_ema.move_shadow_params_to_device(self.device)
            self._pending_predictor_ema_state = None
        super()._eval_mode()
        if self._predictor_parameters():
            if (self.predictor_ema is not None
                    and not getattr(self.config.eval, 'disable_ema', False)):
                self.predictor_ema.store(self._predictor_parameters())
                self.predictor_ema.copy_to(self._predictor_parameters())
            if self.predictor is not None:
                self.predictor.eval()

    def _train_mode(self):
        super()._train_mode()
        if self._predictor_parameters():
            if (self.predictor_ema is not None
                    and not getattr(self.config.eval, 'disable_ema', False)):
                self.predictor_ema.restore(self._predictor_parameters())
            if self.predictor is not None:
                self.predictor.train()

    def _refinement_conf(self, probs, hidden=None):
        # sampling.refinement_conf=lookahead_agree commits by the lookahead
        # head's agreement score instead of phi/softmax (needs a checkpoint
        # with a fitted lookahead head).
        if (str(getattr(self.config.sampling, 'refinement_conf', ''))
                == 'lookahead_agree'
                and getattr(self.backbone, 'lookahead_head', None) is not None):
            return self._lookahead_conf(probs, hidden)
        # sampling.quality_refinement=false forces the base softmax-confidence
        # commit score (standard refinement) on a refine checkpoint.
        if (self.predictor is None
                or not getattr(self.config.sampling, 'quality_refinement', True)):
            return super()._refinement_conf(probs, hidden)
        # shared head scores the trunk state; separate phi scores the map output.
        inp = hidden if self.predictor_shared else probs
        return self.predictor(inp).squeeze(-1).sigmoid()

    # phi val-auc diagnostic: ranking quality of mu vs the correct-token label
    # over phi's scored mask. calibration-free complement to val/quality_loss.
    def _init_quality_auc(self):
        # runs from BTMBase.__init__ before self.quality_lambda is set, so read
        # the gate from config.
        ql = float(getattr(self.config.algo, 'quality_lambda', 0.0))
        self.quality_auc = (torchmetrics.classification.BinaryAUROC()
                            if ql > 0 else None)

    @torch.no_grad()
    def _update_quality_auc(self, x0, valid, prompt_len=None):
        if self.quality_auc is None:
            return
        self.quality_auc = self.quality_auc.to(self.device)
        logit, label, mask = self._quality_preds(x0, valid, prompt_len)
        m = mask.reshape(-1)
        self.quality_auc.update(logit.reshape(-1)[m].sigmoid(),
                                label.reshape(-1)[m].long())


# concrete classes: pair an algo base with a dataset eval mixin.

class AFM_LM(GenPPLEvalMixin, AFM):
    """Autonomous flow on unconditional language sequences (lm1b, owt)."""


class ATM_LM(GenPPLEvalMixin, ATM):
    """Autonomous transport map on unconditional language sequences."""


class AFM_GSM8K(GenPPLEvalMixin, AFM):
    """Autonomous flow on GSM8K sequences (question prefix conditioning)."""


class ATM_GSM8K(GenPPLEvalMixin, ATM):
    """Autonomous transport map on GSM8K sequences (prefix conditioning)."""


class AFM_Sudoku(SolveAccEvalMixin, AFM):
    """Autonomous flow on sudoku sequences (puzzle prefix conditioning)."""


class ATM_Sudoku(SolveAccEvalMixin, ATM):
    """Autonomous transport map on sudoku sequences (prefix conditioning)."""


class REFINE_ATM_LM(GenPPLEvalMixin, REFINE_ATM):
    """REFINE transport map on unconditional language sequences."""

    def _init_eval(self):
        super()._init_eval()
        self._init_quality_auc()

    def validation_step(self, batch, batch_idx):
        loss = super().validation_step(batch, batch_idx)
        valid = batch.get('attention_mask', torch.ones_like(batch['input_ids']))
        self._update_quality_auc(batch['input_ids'], valid,
                                 batch.get('prompt_len', None))
        return loss

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        if self.quality_auc is not None:
            self.quality_auc.reset()

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        if self.quality_auc is not None and self.global_step > 0:
            self.log('val/quality_auc', self.quality_auc.compute(),
                     prog_bar=True, rank_zero_only=False)


class REFINE_ATM_GSM8K(GSM8KTestAccMixin, GenPPLEvalMixin, REFINE_ATM):
    """REFINE transport map on GSM8K sequences (question prefix conditioning)."""


class REFINE_ATM_Sudoku(SolveAccEvalMixin, REFINE_ATM):
    """REFINE transport map on sudoku sequences (puzzle prefix conditioning)."""

    def _init_eval(self):
        super()._init_eval()
        self._init_quality_auc()

    def _sudoku_validation_step(self, batch, batch_idx):
        loss = super()._sudoku_validation_step(batch, batch_idx)
        valid = batch.get('attention_mask', torch.ones_like(batch['input_ids']))
        self._update_quality_auc(batch['input_ids'], valid,
                                 batch.get('prompt_len', None))
        return loss

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        if self.quality_auc is not None:
            self.quality_auc.reset()

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        if self.quality_auc is not None and self.global_step > 0:
            self.log('val/quality_auc', self.quality_auc.compute(),
                     prog_bar=True, rank_zero_only=False)


class MDLM_LM(REFINE_ATM_LM):
    """Masked-diffusion baseline on the DBTM backbone, sampler and quality head
    (reviewer 4w3P follow-up (ii), rebuttals/followup_experiments_plan.md).

    every input row that is not an exact one-hot vertex is replaced by the
    [MASK] one-hot before the backbone, so the shared refinement sampler, the
    clean-context quality head and the self-distillation rollouts all run as
    masked diffusion (commit = unmask, renoise = remask) with no change to their
    code. the training loss is the standard mdlm nelbo with a linear schedule
    (mask rate t, weight 1/t). the backbone stays time-free, like the map."""

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self.mask_id = int(tokenizer.mask_token_id)
        self.mdlm_eps = float(getattr(config.algo, 'mdlm_eps', 1e-3))

    def _mask_rows(self, x_t):
        vert = (x_t.max(dim=-1).values == 1) & (x_t.abs().sum(dim=-1) == 1)
        mask_oh = F.one_hot(torch.tensor(self.mask_id, device=x_t.device),
                            x_t.shape[-1]).to(x_t.dtype)
        return torch.where(vert.unsqueeze(-1), x_t, mask_oh)

    def forward_net(self, x_t, t, use_jvp_attn=False, return_hidden=False):
        out = super().forward_net(self._mask_rows(x_t), t,
                                  use_jvp_attn=use_jvp_attn,
                                  return_hidden=return_hidden)
        logits, hidden = out if return_hidden else (out, None)
        logits = logits.clone()
        logits[..., self.mask_id] = self.neg_infinity
        return (logits, hidden) if return_hidden else logits

    def loss(self, x0, valid, prompt_len=None, weighted=True):
        B, L = x0.shape
        t = self._sample_t(B, t_min=self.mdlm_eps, t_max=1.0).view(B, 1)
        masked = torch.rand(B, L, device=self.device) < t
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        if prefix_mask is not None:
            masked = masked & (~prefix_mask)
        X = F.one_hot(x0, self.vocab_size).to(self.dtype)
        X = torch.where(masked.unsqueeze(-1), torch.zeros_like(X), X)
        zeros = torch.zeros(B, device=self.device)
        logits = self.forward_net(X, zeros)
        ce = F.cross_entropy(logits.float().transpose(1, 2), x0,
                             reduction='none')
        loss_pos = masked.float() * ce / t
        return loss_pos, valid
