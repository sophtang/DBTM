"""
BTM: autonomous discrete flow / transport map for language modeling, GSM8K
reasoning, and sudoku solving. Fixed length L over vocabulary one-hots on a
gaussian-latent interpolant; prefix conditioning is handled by inpainting
(prefix pinned clean, no loss/tangent). prompt_len=None is unconditional.
"""

import copy
import re
import sys

import hydra
import lightning as L
import numpy as np
import omegaconf
import torch
import torch.nn.functional as F
import torchmetrics

# flm imports (via __init__.py sys.path setup)
import btm_lm
import metrics as flm_metrics
import models.ema

from btm_lm.backbone import BTMDIT
from btm_lm.predictor import QualityPredictor, SharedQualityHead
from btm_lm.spline import TorchCubicSpline, build_argmax_schedule
from btm_lm.weight import LossWeightingNetwork


# "name = <expr> <op> <expr>" -- does the generated body compute anything, or
# does it only return a bare name. used by the gsm8k structural metrics.
_ARITH_RE = re.compile(r'=\s*[\w.]+\s*[-+*/]\s*[\w.]+')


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
        # random subset fully clean (fmlm+); 'regime_mix' is clean_context with
        # the three sampler states drawn by name instead of as a byproduct.
        self.pertoken_schedule = str(getattr(ac, 'pertoken_schedule', 'iid'))
        # width of the ar soft frontier as a fraction of the answer region.
        self.ar_band_width = float(getattr(ac, 'ar_band_width', 0.2))
        # regime_mix weights. clean_context draws f ~ U[0,1] and t ~ U[0,1]
        # independently, so how often training sees each of the three states the
        # refinement sampler visits is an accident of that product: measured over
        # 8192x1024 draws, "no context and t < 0.05" -- the nfe-1 start state --
        # gets P = 0.004, and no cell above alpha 0.9 is ever anchored. these name
        # the corners and give each its own mass. both default to 0, which leaves
        # 100% 'mixed' and makes regime_mix identical to clean_context.
        self.regime_p_pure = float(getattr(ac, 'regime_p_pure', 0.0))
        self.regime_p_solo = float(getattr(ac, 'regime_p_solo', 0.0))
        # 'pure' draws t ~ U[0, regime_pure_t]: no context, essentially pure
        # noise. the anchor MUST stay off there (see _loss_pertoken).
        self.regime_pure_t = float(getattr(ac, 'regime_pure_t', 0.10))
        # 'solo' draws t ~ U[regime_solo_t_min, t_max] with no context, so the
        # map has to denoise without outsourcing the answer to clean neighbours.
        # none -> anchor_t_min, the point below which I_t stops identifying x1.
        _st = getattr(ac, 'regime_solo_t_min', None)
        self.regime_solo_t_min = None if _st is None else float(_st)
        if self.regime_p_pure + self.regime_p_solo > 1.0:
            raise ValueError(
                f'regime_p_pure ({self.regime_p_pure}) + regime_p_solo '
                f'({self.regime_p_solo}) exceeds 1; the remainder is the '
                f"'mixed' regime and cannot be negative")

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
        if self._refinement_eval_rounds is not None:
            self._eval_step_counts = list(self._refinement_eval_rounds)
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
        # kept regardless of suppression: the refinement sampler demotes pad in
        # the commit ranking (refinement_pad_conf_scale) without banning it.
        self._pad_id = (int(pad_id) if pad_id is not None
                        and 0 <= int(pad_id) < self.vocab_size else None)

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
            pos = torch.arange(L, device=device).view(1, L)
            t = torch.where(pos < prompt_len.to(device).view(B, 1), clean, t)
        return t

    def _sample_t_regime_mix(self, B, L, prompt_len=None):
        """clean_context with the three states the refinement sampler visits
        drawn by name, shape (B, L). One regime per sequence:

          pure   f=0, t ~ U[0, regime_pure_t]        the nfe-1 start state. no
                 context and alpha -> 1, so the anchor stays OFF here: the ce
                 minimiser with an uninformative input is the unigram marginal,
                 which is what anchor_t_min exists to forbid. transport only.
          mixed  f ~ U[0,1], t ~ _sample_t           rounds 2..R. identical to
                 clean_context, and the regime the context branch of the anchor
                 gate (anchor_ctx_min) is written for.
          solo   f=0, t ~ U[solo_t_min, t_max]       no context to lean on, so
                 the anchor is carried by I_t identifying x1 on its own.

        Weights default to 0/0, i.e. 100% mixed, i.e. exactly clean_context."""
        device = self.device
        p_pure, p_solo = self.regime_p_pure, self.regime_p_solo
        r = torch.rand(B, 1, device=device)
        is_pure = r < p_pure
        is_solo = r >= (1.0 - p_solo)

        # mixed keeps clean_context's draw so the shared path is bit-identical
        # (antithetic sampling / time_reparam / logit_normal all live in there).
        t_mixed = self._sample_t(B).view(B, 1)
        t_pure = self.regime_pure_t * torch.rand(B, 1, device=device)
        solo_lo = (self.regime_solo_t_min if self.regime_solo_t_min is not None
                   else getattr(self, 'anchor_t_min', 0.75))
        t_solo = solo_lo + (self.t_max - solo_lo) * torch.rand(
            B, 1, device=device)
        t_noisy = torch.where(is_pure, t_pure,
                              torch.where(is_solo, t_solo, t_mixed))

        # pure/solo are the no-context regimes, so their clean fraction is 0.
        f = torch.where(is_pure | is_solo, torch.zeros(B, 1, device=device),
                        torch.rand(B, 1, device=device))
        is_context = torch.rand(B, L, device=device) < f
        clean = torch.full((B, L), float(self.t_max), device=device)
        t = torch.where(is_context, clean, t_noisy.expand(B, L))
        if prompt_len is not None:
            pos = torch.arange(L, device=device).view(1, L)
            t = torch.where(pos < prompt_len.to(device).view(B, 1), clean, t)
        return t

    def _sample_t_schedule(self, B, L, prompt_len=None):
        """Route per-token time sampling by ``pertoken_schedule``."""
        if self.pertoken_schedule == 'ar':
            return self._sample_t_autoregressive(B, L, prompt_len)
        if self.pertoken_schedule == 'clean_context':
            return self._sample_t_clean_context(B, L, prompt_len)
        if self.pertoken_schedule == 'regime_mix':
            return self._sample_t_regime_mix(B, L, prompt_len)
        return self._sample_t_pertoken(B, L)

    def forward_net(self, x_t, t, use_jvp_attn=False, return_hidden=False):
        """Raw backbone output (B, L, V). Endpoint -> logits; velocity -> the
        regressed field; transport map -> T(x_t). return_hidden also returns the
        trunk state (B, L, D) for a shared quality head."""
        return self.backbone(x_t, t, use_jvp_attn=use_jvp_attn,
                             return_hidden=return_hidden)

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
        """(B, L) bool mask of the question prefix (positions < prompt_len), or
        None. The rest is the answer region the flow denoises."""
        if prompt_len is None:
            return None
        B, L = x0.shape
        pos = torch.arange(L, device=x0.device).unsqueeze(0)
        return pos < prompt_len.to(x0.device).view(-1, 1)

    def _build_prefix(self, B, prefix_tokens, prefix_lengths, device):
        """Build the (B, L, 1) prefix mask and (B, L, V) clean one-hot used
        to pin the question during sampling. Returns (None, None) when no
        prefix is supplied (unconditional generation)."""
        if prefix_tokens is None or prefix_lengths is None:
            return None, None
        L, V = self.num_tokens, self.vocab_size
        prefix_tokens = prefix_tokens.to(device)
        prefix_lengths = prefix_lengths.to(device)
        P = min(prefix_tokens.shape[1], L)
        ids = torch.zeros(B, L, dtype=torch.long, device=device)
        ids[:, :P] = prefix_tokens[:, :P]
        pos = torch.arange(L, device=device).unsqueeze(0)
        mask = pos < prefix_lengths.view(-1, 1)
        prefix_oh = F.one_hot(ids, V).to(self.dtype)
        return mask.unsqueeze(-1), prefix_oh

    def training_step(self, batch, batch_idx):
        x0 = batch['input_ids']
        valid = batch.get('attention_mask', torch.ones_like(x0))
        prompt_len = batch.get('prompt_len', None)
        loss = self._loss(x0, valid, prompt_len)
        self.log('train/loss', loss, prog_bar=True, sync_dist=True)
        return loss

    def _reduce_loss(self, loss_pos, active, x0, weighted=True):
        """masked per-position mean, with the optional token-type reweighting.
        split out of _loss so a second call to self.loss (the ril clean-context
        term) reduces its (loss_pos, active) exactly the same way."""
        active = active.float()
        if weighted and getattr(self, 'token_type_weight', False):
            w = self._token_weight(x0, active)
            return (loss_pos * active * w).sum() / (active * w).sum().clamp(min=1)
        return (loss_pos * active).sum() / active.sum().clamp(min=1)

    def _loss(self, x0, valid, prompt_len=None, weighted=True):
        loss_pos, active = self.loss(x0, valid, prompt_len, weighted=weighted)
        loss = self._reduce_loss(loss_pos, active, x0, weighted)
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
        optimizer = torch.optim.AdamW(
            self._get_parameters() + self._extra_parameters(), lr=self.lr,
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
        # which step/round count feeds val/gen_ppl, val/sample_entropy and the
        # entropy-gated best-ckpt monitor. null = the smallest, so adding a
        # cheaper nfe to the sweep silently moves checkpoint selection onto it;
        # set eval.select_steps to pin selection while the rest stay logged as
        # val/gen_ppl_steps_{k}.
        sel = getattr(self.config.eval, 'select_steps', None)
        if sel is None:
            self._eval_select_steps = self._eval_step_counts[0]
        else:
            sel = int(sel)
            if sel not in self._eval_step_counts:
                raise ValueError(
                    f'eval.select_steps={sel} is not one of the evaluated step '
                    f'counts {self._eval_step_counts}')
            self._eval_select_steps = sel

    def validation_step(self, batch, batch_idx):
        x0 = batch['input_ids']
        valid = batch.get('attention_mask', torch.ones_like(x0))
        prompt_len = batch.get('prompt_len', None)
        loss = self._loss(x0, valid, prompt_len)
        self.log('val/loss', loss, prog_bar=True, sync_dist=True)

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
        first_k = self._eval_select_steps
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

    def _init_eval(self):
        self.solve_acc = torchmetrics.MeanMetric()
        self._solve_acc_in_val = bool(getattr(
            self.config.eval, 'solve_acc_in_val', True))
        self._solve_acc_val_batches = int(getattr(
            self.config.eval, 'solve_acc_val_batches', 4))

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
        P = int(prompt_len.max())
        prefix = x0[:, :P]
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
        correct = (gen == gt).all(dim=1).float()
        self.solve_acc.update(correct)
        self._last_val_samples = samples.detach().cpu()

    def on_validation_epoch_start(self):
        if self._solve_acc_in_val:
            self.solve_acc.reset()

    def on_validation_epoch_end(self):
        if not self._solve_acc_in_val or self.global_step == 0:
            return
        # .compute() triggers torchmetrics' cross-rank all_reduce, so all ranks
        # must reach it in lockstep.
        acc = self.solve_acc.compute()
        self.log('val/solve_acc', acc, prog_bar=True, rank_zero_only=False)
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
                # structural progress, so a flat 0% accuracy is still readable:
                # acc only moves once the whole chain works, but these move
                # earlier and separate "no program" from "wrong program".
                # static only -- no exec, so the cost is a compile() per
                # response and nothing else.
                n_compiles = n_arith = n_doc = 0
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
                        code = sandbox_gsm8k._extract_code(resp)
                        n_doc += int(code.count("'''") >= 2)
                        n_arith += int(bool(_ARITH_RE.search(code)))
                        try:
                            compile(code, '<gsm8k>', 'exec')
                            n_compiles += 1
                        except SyntaxError:
                            pass
                        if preview is None:
                            preview = (ok, resp)
                acc = n_correct / float(N)
                self.log(f'val/gsm8k_acc_test_T{k}',
                         torch.tensor(acc, device=self.device),
                         on_epoch=True, on_step=False, sync_dist=True)
                # the leading indicators. compile_rate is the fraction that
                # parses at all (the dominant failure is an unterminated
                # docstring, which doc_closed isolates); arith_rate is the
                # fraction that assigns any computed value, i.e. whether the
                # body does arithmetic rather than just returning a name.
                for _name, _v in (('compile_rate', n_compiles),
                                  ('arith_rate', n_arith),
                                  ('doc_closed_rate', n_doc)):
                    self.log(f'val/gsm8k_{_name}_T{k}',
                             torch.tensor(_v / float(N), device=self.device),
                             on_epoch=True, on_step=False, sync_dist=True)
                if self.trainer.global_rank == 0:
                    print(f'[gsm8k_test step={self.global_step} T{k}] '
                          f'acc={acc:.4f} ({n_correct}/{N}) '
                          f'compile={n_compiles / N:.3f} '
                          f'arith={n_arith / N:.3f} '
                          f'doc_closed={n_doc / N:.3f}')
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

        # all-time endpoint anchor (anti-collapse): pins T(I_t) -> x1 for every
        # t >= anchor_t_min, not just the t=1 boundary.
        self.anchor_lambda = float(getattr(config.algo, 'anchor_lambda', 0.0))
        # anchor_t_min may be ANNEALED over training (default: off, constant).
        # the stored value is the schedule's start; the live value is the
        # `anchor_t_min` property below, which every consumer reads.
        self._anchor_t_min0 = float(getattr(config.algo, 'anchor_t_min', 0.0))
        _atm_f = getattr(config.algo, 'anchor_t_min_final', None)
        self.anchor_t_min_final = (None if _atm_f is None or str(_atm_f) == 'None'
                                   else float(_atm_f))
        self.anchor_t_min_anneal_start = int(
            getattr(config.algo, 'anchor_t_min_anneal_start', 0) or 0)
        self.anchor_t_min_anneal_end = int(
            getattr(config.algo, 'anchor_t_min_anneal_end', 0) or 0)
        # context branch of the anchor gate: also fire on a NOISY cell when its
        # sequence carries at least this fraction of clean context, at any t.
        #
        # anchor_t_min alone asks "does I_t identify x1 by itself", which is a
        # statement about t only. measured on the length-1024 simplex, argmax(I_t)
        # recovers x1 with p=0.52 at t=0.81 and p=0.12 at t=0.75 -- so the current
        # band already leans on context at its low end. a fully noised cell with
        # clean neighbours is just a MASK token and its target p(x1_i | context)
        # is perfectly well posed, but the t-only gate switches it off. that
        # masked-token signal is the one thing no other term supplies: transport
        # is self-consistency, endpoint is clean reconstruction, and the distill
        # ce is self-generated.
        #
        # the ill-posed corner is low t AND no context, where the minimiser is
        # the unigram marginal -- so this is an OR with anchor_t_min, never a
        # replacement for it. default > 1 is unsatisfiable, so the gate stays
        # exactly (t >= anchor_t_min) until it is set.
        self.anchor_ctx_min = float(
            getattr(config.algo, 'anchor_ctx_min', 2.0))
        # floor on t for the context branch. context is NOT a substitute for
        # signal: measured on 1-25000 over 320 sequences, the raw anchor nll on
        # noisy cells against the owt unigram marginal (7.47 nats) is
        #
        #   ctx_frac \ alpha   0-.25  .25-.5  .5-.75  .75-.9   .9-1
        #   0.00-0.10           2.92    7.04    8.80   10.47   10.80
        #   0.25-0.50           2.04    5.42    8.06    9.19    9.75
        #   0.75-1.00           2.21    4.60    6.42    8.23    8.59
        #
        # context is worth ~2 nats down each column, but every cell above
        # alpha 0.75 is WORSE than the marginal at every context level -- so its
        # gradient points at the marginal, which is the collapse this whole gate
        # exists to avoid. alpha = 1 - t, so capping alpha is a floor on t.
        # 0.5 (alpha <= 0.5) keeps the region that stays under the marginal at
        # any context; 0.0 disables the floor and restores the t-free branch.
        self.anchor_ctx_t_min = float(
            getattr(config.algo, 'anchor_ctx_t_min', 0.5))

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
            getattr(config.algo, 'quality_token_type_weight', False)) or bool(
            getattr(config.algo, 'ril_token_type_weight', False))
        if _need_tok_w:
            import btm_lm.token_weights as _tw
            code_w = float(getattr(config.algo, 'token_code_weight', 2.0))
            self.token_docstring_weight = float(
                getattr(config.algo, 'token_docstring_weight', 0.3))
            base, quote = _tw.build_token_type_weights(
                self.tokenizer, self.vocab_size, code_w)
            self.register_buffer('_tok_base_w', base, persistent=False)
            self.register_buffer('_tok_quote_ind', quote, persistent=False)

        # trajectory consistency: supervise the map at a shallow chain state
        # against the same chain's decisions taken later. `chain` picks how the
        # no-grad trajectory is built (floored commit, or rilE's non-committing
        # hold), `target` picks whose weights produce it. four modes, one path.
        # see btm_lm/distill_traj_spec.md.
        ac = config.algo
        self.distill_traj = bool(getattr(ac, 'distill_traj', False))
        self.distill_traj_chain = str(
            getattr(ac, 'distill_traj_chain', 'commit'))
        self.distill_traj_target = str(
            getattr(ac, 'distill_traj_target', 'self'))
        self.distill_traj_lambda = float(
            getattr(ac, 'distill_traj_lambda', 0.5))
        self.distill_traj_rounds = int(getattr(ac, 'distill_traj_rounds', 8))
        self.distill_traj_hard = bool(getattr(ac, 'distill_traj_hard', False))
        # what ranks the chain's commit/hold. 'mu' is phi's score, the rule the
        # SAMPLER uses, so train and eval rank alike. 'teacher' ranks by p(x0),
        # the cells the map already agrees with the data on, so retained context
        # is correct by construction. same vocabulary as ril_hold.
        self.distill_traj_commit = str(
            getattr(ac, 'distill_traj_commit', 'mu'))
        self.distill_traj_depth_mode = str(
            getattr(ac, 'distill_traj_depth_mode', 'one'))
        self.distill_traj_zero_p = float(
            getattr(ac, 'distill_traj_zero_p', 0.25))
        _thr = getattr(ac, 'distill_traj_threshold', None)
        self.distill_traj_threshold = None if _thr is None else float(_thr)
        self.distill_traj_renoise = str(
            getattr(ac, 'distill_traj_renoise', 'noise'))
        self.traj_fresh_noise = bool(getattr(ac, 'traj_fresh_noise', True))
        self.traj_data_lambda = float(getattr(ac, 'traj_data_lambda', 0.0))
        self.distill_traj_start_step = int(
            getattr(ac, 'distill_traj_start_step', 0))
        self.distill_traj_warmup_steps = int(
            getattr(ac, 'distill_traj_warmup_steps', 0))
        self.distill_mix_start_step = int(
            getattr(ac, 'distill_mix_start_step', 0))
        self.distill_mix_warmup_steps = int(
            getattr(ac, 'distill_mix_warmup_steps', 0))
        self.distill_mix_final = float(getattr(ac, 'distill_mix_final', 0.5))
        self.distill_teacher_ema = bool(
            getattr(ac, 'distill_teacher_ema', True))
        self.distill_teacher_path = getattr(ac, 'distill_teacher_path', None)
        _dl = getattr(ac, 'distill_traj_depths', None)
        self.distill_traj_depths = (None if _dl is None
                                    else [int(d) for d in _dl])
        # ── self-distillation (the iterdistill arm) ──────────────────
        # train the one-shot map to reproduce the output of the multi-round
        # refinement sampler run under frozen (teacher) weights from the SAME
        # noise draw. unlike ril's map_ce against x0 the target is a
        # deterministic function of z, so the optimum is the teacher map rather
        # than the unconditional marginal. distinct from distill_traj: that arm
        # supervises against the chain's own later decisions with no teacher
        # module, this one against a frozen (optionally refreshed) copy.
        self.self_distill = bool(getattr(ac, 'self_distill', False))
        self.distill_lambda = float(getattr(ac, 'distill_lambda', 1.0))
        self.distill_teacher_rounds = int(
            getattr(ac, 'distill_teacher_rounds', 8))
        self.distill_student_rounds = int(
            getattr(ac, 'distill_student_rounds', 1))
        _dt = getattr(ac, 'distill_threshold', 0.9)
        self.distill_threshold = None if _dt is None else float(_dt)
        # progressive mode: start each step from a partially-committed state at
        # a random depth instead of pure noise.
        self.distill_depth_sampling = bool(
            getattr(ac, 'distill_depth_sampling', False))
        # iterated distillation: refresh the frozen teacher every N steps
        # instead of pinning it forever. within a window the target is fixed,
        # which is what keeps a constant map expensive; across windows the
        # teacher tracks the improving student. 0 = never refresh.
        self.distill_teacher_refresh = int(
            getattr(ac, 'distill_teacher_refresh', 0))
        self.distill_refresh_ema = bool(
            getattr(ac, 'distill_refresh_ema', True))
        # hold the term off until the map is worth distilling: with no teacher
        # checkpoint the teacher IS the student, so before the gate the target
        # is a near-random map's k-round output.
        self.distill_start_step = int(getattr(ac, 'distill_start_step', 0))
        self.distill_warmup_steps = int(getattr(ac, 'distill_warmup_steps', 0))
        # soft target: match softmax(T(x_last)/tau) instead of the one-hot token
        # the teacher committed. tau -> 0 recovers the hard target exactly.
        self.distill_soft = bool(getattr(ac, 'distill_soft', False))
        self.distill_temp = float(getattr(ac, 'distill_temp', 1.0))
        if self.distill_soft and self.distill_temp <= 0:
            raise ValueError('distill_temp must be > 0')
        # rows per fp32 slice in the soft ce; 0 = one slice. see _soft_ce
        self.distill_ce_chunk = int(getattr(ac, 'distill_ce_chunk', 0))
        # how the teacher builds the supervised states. 'commit' is the
        # sampler's rollout (argmax, freeze, dense elsewhere), so deeper states
        # carry hard committed context. 'remap' is the dense ladder
        # X <- softmax(T(X)): nothing committed, nothing frozen, so the depths
        # differ only by how many map applications they have seen.
        self.distill_chain = str(getattr(ac, 'distill_chain', 'commit'))
        if self.distill_chain not in ('commit', 'remap'):
            raise ValueError('distill_chain must be commit|remap')
        if self.distill_chain == 'remap' and self.distill_depth_sampling:
            raise ValueError(
                'distill_depth_sampling rolls the start state with the commit '
                'sampler, which is not on the remap chain; use one or the other')
        _dd = getattr(ac, 'distill_depths', None)
        self.distill_depths = (None if _dd is None
                               else sorted({int(d) for d in _dd}))
        self.distill_depth_mode = str(getattr(ac, 'distill_depth_mode', 'one'))
        if self.distill_depth_mode not in ('all', 'one'):
            raise ValueError('distill_depth_mode must be all|one')
        if self.self_distill:
            if self.distill_traj:
                raise ValueError(
                    'self_distill and distill_traj are separate arms; '
                    'enable exactly one')
            if self.distill_student_rounds < 1:
                raise ValueError('distill_student_rounds must be >= 1')
            if self.distill_depths is not None:
                bad = [d for d in self.distill_depths
                       if d < 0 or d >= self.distill_teacher_rounds]
                if bad:
                    raise ValueError(
                        f'distill_depths {bad} outside '
                        f'[0, {self.distill_teacher_rounds - 1}]: the floor '
                        f'commits every cell on the last round, so depth '
                        f'{self.distill_teacher_rounds} has an empty loss mask')

        # plain list, never a submodule: see _build_distill_teacher.
        self._distill_teacher = []
        if self.distill_traj:
            self._validate_traj()

    def _validate_traj(self):
        N = self.distill_traj_rounds
        if self.distill_traj_chain not in ('commit', 'nocommit'):
            raise ValueError('distill_traj_chain must be commit|nocommit')
        if self.distill_traj_target not in ('self', 'teacher'):
            raise ValueError('distill_traj_target must be self|teacher')
        if self.distill_traj_renoise not in ('noise', 'pred'):
            raise ValueError('distill_traj_renoise must be noise|pred')
        if self.distill_traj_commit not in ('mu', 'teacher'):
            raise ValueError('distill_traj_commit must be mu|teacher')
        if self.distill_traj_commit == 'teacher' and not self.ot_coupling:
            # p(x0) is only informative where the noise was matched to x0;
            # without coupling every row falls back to mu and the arm is
            # silently the mu arm under a different name.
            raise ValueError(
                'distill_traj_commit=teacher needs ot_coupling=true: p(x0) '
                'ranks nothing when the draw is independent of x0')
        if self.distill_traj_depth_mode not in ('one', 'all'):
            raise ValueError('distill_traj_depth_mode must be one|all')
        if not 0.0 <= self.distill_mix_final <= 1.0:
            raise ValueError('distill_mix_final must be in [0, 1]')
        if not 0.0 <= self.distill_traj_zero_p <= 1.0:
            raise ValueError('distill_traj_zero_p must be in [0, 1]')
        if self.traj_data_lambda > 0:
            # nothing anchors to data if every row is uncoupled.
            if self.distill_mix_final >= 1.0:
                raise ValueError(
                    'distill_mix_final must be < 1 when traj_data_lambda > 0')
            # a nocommit chain never freezes, so there is no depth at which the
            # data ce has committed context; recoupling is the only repair and
            # it failed at real (l, v). see the spec's Data CE section.
            if self.distill_traj_chain == 'nocommit':
                raise ValueError(
                    'traj_data_lambda > 0 is not available under '
                    'distill_traj_chain=nocommit: no well-posed data target')
        bad = [d for d in (self.distill_traj_depths or []) if not 0 <= d < N]
        if bad:
            raise ValueError(f'distill_traj_depths {bad} outside [0, {N})')
        if self.distill_traj_target == 'self':
            # at depth N-1 the grad forward and the chain's own last forward run
            # on the identical state under the identical weights, so the target
            # IS the prediction and the term reduces to -(q log q), an entropy
            # minimiser. under target=teacher the nets differ and it is a
            # genuine distillation target, so it is kept there.
            if N < 2:
                raise ValueError(
                    'distill_traj_rounds must be >= 2 when '
                    'distill_traj_target=self')
            if self.distill_traj_depths is not None and (
                    N - 1) in self.distill_traj_depths:
                raise ValueError(
                    f'depth {N - 1} is degenerate under distill_traj_target='
                    'self (target == prediction); drop it or use target=teacher')

    def _traj_default_depths(self):
        N = self.distill_traj_rounds
        return list(range(N - 1)) if self.distill_traj_target == 'self' \
            else list(range(N))

    def _traj_weight(self):
        """consistency weight after the start-step gate and linear warmup."""
        st = int(self.global_step)
        if st < self.distill_traj_start_step:
            return 0.0
        if self.distill_traj_warmup_steps <= 0:
            return self.distill_traj_lambda
        f = ((st - self.distill_traj_start_step)
             / self.distill_traj_warmup_steps)
        return self.distill_traj_lambda * min(1.0, max(0.0, f))

    def _traj_mix_fraction(self):
        """curriculum ramp: fraction of rows drawn from independent noise."""
        st = int(self.global_step)
        if st < self.distill_mix_start_step:
            return 0.0
        if self.distill_mix_warmup_steps <= 0:
            return self.distill_mix_final
        f = (st - self.distill_mix_start_step) / self.distill_mix_warmup_steps
        return self.distill_mix_final * min(1.0, max(0.0, f))

    def _teacher_net(self):
        if not self._distill_teacher:
            raise RuntimeError(
                'a frozen teacher was requested (distill_traj_target=teacher '
                'or self_distill) but it is missing; on_train_start did not run')
        return self._distill_teacher[0]

    def _distill_weight(self):
        """distill_lambda after the start gate and linear warmup."""
        st = int(self.global_step)
        if st < self.distill_start_step:
            return 0.0
        if self.distill_warmup_steps <= 0:
            return self.distill_lambda
        f = (st - self.distill_start_step) / self.distill_warmup_steps
        return self.distill_lambda * min(1.0, max(0.0, f))

    @torch.no_grad()
    def _maybe_refresh_teacher(self):
        """Iterated distillation: copy the student into the frozen teacher every
        distill_teacher_refresh steps. 0 disables it entirely.

        Called from on_train_batch_end, NOT from inside the loss: reading
        state_dict is only safe where no autograd transform is active, and the
        consistency jvp is exactly such a transform. The copy is in place, so
        the teacher module is never reallocated."""
        if (not self.self_distill or self.distill_teacher_refresh <= 0
                or not self._distill_teacher):
            return
        if int(self.global_step) % self.distill_teacher_refresh != 0:
            return
        teacher = self._distill_teacher[0]
        if self.distill_refresh_ema and self.ema is not None:
            # NOT ema.copy_to: it drops every param with requires_grad=false,
            # and the build froze all of them, so copy_to would silently
            # refresh nothing and the teacher would stay pinned at build-time
            # weights.
            for s_param, p in zip(self.ema.shadow_params, teacher.parameters()):
                p.data.copy_(s_param.data)
        else:
            teacher.load_state_dict(self.backbone.state_dict())
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    def _soft_ce(self, student_logits, teacher_logits):
        """Per-cell cross-entropy against the teacher's tempered final
        distribution, H(softmax(T(x_last)/tau), softmax(student/tau)) * tau^2.

        The hard path is the tau -> 0 limit of this, so distill_temp is the dial
        between the two: hard CE is mode-seeking, which is the mechanism that
        costs entropy and compounds across teacher refreshes. tau^2 is the
        standard KD rescaling that keeps the gradient magnitude comparable
        across tau. Constant in the student, so the logged value carries the
        teacher's entropy and does not go to 0.

        Every tensor here is an fp32 [R, L, vocab], the largest allocation in
        the step: under depth_mode=all R is len(depths)*micro, so owt/1024 with
        4 depths and micro 16 is 12.3GB per copy and the unsplit form holds ~6
        of them live -- measured oom on 178GB b200s. distill_ce_chunk splits the
        row dim, which is exact rather than an approximation (rows are
        independent) and caps the transient copies. tgt and logp are still saved
        for the mul's backward, so 2 full copies is the floor no chunk size gets
        under."""
        tau = self.distill_temp
        n = student_logits.shape[0]
        step = self.distill_ce_chunk if self.distill_ce_chunk > 0 else n
        ce = []
        for i in range(0, n, step):
            # the divide already returns a fresh tensor and teacher_logits comes
            # off the no_grad chain, so the pad write is safe in place
            t = teacher_logits[i:i + step].float() / tau
            if self._content_pad_id is not None:
                # match the sampler, which zeroes the pad probability
                t[..., self._content_pad_id] = self.neg_infinity
            tgt = t.softmax(dim=-1)
            del t
            logp = (student_logits[i:i + step].float()
                    / tau).log_softmax(dim=-1)
            ce.append(-(tgt * logp).sum(dim=-1) * (tau ** 2))
        return ce[0] if len(ce) == 1 else torch.cat(ce, 0)

    @torch.no_grad()
    def _teacher_chain(self, X, frozen, num_rounds, depth_list, prefix_mask,
                       prefix_oh):
        """Run the teacher's commit loop from X, snapshotting the state entering
        each depth in depth_list, and return (snaps, final_frozen, final_ids,
        last_logits).

        fresh_noise is off throughout, so the whole trajectory and its answer
        are a deterministic function of the initial X. Every snapshot is a state
        ON the teacher's own path to that answer, which is what lets all of them
        be supervised against the same target. last_logits is None unless
        distill_soft is on; when it is, it holds T(x_last)."""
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
                    prefix_oh=prefix_oh, net=net, last_logits=buf)
                prev = d
            snaps[d] = (cur_X.clone(), cur_f.clone())
        # finish the chain from the deepest snapshot to get the answer
        _, t_frozen, y = self._refine_from(
            cur_X, cur_f, num_rounds, r_stop=num_rounds - prev,
            start_round=prev, threshold=self.distill_threshold,
            fresh_noise=False, prefix_mask=prefix_mask, prefix_oh=prefix_oh,
            net=net, last_logits=buf)
        return snaps, t_frozen, y, buf

    @torch.no_grad()
    def _teacher_chain_remap(self, X, frozen, num_rounds, depth_list,
                             prefix_mask, prefix_oh):
        """Dense teacher chain: X <- softmax(T(X)), no commit, no renoise.
        Returns the same 4-tuple as _teacher_chain.

        Nothing here is ever decoded to argmax, so nothing freezes and every
        valid answer cell is supervised: the depths differ only by how many map
        applications they have seen, where the commit chain's depths differ by
        how much hard context they carry."""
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

    def _self_distill_loss(self, x0, valid, prompt_len=None):
        """CE of the student's one-shot map against the teacher sampler's output
        from the same noise draw.

        direct mode (distill_depth_sampling=false, S=1) starts both at pure
        noise: the teacher commits every cell, so the student is supervised on
        the whole sequence. progressive mode starts both from a state rolled r
        rounds forward under the student's own budget S."""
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

        # progressive: advance to a random depth under the student's own weights
        if self.distill_depth_sampling and S > 1:
            r = int(torch.randint(0, S, ()))
            if r > 0:
                X, frozen, _ = self._refine_from(
                    X, frozen, S, r_stop=r,
                    threshold=self.distill_threshold, fresh_noise=False,
                    prefix_mask=prefix_mask, prefix_oh=prefix_oh)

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

    def _build_distill_teacher(self):
        """Frozen copy of the backbone, built once. Held in a plain list so it
        is not a registered submodule: it must stay out of self.parameters()
        (the optimizer), _get_parameters() (the ema set) and state_dict(), so
        checkpoints trained with this arm stay loadable by every existing eval
        script."""
        # Rotary caches cos/sin as plain attributes, and the sanity-check val
        # runs before this, so if the jvp consistency loss was the first forward
        # to fill them they are functorch TensorWrappers. nothing else notices
        # (ordinary ops work; state_dict skips non-buffers), but deepcopy needs
        # their storage and TensorWrapper has none. drop them; both modules
        # rebuild on their next forward.
        for m in self.backbone.modules():
            if hasattr(m, 'cos_cached'):
                m.seq_len_cached = m.cos_cached = m.sin_cached = None
        teacher = copy.deepcopy(self.backbone)
        if self.distill_teacher_path:
            sd = torch.load(self.distill_teacher_path, map_location='cpu')
            sd = sd.get('state_dict', sd)
            pre = 'backbone.'
            sd = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
            teacher.load_state_dict(sd)
        elif self.distill_teacher_ema and self.ema is not None:
            # the ema weights are what eval measures, so distil from those.
            params = self._get_parameters()
            self.ema.store(params)
            self.ema.copy_to(params)
            teacher.load_state_dict(self.backbone.state_dict())
            self.ema.restore(params)
        teacher.to(self.device).eval().requires_grad_(False)
        self._distill_teacher = [teacher]

    def _traj_renoise(self, X, probs, a, z0):
        """Stand-in for the un-held cells of a nocommit chain. Never the interp
        of x1: these states must be sampler-shaped, so x0 enters only through
        the prefix and the optional coupling of the initial draw. 'pred' mirrors
        generate_nocommit's refinement_renoise='pred'.

        traj_fresh_noise=false hands the un-held cells the chain's OWN initial
        draw z0 rather than an unrelated one. the committing chain gets this for
        free by simply not writing those cells, but here every un-held cell is
        rebuilt every round, so keeping the draw has to be explicit. this chain
        is never ot-coupled, so the reason is not the pairing: it is that the
        whole chain, and therefore the target q, becomes a deterministic
        function of z0. a fresh draw each round injects noise the student's
        input does not carry, so the optimum degrades from the teacher map to an
        average over draws it cannot see."""
        z = (z0 if not self.traj_fresh_noise
             else self.noise_scale * torch.randn_like(X))
        if self.distill_traj_renoise == 'noise':
            return z
        t = (self.anchor_t_min + (self.t_max - self.anchor_t_min)
             * torch.rand(X.shape[0], 1, 1, device=X.device,
                          dtype=torch.float32))
        alpha, _ = self._interp_coeffs(t, a)
        alpha = alpha.to(X.dtype)
        return (1.0 - alpha) * probs.to(X.dtype) + alpha * z

    @torch.no_grad()
    def _traj_chain(self, x0, prompt_len, N, depths, coupled, net, sel=None):
        """One chain, snapshotted at every depth in `depths`, under `net`
        (None = the live map, else a frozen teacher).

        chain='commit' runs the floored freeze the sampler uses and records, per
        cell, the distribution held at the round that cell committed.
        chain='nocommit' runs rilE -- nothing is ever frozen, a growing top-k is
        held at its current categorical state and the rest renoised -- and the
        target is the final round's distribution on every cell, which is genuine
        (no floor rule forces it to a one-hot).

        Returns (X_sel, frozen_sel, q, rows, picked). q is per ORIGINAL row: the
        target is a property of the chain, not of the depth, so it is not
        duplicated across the stack. rows indexes back into the batch."""
        B, L, V = x0.shape[0], self.num_tokens, self.vocab_size
        dev = self.device
        nocommit = self.distill_traj_chain == 'nocommit'
        shared = getattr(self, 'predictor_shared', False)
        zeros = torch.zeros(B, device=dev)

        def _run(state):
            o = (self.forward_net(state, zeros, return_hidden=shared)
                 if net is None else net(state, zeros, return_hidden=shared))
            return o if shared else (o, None)

        X = self.noise_scale * torch.randn(B, L, V, device=dev,
                                           dtype=self.dtype)
        # the nocommit chain is not coupled UNDER THE mu RULE. coupling exists to
        # make the data ce well posed at un-committed cells, and that term is
        # rejected on this chain, so the pairing has no consumer there -- while
        # it would make every state differ from the uncoupled gaussian the
        # sampler starts from, on precisely the states this arm supervises.
        # the teacher rule is the exception: ranking by p(x0) needs the pairing,
        # so that arm couples on both chains.
        oracle = self.distill_traj_commit == 'teacher'
        if self.ot_coupling and (not nocommit or oracle) and bool(coupled.any()):
            idx = coupled.nonzero(as_tuple=True)[0]
            if idx.numel() > 1:
                X[idx] = self._couple_noise(X[idx], x0[idx])
        frozen = torch.zeros(B, L, dtype=torch.bool, device=dev)
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        x0_oh = F.one_hot(x0, V).to(self.dtype)
        if prefix_mask is not None:
            X = torch.where(prefix_mask.unsqueeze(-1), x0_oh, X)
            frozen = frozen | prefix_mask
        pm = (prefix_mask if prefix_mask is not None
              else torch.zeros(B, L, dtype=torch.bool, device=dev))
        n_ans = (~pm).sum(dim=1)
        # the chain's own initial draw, kept for traj_fresh_noise=false on the
        # nocommit chain (the committing chain preserves it by not writing).
        z0 = X.clone() if (nocommit and not self.traj_fresh_noise) else None

        arangeL = torch.arange(L, device=dev).view(1, L).expand(B, L)
        a = self.schedule_exponent if self.self_stopping else 1.0
        q = torch.zeros(B, L, V, device=dev, dtype=self.dtype)
        want, snaps = set(depths), {}
        for r in range(N):
            # snapshot BEFORE the round's forward, so depth 0 is the untouched
            # initial draw -- the state the nfe-1 sampler starts from.
            if r in want:
                snaps[r] = (X.clone(), frozen.clone())
            out, hidden = _run(X)
            probs = out.softmax(dim=-1)
            if self._content_pad_id is not None:
                probs = probs.clone()
                probs[..., self._content_pad_id] = 0.0
            pred = probs.argmax(dim=-1)
            if oracle:
                # rank by p(x0): the cells the map already agrees with the data
                # on, so retained context is correct by construction. only
                # meaningful where the draw was matched to x0, so uncoupled rows
                # (which includes every depth-0 row) keep the sampler's rule.
                agree = probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
            if nocommit:
                if r == N - 1:
                    # nothing was ever committed, so the chain's own last
                    # distribution is the full-horizon target on every cell.
                    q = probs
                    break
                conf = self._refinement_conf(probs, hidden)
                if oracle:
                    conf = torch.where(coupled.unsqueeze(1), agree, conf)
                k = self._nocommit_k(r, N, n_ans)
                held = self._floored_commit(conf, pm, k, arangeL,
                                            self.distill_traj_threshold)
                X = torch.where(held.unsqueeze(-1),
                                F.one_hot(pred, V).to(self.dtype),
                                self._traj_renoise(X, probs, a, z0))
                if prefix_mask is not None:
                    X = torch.where(prefix_mask.unsqueeze(-1), x0_oh, X)
            else:
                conf = self._refinement_conf(probs, hidden)
                if oracle:
                    conf = torch.where(coupled.unsqueeze(1), agree, conf)
                rounds_left = N - r
                unfrozen = (~frozen).sum(dim=1)
                kmin = torch.div(unfrozen + rounds_left - 1, rounds_left,
                                 rounding_mode='floor')
                if r == N - 1:
                    kmin = unfrozen
                commit = self._floored_commit(conf, frozen, kmin, arangeL,
                                              self.distill_traj_threshold)
                q = torch.where(commit.unsqueeze(-1), probs, q)
                X = torch.where(commit.unsqueeze(-1),
                                F.one_hot(pred, V).to(self.dtype), X)
                frozen = frozen | commit
                if r < N - 1 and self.traj_fresh_noise:
                    znew = self.noise_scale * torch.randn_like(X)
                    X = torch.where(frozen.unsqueeze(-1), X, znew)
                    if prefix_mask is not None:
                        X = torch.where(prefix_mask.unsqueeze(-1), x0_oh, X)

        ds = sorted(snaps.keys())
        dsT = torch.tensor(ds, device=dev)
        if self.distill_traj_depth_mode == 'all':
            X_sel = torch.cat([snaps[d][0] for d in ds], 0)
            frozen_sel = torch.cat([snaps[d][1] for d in ds], 0)
            rows = torch.arange(B, device=dev).repeat(len(ds))
            picked = dsT.repeat_interleave(B)
        else:
            arangeB = torch.arange(B, device=dev)
            X_sel = torch.stack([snaps[d][0] for d in ds], 0)[sel, arangeB]
            frozen_sel = torch.stack([snaps[d][1] for d in ds], 0)[sel, arangeB]
            rows = arangeB
            picked = dsT[sel]
        return X_sel, frozen_sel, q, rows, picked

    def _traj_loss(self, x0, valid, prompt_len=None):
        """One chain, one grad forward, two losses.
        Returns (data_ce, cons_ce, picked)."""
        B = x0.shape[0]
        dev = self.device
        N = self.distill_traj_rounds
        depths = (self.distill_traj_depths
                  if self.distill_traj_depths is not None
                  else self._traj_default_depths())

        # draw the per-row depth BEFORE the chain, so depth-0 rows can be forced
        # uncoupled: with nothing frozen their mask is the whole answer region
        # and a data ce there is ril's ill-posed term, whose optimum is the
        # unigram marginal. a depth-0 row with the data ce off IS the direct
        # 8 -> 1 objective.
        sel = None
        n_unc = int(round(self._traj_mix_fraction() * B))
        coupled = torch.ones(B, dtype=torch.bool, device=dev)
        if n_unc > 0:
            coupled[torch.randperm(B, device=dev)[:n_unc]] = False
        if self.distill_traj_depth_mode == 'one':
            sel = torch.randint(0, len(depths), (B,), device=dev)
            if self.distill_traj_zero_p > 0 and 0 in depths:
                # substitute, never append: the grad batch stays B.
                z0 = depths.index(0)
                force = torch.rand(B, device=dev) < self.distill_traj_zero_p
                sel = torch.where(force, torch.full_like(sel, z0), sel)
            coupled = coupled & (torch.tensor(depths, device=dev)[sel] > 0)

        net = (self._teacher_net()
               if self.distill_traj_target == 'teacher' else None)
        X_sel, frozen_sel, q_row, rows, picked = self._traj_chain(
            x0, prompt_len, N, depths, coupled, net, sel=sel)
        out = self.forward_net(X_sel,
                               torch.zeros(X_sel.shape[0], device=dev))

        x0_s, valid_s, q = x0[rows], valid[rows], q_row[rows]
        mask = valid_s.bool() & (~frozen_sel)
        prefix_mask = self._prefix_mask_from_len(
            x0_s, None if prompt_len is None else prompt_len[rows])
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
        if self.traj_data_lambda > 0 and not (
                self.distill_traj_chain == 'nocommit'):
            elig = coupled[rows] & (picked > 0)
            dm = (mask & elig.unsqueeze(1)).float()
            ce = F.cross_entropy(out.transpose(-1, -2), x0_s, reduction='none')
            data_ce = (ce * dm).sum() / dm.sum().clamp(min=1)
        return data_ce, cons_ce, picked

    def on_train_start(self):
        super().on_train_start()
        # built here, after the pending ema state is applied, so the teacher
        # carries the weights eval measures. with no distill_teacher_path this
        # is the student's own current weights, which is the point of the
        # from-scratch arm: distill_start_step holds the term off until they
        # are worth distilling.
        if self.self_distill and not self._distill_teacher:
            self._build_distill_teacher()
        if not self.distill_traj:
            return
        # checked here rather than in the ctor: the ril flags are set by
        # REFINE_ATM.__init__, which runs after this class's.
        if getattr(self, 'refinement_in_loop', False) or getattr(
                self, 'ril_nocommit', False):
            raise ValueError(
                'distill_traj subsumes the ril rollout arms; enable one, '
                'not both')
        if self.distill_traj_target == 'teacher':
            self._build_distill_teacher()

    def on_train_batch_end(self, *args, **kwargs):
        super().on_train_batch_end(*args, **kwargs)
        self._maybe_refresh_teacher()

    def _loss(self, x0, valid, prompt_len=None, weighted=True):
        loss = super()._loss(x0, valid, prompt_len, weighted=weighted)
        # training-only. weighted=false is the stationary val/loss_eval path,
        # and self.training excludes val/loss, which calls this weighted: the
        # term costs N extra forwards and its teacher is not built until
        # on_train_start, which the sanity-check val runs before.
        if weighted and self.self_distill and self.training:
            w = self._distill_weight()
            if w > 0:                  # gated off: skip the teacher chain too
                distill_ce = self._self_distill_loss(x0, valid, prompt_len)
                self.log('train/distill_ce', distill_ce.detach(),
                         sync_dist=True)
                loss = loss + w * distill_ce
            self.log('train/distill_weight', w, sync_dist=True)
        if weighted and self.distill_traj and self.training and (
                self._traj_weight() > 0 or self.traj_data_lambda > 0):
            # gated on the WEIGHT, not just the switch: the chain costs N
            # no-grad forwards plus a grad forward, and under a start-step gate
            # (the pretraining curriculum holds it off for ~50k steps) that is
            # paid every step for a term multiplied by zero. ddp-safe to skip --
            # global_step is synced so every rank skips together, and the term
            # touches no parameter the base loss does not already reach.
            data_ce, cons_ce, picked = self._traj_loss(x0, valid, prompt_len)
            self.log('train/traj_cons_ce', cons_ce.detach(), sync_dist=True)
            self.log('train/traj_weight', self._traj_weight(), sync_dist=True)
            self.log('train/traj_mix_frac', self._traj_mix_fraction(),
                     sync_dist=True)
            # realised depth histogram: without it a chain that never reaches
            # depth 0 reads as "the curriculum did nothing" rather than a bug.
            self.log('train/traj_depth_mean', picked.float().mean(),
                     sync_dist=True)
            self.log('train/traj_depth_zero_frac',
                     (picked == 0).float().mean(), sync_dist=True)
            loss = loss + self._traj_weight() * cons_ce
            if self.traj_data_lambda > 0 and (
                    self.distill_traj_chain == 'commit'):
                self.log('train/traj_data_ce', data_ce.detach(),
                         sync_dist=True)
                loss = loss + self.traj_data_lambda * data_ce
        return loss

    @property
    def anchor_t_min(self):
        """Live anchor gate floor. Constant at the configured value unless
        anchor_t_min_final is set, in which case it moves linearly from that
        value to the final one over
        [anchor_t_min_anneal_start, anchor_t_min_anneal_end] global steps and
        holds flat outside the window.

        LOSS-SIDE ONLY. the gate is read by the endpoint anchor terms; no
        sampling path consumes it, so an eval that loads a checkpoint with
        global_step=0 reads the schedule's start value harmlessly.
        ril_nocommit_t_min (REFINE_ATM.__init__) captures the START value once
        at construction and does NOT track the anneal, which is deliberate:
        it is a rollout knob for the non-committing arms, not a loss gate."""
        a0 = self._anchor_t_min0
        s1 = self.anchor_t_min_anneal_end
        if self.anchor_t_min_final is None or s1 <= self.anchor_t_min_anneal_start:
            return a0
        s0 = self.anchor_t_min_anneal_start
        step = int(self.global_step)
        if step <= s0:
            return a0
        if step >= s1:
            return self.anchor_t_min_final
        return a0 + (self.anchor_t_min_final - a0) * (step - s0) / (s1 - s0)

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
        contrib = {
            'transport': w.get('transport', 1.0) * cons_X,
            'endpoint': self.boundary_lambda * w.get('endpoint', 1.0) * bnd_X,
            'anchor': self.anchor_lambda * w.get('anchor', 1.0) * anc_X,
        }
        if self.semigroup_lambda > 0:
            contrib['semigroup'] = (self.semigroup_lambda
                                    * w.get('semigroup', 1.0) * terms['semigroup'])
        loss_pos = sum(contrib.values())
        # what each term actually contributes to the sum, reduced exactly the
        # way _reduce_loss reduces the total, so the numbers are comparable and
        # add up to train/loss. cons_X is a squared error on the simplex while
        # bnd_X/anc_X are ce in nats, so these are not a priori commensurate.
        if self.training:
            af = active.float()
            denom = af.sum().clamp(min=1)
            for name, c in contrib.items():
                self.log(f'train/term_{name}',
                         (c.detach() * af).sum() / denom, sync_dist=True)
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

    def loss(self, x0, valid, prompt_len=None, weighted=True,
             ctx_mask=None, ctx_value=None):
        active = valid.bool()
        if self.pertoken_alpha:
            return self._loss_pertoken(x0, active, prompt_len, weighted=weighted,
                                       ctx_mask=ctx_mask, ctx_value=ctx_value)
        if ctx_mask is not None:
            raise ValueError(
                'ctx_mask needs algo.pertoken_alpha=true: the per-sequence path '
                'draws one t for the whole row, so a committed context cannot be '
                'held clean while the rest of the row interpolates.')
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
        pred_X, jvp_X = torch.func.jvp(_fn, (I_X,), (idot_X,))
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

    def _loss_pertoken(self, x0, active, prompt_len=None, weighted=True,
                       ctx_mask=None, ctx_value=None):
        """Per-token interpolant (multitask SI, option B). Each token draws an
        independent time, so the terms train on mixed clean/noisy sequences; the
        prefix is pinned clean with zero tangent and the net never reads alpha
        (stays autonomous).

        ctx_mask/ctx_value inpaint a refinement rollout's committed cells as a
        second clean context, on top of the prefix. That is the whole of the
        clean-context ril term: the committed cells are held at their one-hot
        and the UNCOMMITTED cells keep their per-token t, so transport trains at
        every t on the states the sampler actually renoises to (t -> 0 is the
        pure-noise cell the 1-nfe start state is made of) and the endpoint
        anchor still fires only at t >= anchor_t_min. No separate t=0 ce is
        needed and none is well-posed."""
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
        # the rollout's committed cells, inpainted exactly like the prefix: a
        # clean one-hot with zero tangent. they are dropped from the scored set
        # rather than left in it -- on the on-policy arm the committed value can
        # be WRONG, and scoring it would ask the anchor for x0 at a cell whose
        # input is a clean one-hot of a different token, contradicting the
        # T(x1)=x1 boundary the same step enforces. (ctx_mask carries the prefix
        # too when there is one, so on prefix tasks the prefix leaves `active`
        # here; on lm1b prompt_len is None and this is exactly equivalent.)
        if ctx_mask is not None:
            cm = ctx_mask.unsqueeze(-1)
            I_X = torch.where(cm, ctx_value.to(I_X.dtype), I_X)
            idot_X = torch.where(cm, torch.zeros_like(idot_X), idot_X)
            t = torch.where(ctx_mask, torch.full_like(t, float(self.t_max)), t)
            active = active & (~ctx_mask)
        zeros = torch.zeros(B, device=self.device)

        def _fn(Xs):
            return self.forward_net(Xs, zeros, use_jvp_attn=True).softmax(dim=-1)

        pred_X, jvp_X = torch.func.jvp(_fn, (I_X,), (idot_X,))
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
        # clean-context cells are held at exactly t_max by the schedule, and the
        # ctx_mask branch above sets its committed cells to t_max too, so the
        # sequence's context fraction is readable straight off t -- the gate does
        # not need the schedule to hand it anything. (this is the per-token path;
        # the per-sequence branch in loss() draws one scalar t per row and
        # rejects ctx_mask outright, so it has no context to gate on.)
        ctx_frac = (t >= self.t_max).float().mean(dim=1, keepdim=True)
        anc_gate = ((t >= self.anchor_t_min)
                    | ((ctx_frac >= self.anchor_ctx_min)
                       & (t >= self.anchor_ctx_t_min))).float()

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
        return loss_pos, active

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

    @staticmethod
    def _nocommit_k(r, num_rounds, n_ans):
        """rilE top-k budget at round r: ceil((r+1)/R * n_answer), so the held
        set grows to the whole answer region by the last round. unlike the
        floored commit this is recomputed from scratch each round (nothing is
        frozen), so it is an absolute size, not an increment."""
        return torch.div(n_ans * (r + 1) + num_rounds - 1, num_rounds,
                         rounding_mode='floor')

    @staticmethod
    def _truncate_probs(probs, top_k=0, p_nucleus=1.0):
        """Zero out the tail of a (B, L, V) prob tensor and renormalise.
        top_k keeps the k highest-prob tokens; p_nucleus keeps the smallest
        prefix whose cumulative mass reaches p. Both off by default."""
        if top_k and top_k > 0 and top_k < probs.shape[-1]:
            kth = probs.topk(top_k, dim=-1).values[..., -1:]
            probs = probs.masked_fill(probs < kth, 0.0)
        if p_nucleus is not None and 0.0 < p_nucleus < 1.0:
            srt, idx = probs.sort(dim=-1, descending=True)
            cum = srt.cumsum(dim=-1)
            # keep every token up to and INCLUDING the one that crosses p, so
            # at least one token always survives even if its mass exceeds p.
            drop = (cum - srt) >= p_nucleus
            probs = probs.masked_fill(drop.scatter(-1, idx, drop), 0.0)
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def _refinement_conf(self, probs, hidden=None):
        """Per-token commit score for generate_refinement. Base = softmax peak;
        refine_atm overrides this with the learned quality predictor. hidden is
        the trunk state from the same forward, used only by the shared head."""
        return probs.max(dim=-1).values

    def _refine_from(self, X, frozen, num_rounds, r_stop=None, threshold=None,
                     fresh_noise=True, prefix_mask=None, prefix_oh=None,
                     net=None, start_round=0, last_logits=None):
        """Run the floored refinement commit loop from a GIVEN state under a
        given net, and return (X, frozen, ids). net=None runs self.backbone;
        passing a backbone runs the same loop under those weights instead.
        r_stop=None runs the full num_rounds budget.

        With fresh_noise=False the un-committed cells keep the state they were
        handed, so the output is a deterministic function of the initial X. That
        is what makes it usable as a distillation target."""
        B, L, V = X.shape[0], self.num_tokens, self.vocab_size
        if r_stop is None:
            r_stop = num_rounds
        arangeL = torch.arange(L, device=X.device).view(1, L).expand(B, L)
        zeros = torch.zeros(B, device=X.device)
        shared = getattr(self, 'predictor_shared', False)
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
        # soft-x1 feedback: no commit, no renoise, the map's own softmax is fed
        # back mixed with the original noise draw. separate method.
        if bool(getattr(sc, 'soft_x1', False)):
            return self.generate_soft_x1(
                num_samples, num_rounds=num_rounds, prefix_tokens=prefix_tokens,
                prefix_lengths=prefix_lengths)
        # rilE: nothing is ever committed, so the round loop is a different
        # animal (no frozen mask, no committed ids). separate method.
        if not bool(getattr(sc, 'refinement_commit', True)):
            return self.generate_nocommit(
                num_samples, num_rounds=num_rounds, prefix_tokens=prefix_tokens,
                prefix_lengths=prefix_lengths)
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
        # truncation applied to the commit-token decode when temp > 0. both are
        # inference-only and only reshape WHICH token a committed cell takes;
        # the commit ranking/threshold is untouched. temp=0 (argmax) ignores
        # them, since argmax of a truncated dist is the argmax of the original.
        #   top_k    keep the k highest-prob tokens, renormalise. 0 = off.
        #   p_nucleus keep the smallest prefix whose mass >= p. 1.0 = off.
        top_k_trunc = int(getattr(sc, 'top_k', 0) or 0)
        p_nucleus = float(getattr(sc, 'p_nucleus', 1.0) or 1.0)
        # anneal the decode temperature across rounds: temp_r goes linearly from
        # `temperature` (round 0) to `temperature_final` (last round). null =
        # constant `temperature`. hot early rounds explore, cold late rounds
        # commit -- only meaningful with temp > 0.
        _tf = getattr(sc, 'temperature_final', None)
        temp_final = None if _tf is None or str(_tf) == 'None' else float(_tf)
        # experiment: drop the top-k floor so commits are threshold-only (mu>=p);
        # un-committed tokens take their last-round argmax at the end.
        no_floor = bool(getattr(sc, 'refinement_no_floor', False))
        # diagnostic: keep the answer as it stood after every round, so a later
        # pass can ask whether a correct sequence was ever on the table before
        # the last one. inference-only; off by default.
        collect = bool(getattr(sc, 'refinement_collect_rounds', False))
        snaps = []
        # the commit mask entering each round. snaps merges committed ids with
        # the current argmax, so on its own it cannot say which cells were
        # actually frozen -- the figures need that split.
        fsnaps = []
        # pad is the most confident class in the answer region (72% of top-1
        # share), so under confidence ordering it clears the threshold in round
        # 0-1 and freezes the program's EXTENT before any body exists. scaling
        # its commit score defers that decision without banning the token: the
        # top-k floor still commits every cell by the last round, and pad's
        # predicted identity is untouched. 1.0 = off.
        pad_scale = float(getattr(sc, 'refinement_pad_conf_scale', 1.0))
        # renoise the UN-committed cells to a soft mix of the map's own softmax
        # and the ORIGINAL noise draw, instead of to noise:
        #     X_uncommitted = a * P + (1 - a) * z0
        # null = off (keep the existing behaviour exactly). the commit rule,
        # ranking, threshold and the one-hot freeze of committed cells are all
        # unchanged -- this ONLY changes what the un-frozen cells carry into the
        # next round. a=1.0 feeds back pure P; a=0.0 is the round-0 draw.
        # unlike generate_soft_x1 (which commits nothing and reads ~1%), the
        # hard-commit ratchet is kept intact here.
        _sr = getattr(sc, 'refinement_soft_renoise_alpha', None)
        soft_renoise_a = (None if _sr is None or str(_sr) == 'None'
                          else float(_sr))

        V, L = self.vocab_size, self.num_tokens
        device = self.device
        B = num_samples
        prefix_mask, prefix_oh = self._build_prefix(
            B, prefix_tokens, prefix_lengths, device)

        X = self.noise_scale * torch.randn(B, L, V, device=device,
                                           dtype=self.dtype)
        # the round-0 draw, retained only for soft renoise (see above). the
        # prefix is pinned into X below; z0 keeps the raw draw, which is all the
        # mix needs since the prefix is re-pinned after every mix.
        z0 = X.clone() if soft_renoise_a is not None else None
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
            shared = getattr(self, 'predictor_shared', False)
            out = self.forward_net(X, zeros, return_hidden=shared)
            out, hidden = out if shared else (out, None)
            probs = out.softmax(dim=-1)
            if self._content_pad_id is not None:
                probs = probs.clone()
                probs[..., self._content_pad_id] = 0.0
            temp_r = temp
            if temp_final is not None and num_rounds > 1:
                temp_r = temp + (temp_final - temp) * (r / (num_rounds - 1))
            # a small temp_r makes probs.pow(1/temp_r) underflow to an all-zero
            # row (and 1/0 is inf), which makes multinomial device-assert. below
            # this floor the distribution is argmax in all but name, so take it.
            if temp_r > 1e-2:
                tp = probs.float().clamp_min(1e-30).log().div(temp_r).softmax(dim=-1)
                tp = self._truncate_probs(tp, top_k_trunc, p_nucleus)
                pred = torch.multinomial(tp.view(-1, V), 1).view(B, L).to(torch.long)
            else:
                pred = probs.argmax(dim=-1)
            conf = self._refinement_conf(probs, hidden)
            if pad_scale != 1.0 and self._pad_id is not None:
                conf = torch.where(pred == self._pad_id, conf * pad_scale, conf)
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
            # Build the one-hot state directly in the latent dtype.
            committed = torch.zeros_like(X).scatter_(-1, pred.unsqueeze(-1), 1)
            X = torch.where(commit.unsqueeze(-1), committed, X)
            del committed
            frozen = frozen | commit
            if collect:
                snaps.append(torch.where(frozen, ids, pred).cpu())
                fsnaps.append(frozen.cpu())
            if bool(frozen.all()):
                break
            if soft_renoise_a is not None:
                # committed cells keep their one-hot; un-committed cells take
                # a*P + (1-a)*z0. `probs` is this round's map output, already
                # pad-zeroed above.
                soft = (soft_renoise_a * probs.to(self.dtype)
                        + (1.0 - soft_renoise_a) * z0)
                X = torch.where(frozen.unsqueeze(-1), X, soft)
                if prefix_mask is not None:
                    X = torch.where(prefix_mask, prefix_oh, X)
            elif fresh:
                znew = self.noise_scale * torch.randn(
                    B, L, V, device=device, dtype=self.dtype)
                X = torch.where(frozen.unsqueeze(-1), X, znew)
                if prefix_mask is not None:
                    X = torch.where(prefix_mask, prefix_oh, X)

        self._last_round_ids = snaps if collect else None
        self._last_round_frozen = fsnaps if collect else None
        return torch.where(frozen, ids, pred)

    @torch.no_grad()
    def generate_soft_x1(self, num_samples, num_rounds=None, prefix_tokens=None,
                         prefix_lengths=None):
        """Soft-x1 feedback sampler. Nothing is committed and nothing is
        renoised: the map's own softmax is fed back, mixed with the ORIGINAL
        noise draw.

            X_0 = z,   P_k = softmax(T(X_k)),   X_k+1 = a*P_k + (1-a)*z

        num_rounds is the network-call budget, so it IS the nfe: 1 reproduces
        the one-shot argmax baseline, 2 is the scheme's "soft x1". Contrast with
        generate_refinement, which feeds back a HARD one-hot and freezes it, and
        with generate_nocommit, which holds a top-k and renoises the rest with a
        fresh draw each round. Reached via sampling.soft_x1=true; the mix
        coefficient is sampling.soft_x1_alpha (default 0.75)."""
        sc = self.config.sampling
        if num_rounds is None:
            num_rounds = int(getattr(sc, 'refinement_rounds', 2))
        if isinstance(num_rounds, (list, omegaconf.ListConfig)):
            num_rounds = num_rounds[0]
        K = max(1, int(num_rounds))
        a = float(getattr(sc, 'soft_x1_alpha', 0.75))

        V, L = self.vocab_size, self.num_tokens
        device = self.device
        B = num_samples
        prefix_mask, prefix_oh = self._build_prefix(
            B, prefix_tokens, prefix_lengths, device)
        z = self.noise_scale * torch.randn(B, L, V, device=device,
                                           dtype=self.dtype)
        if prefix_mask is not None:
            z = torch.where(prefix_mask, prefix_oh, z)
        X = z
        zeros = torch.zeros(B, device=device)
        probs = None
        for r in range(K):
            self._log_refine_round(r, torch.tensor(float(L)))
            probs = self.forward_net(X, zeros).softmax(dim=-1)
            if self._content_pad_id is not None:
                probs = probs.clone()
                probs[..., self._content_pad_id] = 0.0
            X = a * probs.to(self.dtype) + (1.0 - a) * z
            if prefix_mask is not None:
                X = torch.where(prefix_mask, prefix_oh, X)
        pred = probs.argmax(dim=-1)
        if prefix_mask is not None:
            pred = torch.where(prefix_mask.squeeze(-1),
                               prefix_oh.argmax(dim=-1), pred)
        return pred

    @torch.no_grad()
    def generate_nocommit(self, num_samples, num_rounds=None,
                          prefix_tokens=None, prefix_lengths=None):
        """Non-committing refinement sampler (the rilE arm's eval path). Same
        round structure as ``generate_refinement``, but nothing is ever frozen:
        each round re-ranks EVERY answer position by the quality score, holds the
        top k_r = ceil((r+1)/R * n_answer) at their current categorical state,
        and renoises the rest. A token held at round r can still be corrected at
        round r+1, and the answer is simply the last round's argmax everywhere.

        Training renoises the un-held cells to the interpolant of x1, which is not
        available here; ``sampling.refinement_renoise`` picks the stand-in:
        'pred' (default) lifts toward the map's own current prediction at the same
        t range the arm trained on, 'noise' drops them to pure noise. Reached via
        ``sampling.refinement_commit=false``."""
        sc = self.config.sampling
        if num_rounds is None:
            num_rounds = int(getattr(sc, 'refinement_rounds', 8))
        if isinstance(num_rounds, (list, omegaconf.ListConfig)):
            num_rounds = num_rounds[0]
        num_rounds = max(1, int(num_rounds))
        # extra hold rule on top of the top-k, mirroring the committing sampler's
        # (conf >= p) | floor. null = top-k only.
        thr = getattr(sc, 'refinement_nocommit_threshold', None)
        thr = None if thr is None else float(thr)
        temp = float(getattr(sc, 'temperature', 0.0))
        renoise = str(getattr(sc, 'refinement_renoise', 'pred'))
        collect = bool(getattr(sc, 'refinement_collect_rounds', False))
        snaps = []
        t_min = float(getattr(self, 'ril_nocommit_t_min', self.anchor_t_min))
        a = self.schedule_exponent if self.self_stopping else 1.0

        V, L = self.vocab_size, self.num_tokens
        device = self.device
        B = num_samples
        prefix_mask, prefix_oh = self._build_prefix(
            B, prefix_tokens, prefix_lengths, device)
        arangeL = torch.arange(L, device=device).view(1, L).expand(B, L)
        pm2 = (prefix_mask.squeeze(-1) if prefix_mask is not None
               else torch.zeros(B, L, dtype=torch.bool, device=device))
        n_ans = (~pm2).sum(dim=1)

        X = self.noise_scale * torch.randn(B, L, V, device=device,
                                           dtype=self.dtype)
        if prefix_mask is not None:
            X = torch.where(prefix_mask, prefix_oh, X)
        zeros = torch.zeros(B, device=device)
        shared = getattr(self, 'predictor_shared', False)
        pred = torch.zeros(B, L, dtype=torch.long, device=device)
        n_free = n_ans
        for r in range(num_rounds):
            self._log_refine_round(r, n_free.float().mean())
            out = self.forward_net(X, zeros, return_hidden=shared)
            out, hidden = out if shared else (out, None)
            probs = out.softmax(dim=-1)
            if self._content_pad_id is not None:
                probs = probs.clone()
                probs[..., self._content_pad_id] = 0.0
            if temp > 0:
                tp = probs.pow(1.0 / temp)
                tp = tp / tp.sum(dim=-1, keepdim=True)
                pred = torch.multinomial(tp.view(-1, V), 1).view(B, L)
            else:
                pred = probs.argmax(dim=-1)
            if collect:
                snaps.append(
                    (torch.where(pm2, prefix_oh.argmax(dim=-1), pred)
                     if prefix_mask is not None else pred).cpu())
            if r == num_rounds - 1:
                break
            conf = self._refinement_conf(probs, hidden)
            k = self._nocommit_k(r, num_rounds, n_ans)
            held = self._floored_commit(conf, pm2, k, arangeL, thr)
            n_free = n_ans - held.sum(dim=1)
            pred_oh = F.one_hot(pred, V).to(self.dtype)
            z = self.noise_scale * torch.randn(B, L, V, device=device,
                                               dtype=self.dtype)
            if renoise == 'noise':
                free = z
            else:
                t = t_min + (self.t_max - t_min) * torch.rand(
                    B, 1, 1, device=device, dtype=torch.float32)
                alpha, _ = self._interp_coeffs(t, a)
                alpha = alpha.to(z.dtype)
                free = (1.0 - alpha) * pred_oh + alpha * z
            X = torch.where(held.unsqueeze(-1), pred_oh, free)
            if prefix_mask is not None:
                X = torch.where(prefix_mask, prefix_oh, X)
        if prefix_mask is not None:
            pred = torch.where(pm2, prefix_oh.argmax(dim=-1), pred)
        self._last_round_ids = snaps if collect else None
        return pred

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


class REFINE_ATM(ATM):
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
        # apply the phase-1 token-type weight to the ROLLOUT endpoint ce too.
        # _reduce_loss already weights the base loss and the ril clean-context
        # term, but _ril_supervise reduces with a plain masked mean -- and on the
        # holdT_* arms (ril_depths=all -> _ril_loss_all_depths) that is where the
        # rollout gradient lives, so token_type_weight alone never reached it.
        # SEPARATE from token_type_weight on purpose: a run already training
        # under token_type_weight=true keeps its exact reduction if it resumes.
        self.ril_token_type_weight = bool(
            getattr(ac, 'ril_token_type_weight', False))
        rr = getattr(ac, 'ril_rounds', [2, 4, 8])
        self.ril_rounds = [int(x) for x in rr]
        # ot-couple the rollout's initial noise to x0. worth it only where the
        # match carries information: at lm1b's (l, v) the minibatch cost matrix
        # concentrates and the emd solution is a random permutation.
        self.ril_ot_coupling = bool(getattr(ac, 'ril_ot_coupling', True))
        # redraw the uncommitted cells every rollout round (true = the behaviour
        # every run through 08-03 had). false keeps the round-0 draw, so the
        # rollout state is a function of ONE z and the ot coupling applied to it
        # is not discarded after round 0. pair with
        # sampling.refinement_fresh_noise=false to keep train and eval matched.
        self.ril_fresh_noise = bool(getattr(ac, 'ril_fresh_noise', True))
        # which commit depths of the rollout get supervised. 'one' is the
        # behaviour of every run to date: a single scalar r_stop for the WHOLE
        # batch, so a step trains on one depth. 'all' scores every depth of one
        # chain, matching the sweep _oracle_rollout_set and rilE's
        # ril_nocommit_depths already do. names mirror that knob deliberately.
        # under 'all', shift the kept window down by one: keep depths
        # 0..r_stop-1 instead of 1..r_stop. depth 0 is the pure-noise start the
        # 1-nfe sampler actually begins from, and the floored rollout never
        # returns to it, so the default window has never supervised it (only
        # ril_r_stop_zero_p on the 'one' path ever reaches it). the kept COUNT
        # is unchanged, and the chain runs one round fewer, so this is strictly
        # cheaper than the default window.
        self.ril_depths_from_zero = bool(
            getattr(ac, 'ril_depths_from_zero', False))
        self.ril_depths = str(getattr(ac, 'ril_depths', 'one'))
        if self.ril_depths not in ('all', 'one'):
            raise ValueError(
                f'ril_depths must be all|one, got {self.ril_depths}')
        # cap on kept depths under 'all': the grad batch is depths * B, and
        # ril_rounds=[2,4,8] yields 1/3/7 depths. 0 disables the cap.
        self.ril_depths_max = int(getattr(ac, 'ril_depths_max', 3))
        # commit-rule score on the COMMITTING rollout, split out of
        # ril_teacher_context so the ranking can be varied without changing the
        # committed value. '' = leave it to the teacher_context branch.
        self.ril_hold = str(getattr(ac, 'ril_hold', ''))
        if self.ril_hold not in ('', 'mu', 'teacher'):
            raise ValueError(
                f'ril_hold must be mu|teacher or empty, got {self.ril_hold}')
        # phi's bce target on rollout states: 'argmax' = 1[argmax T(x) == x0],
        # 'threshold' = the teacher rule 1[p(x0) >= ril_rollout_threshold].
        self.ril_quality_label = str(
            getattr(ac, 'ril_quality_label', 'threshold'))
        if self.ril_quality_label not in ('threshold', 'argmax'):
            raise ValueError(
                f'ril_quality_label must be threshold|argmax, got '
                f'{self.ril_quality_label}')
        # probability of drawing r_stop=0, the pure-noise state the 1-nfe sampler
        # actually starts from. 0.0 reproduces the old never-zero behaviour.
        self.ril_r_stop_zero_p = float(getattr(ac, 'ril_r_stop_zero_p', 0.0))
        # commit threshold for the rollout. none keeps the floor-only rule; a
        # float mirrors generate_refinement's (conf >= p) | floor.
        rt = getattr(ac, 'ril_rollout_threshold', None)
        self.ril_rollout_threshold = None if rt is None else float(rt)
        # anchor time for the ril endpoint ce. a rollout state's uncommitted
        # cells are pure noise, so map_ce is an UNGATED anchor at t=0: its
        # minimiser is p(x0 | state), which with an uninformative context is the
        # unigram marginal -- exactly what algo.anchor_t_min forbids in the base
        # loss. > 0 renoises those cells to the interpolant I_t at
        # t ~ U[ril_anchor_t_min, t_max] instead, so the ce is only scored where
        # I_t identifies x1 and the context no longer has to carry the signal.
        # 0.0 keeps pure noise (the state is unchanged, bit for bit).
        self.ril_anchor_t_min = float(getattr(ac, 'ril_anchor_t_min', 0.0))
        # clean-context ril: replace the bare t=0 map_ce with the FULL base loss
        # (transport at every t + endpoint anchor at t >= anchor_t_min + the
        # T(x1)=x1 boundary) on an interpolant whose committed cells are
        # inpainted from a rollout, exactly the way the prefix is.
        #
        # this is NOT a new loss. pertoken_schedule=clean_context already holds a
        # per-sequence bernoulli subset clean at t_max and renoises the rest --
        # its own docstring calls that "the partially-committed distribution the
        # refinement sampler queries". the only thing this knob changes is WHERE
        # that clean subset comes from:
        #   base   subset ~ bernoulli(f), values = x0            (random, correct)
        #   ril    subset = the rollout's commit set,            (on-policy order,
        #          values = what the rollout committed            teacher or own)
        # so it is a distribution-matching fix to a loss that already works, not
        # a second differently-posed term bolted next to it. the on-policy
        # variant is the only one that ever puts a WRONG token in the context,
        # which is the error-recovery signal base clean_context cannot produce.
        #
        # it also dissolves the trilemma the separate map_ce runs into: that ce
        # needs x0 in the cells it scores, but the sampler renoises those cells
        # to PURE NOISE, so any x0 placed there to make it well-posed moves
        # training off the inference state. sweeping t instead covers the whole
        # path -- t -> 0 IS the pure-noise cell the sampler visits -- with
        # transport carrying the low-t end, where it is well-posed against a
        # self-consistency target, while the anchor stays gated above
        # anchor_t_min where I_t identifies x0. no ril_anchor lift is needed,
        # and ril_r_stop_zero_p stops being dangerous (and becomes redundant):
        # at r_stop=0 nothing is committed and the term degenerates to a plain
        # clean_context draw rather than to an unconditional ce.
        self.ril_context_loss = bool(getattr(ac, 'ril_context_loss', False))
        # teacher rollout: rank by the map's probability on the GROUND-TRUTH
        # token and commit x0 itself, so the context is correct by construction
        # and map_ce conditions on real data. without it the committed context is
        # the map's own argmax, which on an unconditional dataset (no prompt_len)
        # carries no information about x0 and leaves the unigram marginal as the
        # ce minimiser. trades away the recover-from-your-own-errors signal that
        # is the point of ril on conditional data.
        self.ril_teacher_context = bool(getattr(ac, 'ril_teacher_context', False))
        if self.ril_teacher_context and self.ril_rollout_threshold is None:
            raise ValueError(
                'ril_teacher_context needs ril_rollout_threshold: it is both '
                'the rollout commit rule and phi\'s label criterion.')
        # scheduled sampling on the teacher rollout: per-cell probability that a
        # commit takes x0 rather than the map's own argmax, annealed 1.0 ->
        # ril_teacher_p_end over ril_teacher_anneal_steps. only the committed
        # VALUE is mixed -- the ranking and phi's bce label stay on the teacher
        # rule -- so the mix bites exactly on the cells the map gets wrong, which
        # is the error-recovery signal teacher context otherwise throws away.
        # 1.0 (the default) commits x0 everywhere: the old behaviour, bit for bit.
        self.ril_teacher_p_end = float(getattr(ac, 'ril_teacher_p_end', 1.0))
        self.ril_teacher_anneal_steps = int(
            getattr(ac, 'ril_teacher_anneal_steps', 0))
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
        self.ril_oracle_depths = str(getattr(ac, 'ril_oracle_depths', 'all'))
        if self.ril_oracle_depths not in ('all', 'one'):
            raise ValueError(
                f'ril_oracle_depths must be all|one, got '
                f'{self.ril_oracle_depths}')
        # rilE: non-committing on-policy rollout (third separate arm). nothing is
        # frozen -- each round re-ranks every answer cell by phi's mu, holds the
        # top-k at their CURRENT categorical state, and renoises the rest to the
        # interpolant, so a token held at round r can still be fixed at r+1. the
        # state is supervised by the base losses (transport + anchor) over the
        # WHOLE answer region, held cells included: pulling a held-but-wrong token
        # back to x1 is the self-correction signal. see btm_lm/RILE_PLAN.md.
        self.ril_nocommit = bool(getattr(ac, 'ril_nocommit', False))
        if self.ril_nocommit and (self.refinement_in_loop or self.ril_oracle):
            raise ValueError(
                'ril_nocommit, ril_oracle and refinement_in_loop are separate '
                'arms; enable exactly one')
        self.ril_nocommit_rounds = int(getattr(ac, 'ril_nocommit_rounds', 4))
        if self.ril_nocommit and self.ril_nocommit_rounds < 1:
            raise ValueError('ril_nocommit_rounds must be >= 1')
        self.ril_nocommit_samples = int(getattr(ac, 'ril_nocommit_samples', 1))
        # renoise time floor for the un-held cells. they are the only thing
        # keeping the anchor well-posed when the held context is wrong, so this
        # tracks anchor_t_min rather than 0 (the base loss already refuses to
        # anchor below it).
        nm = getattr(ac, 'ril_nocommit_t_min', None)
        self.ril_nocommit_t_min = (self.anchor_t_min if nm is None
                                   else float(nm))
        nt = getattr(ac, 'ril_nocommit_threshold', None)
        self.ril_nocommit_threshold = None if nt is None else float(nt)
        # 'one' keeps one random depth per row (grad batch B, all depths covered
        # in expectation); 'all' supervises every depth each step (grad batch
        # rounds*samples*B). a rollout state is (b, l, v), so 'all' is sudoku-only.
        # redraw the un-held cells' noise every round (true = the behaviour of
        # every rilE run to date). false sends them back to the chain's own
        # coupled z0 instead, so the pairing is not discarded after round 0 and
        # the chain is a function of ONE draw. mirrors ril_fresh_noise on the
        # committing rollout. pair with ril_nocommit_t_min=0 to have the un-held
        # cells sit at (or near) that draw rather than 75-100% of the way to x0.
        self.ril_nocommit_fresh_noise = bool(
            getattr(ac, 'ril_nocommit_fresh_noise', True))
        # cap on kept depths under ril_nocommit_depths='all'. same role as
        # ril_depths_max on the committing rollout: the grad batch is
        # rounds*samples*B without it. 0 disables.
        self.ril_nocommit_depths_max = int(
            getattr(ac, 'ril_nocommit_depths_max', 3))
        self.ril_nocommit_depths = str(getattr(ac, 'ril_nocommit_depths', 'one'))
        if self.ril_nocommit_depths not in ('all', 'one'):
            raise ValueError(
                f'ril_nocommit_depths must be all|one, got '
                f'{self.ril_nocommit_depths}')
        # what the un-held cells are renoised toward. 'x1' keeps them on the base
        # loss's own interpolant family (the anchor stays well-posed from step 0,
        # at the cost of ground truth in the training input -- phi is calibrated
        # on the leak-free state instead). 'pred' lifts toward the map's own
        # prediction: no leak, but the anchor only sharpens once the map is good.
        self.ril_nocommit_target = str(getattr(ac, 'ril_nocommit_target', 'x1'))
        if self.ril_nocommit_target not in ('x1', 'pred'):
            raise ValueError(
                f'ril_nocommit_target must be x1|pred, got '
                f'{self.ril_nocommit_target}')
        # phi's label on the rollout state: hard 1[argmax T == x1], or the soft
        # agreement p_T(x1) (step 2 of the algorithm) as a bce target.
        # which score ranks the held set. 'mu' = phi's sigmoid (what the sampler
        # ranks by); 'teacher' = p(x0), the map's probability on the TRUE token,
        # i.e. 1 - (distance of the true token from 1).
        self.ril_nocommit_hold = str(getattr(ac, 'ril_nocommit_hold', 'mu'))
        if self.ril_nocommit_hold not in ('mu', 'teacher'):
            raise ValueError(
                f'ril_nocommit_hold must be mu|teacher, got '
                f'{self.ril_nocommit_hold}')
        self.ril_nocommit_quality_label = str(
            getattr(ac, 'ril_nocommit_quality_label', 'argmax'))
        if self.ril_nocommit_quality_label not in ('argmax', 'agree'):
            raise ValueError(
                f'ril_nocommit_quality_label must be argmax|agree, got '
                f'{self.ril_nocommit_quality_label}')
        # chain seed. 'noise' is the sampler's own start state. 'interp' seeds at
        # I_t(x1, z) instead, which ties the chain to x0 from round 0: on
        # UNCONDITIONAL data (lm1b/owt) a noise-seeded chain generates a different
        # sample entirely, so the held tokens are wrong-sentence errors rather
        # than the near-misses the sampler makes, and phi's label collapses to
        # all-zeros exactly as the ot_coupling docstring warns.
        self.ril_nocommit_seed = str(getattr(ac, 'ril_nocommit_seed', 'noise'))
        if self.ril_nocommit_seed not in ('noise', 'interp'):
            raise ValueError(
                f'ril_nocommit_seed must be noise|interp, got '
                f'{self.ril_nocommit_seed}')
        # rollout-only random prefix split for unconditional data (the other fix
        # for the same tie-to-x0 problem). null = off; the base loss never sees it.
        pf = getattr(ac, 'ril_nocommit_prefix_frac', None)
        self.ril_nocommit_prefix_frac = None if pf is None else float(pf)
        if self.quality_lambda > 0:
            if self.predictor_shared:
                self.predictor = SharedQualityHead(
                    config, dim_in=int(config.model.hidden_size))
            else:
                self.predictor = QualityPredictor(
                    config, vocab_size=self.vocab_size)
            if config.training.ema > 0:
                # phi gets its own ema; separate decay allowed, defaulting to the
                # map's training.ema.
                qd = getattr(ac, 'quality_ema_decay', None)
                decay = (float(qd) if qd is not None
                         else float(config.training.ema))
                self.predictor_ema = models.ema.ExponentialMovingAverage(
                    self._predictor_parameters(), decay=decay)

    def _predictor_parameters(self):
        return list(self.predictor.parameters())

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
        # lever 1: on-policy refinement-in-the-loop term (map recovery + phi
        # calibration on the map's own partial commits). gated by the phi warmup
        # so it starts once the map is non-degenerate.
        if weighted and self.refinement_in_loop and not self.ril_context_loss:
            map_ce, phi_bce = self._refinement_in_loop_loss(x0, valid, prompt_len)
            factor = self._quality_factor()
            self.log('train/ril_map_ce', map_ce.detach(), sync_dist=True)
            self.log('train/ril_phi_bce', phi_bce.detach(), sync_dist=True)
            if self.ril_teacher_context and self.ril_teacher_p_end < 1.0:
                self.log('train/ril_teacher_p', self._ril_teacher_p(),
                         sync_dist=True)
            loss = loss + factor * self.ril_lambda * (
                map_ce + self.quality_lambda * phi_bce)
        # lever 1, merged formulation: the same rollout, but its committed cells
        # become a clean context for the FULL base loss instead of the context
        # for a separate t=0 ce. phi's bce is unchanged and rides the same
        # rollout.
        if weighted and self.refinement_in_loop and self.ril_context_loss:
            ctx_loss, phi_bce = self._ril_clean_context_loss(
                x0, valid, prompt_len, weighted)
            factor = self._quality_factor()
            self.log('train/ril_ctx_loss', ctx_loss.detach(), sync_dist=True)
            self.log('train/ril_phi_bce', phi_bce.detach(), sync_dist=True)
            if self.ril_teacher_context and self.ril_teacher_p_end < 1.0:
                self.log('train/ril_teacher_p', self._ril_teacher_p(),
                         sync_dist=True)
            loss = loss + factor * self.ril_lambda * (
                ctx_loss + self.quality_lambda * phi_bce)
        # oracle-agreement arm: same supervision, but on rollout states whose
        # committed context is correct by construction.
        if weighted and self.ril_oracle:
            map_ce, phi_bce = self._ril_oracle_loss(x0, valid, prompt_len)
            factor = self._quality_factor()
            self.log('train/rilD_map_ce', map_ce.detach(), sync_dist=True)
            self.log('train/rilD_phi_bce', phi_bce.detach(), sync_dist=True)
            loss = loss + factor * self.ril_lambda * (
                map_ce + self.quality_lambda * phi_bce)
        # rilE (non-committing): the base terms on states whose held context is
        # the map's own, revisable, possibly-wrong prediction. combined here
        # rather than through _combine_loss: there is no boundary term to act as
        # gaw's reference, so gradient_adaptive_weighting does not apply to it.
        if weighted and self.ril_nocommit:
            tr, anc, phi_bce = self._ril_nocommit_loss(x0, valid, prompt_len)
            factor = self._quality_factor()
            self.log('train/rilE_transport', tr.detach(), sync_dist=True)
            self.log('train/rilE_anchor', anc.detach(), sync_dist=True)
            self.log('train/rilE_phi_bce', phi_bce.detach(), sync_dist=True)
            loss = loss + factor * self.ril_lambda * (
                tr + self.anchor_lambda * anc + self.quality_lambda * phi_bce)
        return loss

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

    def _ril_teacher_conf(self, probs, x0):
        """the map's probability on the ground-truth token. under
        ril_teacher_context this is both the rollout's commit score and, via
        (>= ril_rollout_threshold), phi's bce label, so the head is trained to
        predict exactly the decision the teacher made."""
        return probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)

    def _ril_teacher_p(self):
        """current scheduled-sampling probability: linear from 1.0 down to
        ril_teacher_p_end over ril_teacher_anneal_steps, flat after."""
        if self.ril_teacher_p_end >= 1.0:
            return 1.0
        if self.ril_teacher_anneal_steps <= 0:
            return self.ril_teacher_p_end
        frac = min(1.0, self.global_step / self.ril_teacher_anneal_steps)
        return 1.0 + (self.ril_teacher_p_end - 1.0) * frac

    @torch.no_grad()
    def _ril_interp(self, x1_oh, z):
        """lift the already-drawn rollout noise z to the interpolant I_t at a
        per-row t ~ U[ril_anchor_t_min, t_max]. z is reused rather than redrawn
        so the anchored state and the pure-noise state phi is calibrated on are
        the same sample, differing only by the injected signal."""
        t = (self.ril_anchor_t_min + (self.t_max - self.ril_anchor_t_min)
             * torch.rand(z.shape[0], 1, 1, device=z.device, dtype=z.dtype))
        a = self.schedule_exponent if self.self_stopping else 1.0
        alpha, _ = self._interp_coeffs(t, a)
        return (1.0 - alpha) * x1_oh + alpha * z

    @torch.no_grad()
    def _rollout_state(self, x0, prompt_len, r_stop, num_rounds,
                       collect=False):
        """on-policy partial refinement rollout (no grad). runs r_stop rounds of
        the floored mu-ranked commit loop from noise, committing the map's OWN
        argmax each round (may be wrong), and returns (X, frozen): the committed
        state and its frozen mask. under ril_teacher_context the ranking is the
        ground-truth probability and the committed value is x0 itself, so the
        context is correct. returns (X, X_phi, frozen); X_phi is the pure-noise
        version of the same state under ril_anchor_t_min > 0 (phi is calibrated
        there because that is the state the sampler queries) and None otherwise.
        collect=True instead snapshots the state after EVERY round r=1..r_stop
        and returns them stacked, so one rollout yields every commit depth
        rather than only its endpoint. the chain is unchanged -- the snapshots
        are taken along the same trajectory -- so the sweep costs r_stop
        forwards, not r_stop(r_stop+1)/2, the same trick _oracle_rollout_set
        uses. returns (X, X_phi, frozen, rows) in that mode, rows being the data
        index each stacked state came from.

        mirrors generate_refinement's floored default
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
        snaps = []
        arangeL = torch.arange(L, device=dev).view(1, L).expand(B, L)
        zeros = torch.zeros(B, device=dev)
        # same commit ordering the sampler will use, read from the one knob so
        # train and eval cannot drift: left_to_right commits the leftmost
        # un-committed cells (strictly positional, no threshold), confidence
        # commits the top-scoring ones plus anything over the threshold.
        order_mode = str(getattr(
            self.config.sampling, 'refinement_order', 'confidence'))
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        prefix_oh = None
        if prefix_mask is not None:
            prefix_oh = F.one_hot(x0, V).to(self.dtype)
            X = torch.where(prefix_mask.unsqueeze(-1), prefix_oh, X)
            frozen = frozen | prefix_mask
        if collect and self.ril_depths_from_zero and r_stop > 0:
            # keep 0..r_stop-1 instead of 1..r_stop: snapshot the start state
            # here and run one round fewer, so the kept count is the same and
            # the deepest round's forward is not spent on a state nobody scores.
            snaps.append((X.clone(), frozen.clone()))
            r_stop -= 1
        for r in range(r_stop):
            out = self.forward_net(X, zeros, return_hidden=self.predictor_shared)
            out, hidden = out if self.predictor_shared else (out, None)
            probs = out.softmax(dim=-1)
            if self._content_pad_id is not None:
                # softmax already returns a fresh tensor and this method is
                # no_grad, so the clone was a redundant (B,L,V) copy -- 200mb
                # per round at B=4, and it scales with MICRO.
                probs[..., self._content_pad_id] = 0.0
            if self.ril_teacher_context:
                tgt = x0
                conf = self._ril_teacher_conf(probs, x0)
                p = self._ril_teacher_p()
                if p < 1.0:
                    mix = torch.rand(x0.shape, device=x0.device)
                    tgt = torch.where(mix < p, x0, probs.argmax(dim=-1))
            else:
                tgt = probs.argmax(dim=-1)
                conf = self._refinement_conf(probs, hidden)
            # ril_teacher_context historically fixed BOTH the committed value
            # and the ranking together. ril_hold splits them, so the commit rule
            # can be varied while the value stays put: 'mu' ranks by phi (what
            # the sampler ranks by), 'teacher' by p(x0). unset leaves whatever
            # the branch above chose, which is the pre-08-04 behaviour.
            if self.ril_hold == 'mu':
                conf = self._refinement_conf(probs, hidden)
            elif self.ril_hold == 'teacher':
                conf = self._ril_teacher_conf(probs, x0)
            conf = conf.masked_fill(frozen, -1.0)
            rounds_left = num_rounds - r
            unfrozen = (~frozen).sum(dim=1)
            kmin = torch.div(unfrozen + rounds_left - 1, rounds_left,
                             rounding_mode='floor')
            if order_mode == 'left_to_right':
                rank_score = (L - arangeL).float().masked_fill(frozen, -1.0)
            else:
                rank_score = conf
            order = rank_score.argsort(dim=1, descending=True)
            rank = torch.empty_like(order)
            rank.scatter_(1, order, arangeL)
            force = rank < kmin.unsqueeze(1)
            if (order_mode != 'left_to_right'
                    and self.ril_rollout_threshold is not None):
                force = force | (conf >= self.ril_rollout_threshold)
            commit = force & (~frozen)
            # in-place form of
            #   X = torch.where(commit, one_hot(tgt), X)
            # which allocated TWO (B,L,V) tensors per round (the one_hot temp
            # and the where's output). zero the committed cells, then add 1.0 at
            # tgt only where commit -- un-committed cells get +0.0, so the
            # result is the same one-hot/noise mix. X is a fresh tensor owned by
            # this method and the collect path snapshots X.clone(), so nothing
            # downstream aliases it.
            X.masked_fill_(commit.unsqueeze(-1), 0.0)
            X.scatter_add_(-1, tgt.unsqueeze(-1),
                           commit.to(X.dtype).unsqueeze(-1))
            frozen = frozen | commit
            # re-noise the still-uncommitted cells (fresh noise, prefix pinned).
            # ril_fresh_noise=false skips the redraw so those cells keep the
            # round-0 draw for the whole rollout -- which is also the only way
            # the ot coupling applied to that draw above survives past round 0,
            # and the only way the rollout state is a function of a single z.
            # mirrors sampling.refinement_fresh_noise on the eval side; set both
            # together or train and eval see different rollout distributions.
            if self.ril_fresh_noise:
                znew = self.noise_scale * torch.randn_like(X)
                X = torch.where(frozen.unsqueeze(-1), X, znew)
                if prefix_mask is not None:
                    X = torch.where(prefix_mask.unsqueeze(-1), prefix_oh, X)
            if collect:
                # snapshot AFTER the renoise: this is exactly the state round
                # r+1 would be handed, and exactly what _ril_supervise scores.
                snaps.append((X.clone(), frozen.clone()))
        # the loop leaves the uncommitted cells holding their renoise draw, so X
        # doubles as z there. the anchored arm scores the map on the interpolant
        # lift of that draw and keeps the pure-noise state for phi.
        def _lift(Xs, fz, ids):
            """apply the anchor lift to one state. identical to the endpoint
            path below; factored so every collected depth gets the same
            treatment rather than only the last."""
            if self.ril_anchor_t_min <= 0.0:
                return Xs, None
            x1_oh = F.one_hot(ids, V).to(Xs.dtype)
            return (torch.where(fz.unsqueeze(-1), Xs,
                                self._ril_interp(x1_oh, Xs)), Xs)

        if collect:
            if not snaps:                       # r_stop=0: the start state only
                snaps = [(X, frozen)]
            rows = torch.arange(B, device=dev).repeat(len(snaps))
            xs = torch.cat([s[0] for s in snaps], 0)
            fz = torch.cat([s[1] for s in snaps], 0)
            xa, xp = _lift(xs, fz, x0[rows])
            return xa, xp, fz, rows

        xa, xp = _lift(X, frozen, x0)
        return xa, xp, frozen

    def _refinement_in_loop_loss(self, x0, valid, prompt_len=None):
        """lever 1: supervise the map to recover from its own partial commits.
        roll r_stop rounds (no grad) under a randomly chosen nfe schedule, then
        one grad forward on the committed state: endpoint ce trains the map on the
        un-committed answer cells, and the detached phi bce calibrates the 1-nfe
        head on the same on-policy trajectory state. under ril_teacher_context
        the commits are ground truth, so this trains the conditional map rather
        than error recovery, and phi's label becomes the teacher's commit rule.
        returns (map_ce, phi_bce)."""
        if self.ril_depths == 'all':
            return self._ril_alldepth_loss(x0, valid, prompt_len)
        k, r_stop = self._ril_draw_schedule()
        X, X_phi, frozen = self._rollout_state(x0, prompt_len, r_stop, k)
        return self._ril_supervise(X, frozen, x0, valid, prompt_len,
                                   phi_X=X_phi)

    def _ril_alldepth_loss(self, x0, valid, prompt_len=None):
        """supervise EVERY commit depth of one rollout instead of a single
        endpoint.

        the default path draws ONE scalar r_stop for the whole batch, so a
        512-sequence step trains on exactly one depth and coverage happens only
        in expectation across steps. that is both high-variance and a poor match
        for what the sampler does, which is to pass through every depth in
        sequence. here the chain is run once to its deepest useful round and
        every intermediate state is scored, so a step covers the whole schedule.

        depths are capped at ril_depths_max because the grad batch scales with
        the number kept: ril_rounds=[2,4,8] gives 1/3/7 depths, so uncapped k=8
        would put 7*B sequences through the graph. when the cap bites the kept
        depths are drawn WITHOUT replacement, so coverage stays unbiased across
        steps rather than always favouring the shallow end."""
        k = self.ril_rounds[int(torch.randint(0, len(self.ril_rounds), ()))]
        deepest = max(k - 1, 1)
        X, X_phi, frozen, rows = self._rollout_state(
            x0, prompt_len, deepest, k, collect=True)
        n_d = rows.shape[0] // x0.shape[0]
        cap = self.ril_depths_max
        if cap and n_d > cap:
            B = x0.shape[0]
            keep = torch.randperm(n_d, device=rows.device)[:cap]
            idx = torch.cat([torch.arange(B, device=rows.device) + d * B
                             for d in keep.tolist()])
            X, frozen, rows = X[idx], frozen[idx], rows[idx]
            X_phi = None if X_phi is None else X_phi[idx]
        pl = None if prompt_len is None else prompt_len[rows]
        return self._ril_supervise(X, frozen, x0[rows], valid[rows], pl,
                                   phi_X=X_phi)

    def _ril_draw_schedule(self):
        """sample an nfe schedule and how much on-policy context is already
        committed. r_stop=0 is the pure-noise state the 1-nfe sampler starts
        from, which the floored rollout never reaches on its own."""
        k = self.ril_rounds[int(torch.randint(0, len(self.ril_rounds), ()))]
        if float(torch.rand(())) < self.ril_r_stop_zero_p:
            r_stop = 0
        else:
            r_stop = int(torch.randint(1, max(k, 2), ()))
        return k, r_stop

    def _ril_clean_context_loss(self, x0, valid, prompt_len=None, weighted=True):
        """lever 1, merged with the base loss. roll r_stop rounds (no grad),
        then inpaint the committed cells into the per-token interpolant as a
        clean context and run the FULL base loss on it: transport at every t,
        endpoint anchor at t >= anchor_t_min, boundary at x1.

        the uncommitted cells keep their own per-token t, so the term trains on
        the whole path between the pure-noise cell the sampler renoises to
        (t -> 0) and the near-clean cell (t -> 1), instead of on the single t=0
        state _ril_supervise scores. that is what makes it well-posed without
        putting x0 into the cells it scores: at low t the signal is transport,
        which is well-posed against a self-consistency target, and the endpoint
        anchor -- the term whose minimiser is the unigram marginal when the
        state carries no x0 -- stays gated to t >= anchor_t_min.

        phi's bce is unchanged and rides the same rollout, so the head is still
        calibrated on the on-policy state. returns (ctx_loss, phi_bce)."""
        k, r_stop = self._ril_draw_schedule()
        X, X_phi, frozen = self._rollout_state(x0, prompt_len, r_stop, k)
        # X holds the committed one-hot exactly where frozen is set (under
        # ril_anchor_t_min > 0 the lift touches only the UNcommitted cells), so
        # it doubles as the context value and nothing else needs to be returned.
        loss_pos, active = self.loss(x0, valid, prompt_len, weighted=weighted,
                                     ctx_mask=frozen, ctx_value=X)
        ctx_loss = self._reduce_loss(loss_pos, active, x0, weighted)
        _, phi_bce = self._ril_supervise(X, frozen, x0, valid, prompt_len,
                                         phi_X=X_phi)
        return ctx_loss, phi_bce

    def _ril_supervise(self, X, frozen, x0, valid, prompt_len=None, phi_X=None):
        """one grad forward on a rollout state: endpoint ce trains the map on the
        un-committed answer cells, and the detached phi bce calibrates the head on
        the same state. shared by the on-policy (ril) and oracle-agreement
        (ril_oracle) arms. phi_X (the pure-noise state, passed only under
        ril_anchor_t_min > 0) moves phi's calibration off the anchored state,
        where the map is right almost everywhere and the bce labels would
        saturate positive. returns (map_ce, phi_bce)."""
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
        if self.ril_token_type_weight:
            # _token_weight renormalises to mean 1 over the passed region, so
            # the ce magnitude (and ril_lambda's meaning) is unchanged; only the
            # split across token roles moves.
            w = self._token_weight(x0, maskf)
            map_ce = ((ce * maskf * w).sum()
                      / (maskf * w).sum().clamp(min=1))
        else:
            map_ce = (ce * maskf).sum() / denom

        # detached phi bce on the same state (map grad must not touch phi's path).
        phi_bce = out.new_zeros(())
        if self.quality_lambda > 0:
            if phi_X is None:
                p_out, p_hidden = out, hidden
            else:
                # phi's input is detached either way, so this forward carries no
                # graph.
                with torch.no_grad():
                    p_out = self.forward_net(
                        phi_X, zeros, return_hidden=self.predictor_shared)
                    p_out, p_hidden = (p_out if self.predictor_shared
                                       else (p_out, None))
            with torch.no_grad():
                probs = p_out.softmax(dim=-1)
                if self._content_pad_id is not None:
                    # fresh tensor under no_grad; the clone was a redundant
                    # (3*B, L, V) copy on the supervise path.
                    probs[..., self._content_pad_id] = 0.0
                # phi's bce target. 'argmax' asks "did the map get this cell
                # right", i.e. 1[argmax T(x) == x0] on the SAME state the map
                # was scored on -- the label the sampler needs, since at
                # inference phi has to rank cells by whether the map's own
                # output can be trusted. 'threshold' is the pre-08-04 teacher
                # rule, 1[p(x0) >= thr], which teaches phi the teacher's commit
                # decision instead.
                if (self.ril_quality_label == 'argmax'
                        or not self.ril_teacher_context):
                    label = (probs.argmax(dim=-1) == x0).float()
                else:
                    label = (self._ril_teacher_conf(probs, x0)
                             >= self.ril_rollout_threshold).float()
            inp = p_hidden.detach() if self.predictor_shared else probs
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

        returns (X, X_phi, frozen, rows): the stacked states, their pure-noise
        counterparts (None unless ril_anchor_t_min > 0), their committed masks,
        and the index of the data row each came from."""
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

        anchored = self.ril_anchor_t_min > 0.0
        states, raw, masks, rows = [], [], [], []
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
                out = self.forward_net(X, zeros,
                                       return_hidden=self.predictor_shared)
                out, hidden = out if self.predictor_shared else (out, None)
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
                Xc = torch.where(sel.unsqueeze(-1), tok_oh, X)
                fb = frozen | sel
                Xb = torch.where(fb.unsqueeze(-1), Xc,
                                 self.noise_scale * torch.randn_like(Xc))
                if prefix_mask is not None:
                    Xb = torch.where(prefix_mask.unsqueeze(-1), x0_oh, Xb)
                if anchored:
                    Xa = torch.where(fb.unsqueeze(-1), Xc,
                                     self._ril_interp(x0_oh, Xb))
                    if prefix_mask is not None:
                        Xa = torch.where(prefix_mask.unsqueeze(-1), x0_oh, Xa)
                keep = arangeB if pick is None else arangeB[pick == chunk]
                if keep.numel() > 0:
                    states.append((Xa if anchored else Xb)[keep])
                    if anchored:
                        raw.append(Xb[keep])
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
                X = torch.where(frozen.unsqueeze(-1), X,
                                self.noise_scale * torch.randn_like(X))
                if prefix_mask is not None:
                    X = torch.where(prefix_mask.unsqueeze(-1), x0_oh, X)
        return (torch.cat(states, 0), torch.cat(raw, 0) if anchored else None,
                torch.cat(masks, 0), torch.cat(rows, 0))

    def _ril_oracle_loss(self, x0, valid, prompt_len=None):
        """oracle-agreement arm: supervise the map to complete correct partial
        contexts drawn from its own trajectory, at every commit depth n=1..R.
        phi is fit on the same states, so it learns to rank commits by the token
        difficulty the agreement score defines. returns (map_ce, phi_bce)."""
        X, X_phi, frozen, rows = self._oracle_rollout_set(
            x0, prompt_len, self.ril_oracle_rounds, self.ril_oracle_samples)
        pl = None if prompt_len is None else prompt_len[rows]
        return self._ril_supervise(X, frozen, x0[rows], valid[rows], pl,
                                   phi_X=X_phi)

    # ── rilE: non-committing on-policy rollout ───────────────────────────

    def _nocommit_state(self, z, held, pred_ids, tgt_ids, t, x1_oh,
                        prefix_mask, with_phi=False):
        """rebuild a rilE state from its parts: held cells at the map's own
        token, the rest at the interpolant I_t toward tgt_ids, prefix pinned.
        deterministic given (z, held, pred_ids, tgt_ids, t), so the rollout can
        store those instead of the dense (b, l, v) state and the loss still sees
        the exact tensor the chain saw. returns (X, X_phi, idot): the state, the
        inference-visible version phi is calibrated on (un-held cells at the raw
        draw, no x1 injected; None unless with_phi), and the interpolant velocity
        (zero on held and prefix cells, like the base loss pins the prefix)."""
        V = self.vocab_size
        a = self.schedule_exponent if self.self_stopping else 1.0
        alpha, idot_coef = self._interp_coeffs(t.view(-1, 1, 1), a)
        alpha = alpha.to(z.dtype)
        idot_coef = idot_coef.to(z.dtype)
        held_oh = F.one_hot(pred_ids, V).to(z.dtype)
        tgt_oh = F.one_hot(tgt_ids, V).to(z.dtype)
        h3 = held.unsqueeze(-1)
        X = torch.where(h3, held_oh, (1.0 - alpha) * tgt_oh + alpha * z)
        idot = torch.where(h3, torch.zeros_like(z), idot_coef * (tgt_oh - z))
        X_phi = torch.where(h3, held_oh, z) if with_phi else None
        if prefix_mask is not None:
            p3 = prefix_mask.unsqueeze(-1)
            X = torch.where(p3, x1_oh, X)
            idot = torch.where(p3, torch.zeros_like(idot), idot)
            if with_phi:
                X_phi = torch.where(p3, x1_oh, X_phi)
        return X, X_phi, idot

    @torch.no_grad()
    def _nocommit_rollout_set(self, x0, prompt_len, num_rounds, num_samples):
        """build the rilE rollout set (no grad). one chain per initial noise
        sample: apply the map, hold the top-k_r answer cells (ranked by phi's mu,
        k_r = ceil((r+1)/R * n_answer)) at their current categorical state WITHOUT
        freezing them, renoise the rest to I_t, repeat. because nothing is
        committed, the chain state after round r IS the depth-(r+1) training
        state, so the whole n=1..R sweep costs R forwards and needs no branch.

        returns (z, held, pred_ids, tgt_ids, t, rows): the parts each state is
        rebuilt from and the index of the data row it came from. only z is dense,
        so the set costs one (b, l, v) tensor per kept depth."""
        B, L, V = x0.shape[0], self.num_tokens, self.vocab_size
        dev = self.device
        a = self.schedule_exponent if self.self_stopping else 1.0
        arangeL = torch.arange(L, device=dev).view(1, L).expand(B, L)
        arangeB = torch.arange(B, device=dev)
        zeros = torch.zeros(B, device=dev)
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        x1_oh = F.one_hot(x0, V).to(self.dtype)
        pm = (prefix_mask if prefix_mask is not None
              else torch.zeros(B, L, dtype=torch.bool, device=dev))
        # the top-k budget is over answer cells only; the prefix is pinned and
        # never enters the ranking (it sorts last inside _floored_commit).
        n_ans = (~pm).sum(dim=1)
        # 'one' keeps a single random depth per row so the grad batch stays B.
        pick = (torch.randint(0, num_rounds * num_samples, (B,), device=dev)
                if self.ril_nocommit_depths == 'one' else None)
        # under 'all' the grad batch is rounds*samples*B; cap it the same way
        # the committing rollout does. depths are chosen without replacement so
        # coverage stays unbiased rather than always favouring the shallow end.
        keep_d = None
        cap = self.ril_nocommit_depths_max
        n_tot = num_rounds * num_samples
        if pick is None and cap and n_tot > cap:
            keep_d = set(torch.randperm(n_tot)[:cap].tolist())

        zs, helds, preds, tgts, ts, rows = [], [], [], [], [], []
        chunk = 0
        for _ in range(num_samples):
            z0 = self.noise_scale * torch.randn(B, L, V, device=dev,
                                                dtype=self.dtype)
            if self.ril_nocommit_seed == 'interp':
                t0 = (self.ril_nocommit_t_min
                      + (self.t_max - self.ril_nocommit_t_min)
                      * torch.rand(B, 1, 1, device=dev, dtype=torch.float32))
                alpha0, _ = self._interp_coeffs(t0, a)
                X = (1.0 - alpha0.to(z0.dtype)) * x1_oh + alpha0.to(z0.dtype) * z0
            else:
                X = z0
                # pair the chain with x0 like every other noise draw does; under
                # the interp seed the pairing is already exact, so it is skipped.
                if self.ot_coupling and self.ril_ot_coupling:
                    X = self._couple_noise(X, x0)
            if prefix_mask is not None:
                X = torch.where(prefix_mask.unsqueeze(-1), x1_oh, X)
            # ril_nocommit_fresh_noise=false: the un-held cells go back to the
            # chain's OWN coupled initial draw every round instead of to an
            # unrelated one. this is the rilE analogue of ril_fresh_noise, and
            # it is the only way the ot pairing applied to z0 survives past
            # round 0 -- otherwise each round hands the un-held cells a draw
            # that is independent of x0 and the pairing is discarded. the
            # coupling is applied here rather than reusing the seed branch's,
            # so it also holds under seed='interp', which never coupled.
            z_keep = None
            if not self.ril_nocommit_fresh_noise:
                z_keep = z0
                if self.ot_coupling and self.ril_ot_coupling:
                    z_keep = self._couple_noise(z_keep, x0)
            for r in range(num_rounds):
                out = self.forward_net(X, zeros,
                                       return_hidden=self.predictor_shared)
                out, hidden = out if self.predictor_shared else (out, None)
                probs = out.softmax(dim=-1)
                if self._content_pad_id is not None:
                    probs = probs.clone()
                    probs[..., self._content_pad_id] = 0.0
                pred_ids = probs.argmax(dim=-1)
                # what decides the held set. 'mu' is phi's sigmoid score, the
                # rule the SAMPLER uses, so train and eval rank alike -- but phi
                # starts untrained, so early rollouts hold an essentially random
                # subset and the chain the map learns from is arbitrary until
                # phi catches up. 'teacher' ranks by p(x0) instead: available
                # and meaningful from step 0, at the cost of a ranking the
                # sampler cannot reproduce (x0 is not there at inference). that
                # is the same trade rilT makes on the committing rollout, where
                # it is the difference between the best arm and a collapse, and
                # phi is fit on these states anyway so it learns to imitate the
                # ranking over training.
                if self.ril_nocommit_hold == 'teacher':
                    conf = self._ril_teacher_conf(probs, x0)
                else:
                    conf = self._refinement_conf(probs, hidden)
                k = self._nocommit_k(r, num_rounds, n_ans)
                held = self._floored_commit(conf, pm, k, arangeL,
                                            self.ril_nocommit_threshold)
                z = (z_keep if z_keep is not None
                     else self.noise_scale * torch.randn(B, L, V, device=dev,
                                                         dtype=self.dtype))
                t = (self.ril_nocommit_t_min
                     + (self.t_max - self.ril_nocommit_t_min)
                     * torch.rand(B, device=dev, dtype=torch.float32))
                tgt_ids = x0 if self.ril_nocommit_target == 'x1' else pred_ids
                X, _, _ = self._nocommit_state(z, held, pred_ids, tgt_ids, t,
                                               x1_oh, prefix_mask)
                if keep_d is not None and chunk not in keep_d:
                    keep = arangeB[:0]          # depth dropped by the cap
                elif pick is None:
                    keep = arangeB
                else:
                    keep = arangeB[pick == chunk]
                if keep.numel() > 0:
                    zs.append(z[keep])
                    helds.append(held[keep])
                    preds.append(pred_ids[keep])
                    tgts.append(tgt_ids[keep])
                    ts.append(t[keep])
                    rows.append(keep)
                chunk += 1
        return (torch.cat(zs, 0), torch.cat(helds, 0), torch.cat(preds, 0),
                torch.cat(tgts, 0), torch.cat(ts, 0), torch.cat(rows, 0))

    def _nocommit_cons(self, pred_X, tgt_X):
        """the base consistency (transport) term on a rilE state. mirrors loss()'s
        branches; the edm learned weighting is deliberately not applied, its w(t)
        being fit on the base loss's t distribution rather than the rollout's."""
        if self.consistency_loss in ('ce', 'ce_adaptive'):
            cons_X = -(tgt_X * pred_X.clamp_min(1e-9).log()).sum(-1)
            if self.consistency_loss == 'ce_adaptive':
                delta_sq = ((pred_X - tgt_X) ** 2).sum(-1)
                cons_X = cons_X * _adaptive_weight(
                    delta_sq, self.transport_adaptive_p, self.adaptive_c)
            return cons_X
        delta_sq = ((pred_X - tgt_X) ** 2).sum(-1)
        if self.consistency_loss == 'adaptive':
            return delta_sq * _adaptive_weight(
                delta_sq, self.transport_adaptive_p, self.adaptive_c)
        return delta_sq

    def _nocommit_state_loss(self, z, held, pred_ids, tgt_ids, t, x0, valid,
                             prompt_len=None):
        """the base losses on one rilE rollout state: transport (jvp
        self-consistency along the interpolant the state actually sits on) +
        anchor (T(state) -> x1) + the detached phi bce. the scored mask is the
        WHOLE answer region, held cells included -- nothing was committed, so
        pulling a held-but-wrong token back to x1 is exactly the self-correction
        signal. returns (transport, anchor, phi_bce)."""
        B, V = x0.shape[0], self.vocab_size
        prefix_mask = self._prefix_mask_from_len(x0, prompt_len)
        x1_oh = F.one_hot(x0, V).float()
        want_phi = self.quality_lambda > 0
        X, X_phi, idot = self._nocommit_state(
            z.float(), held, pred_ids, tgt_ids, t, x1_oh, prefix_mask,
            with_phi=want_phi)
        zeros = torch.zeros(B, device=self.device)

        def _fn(Xs):
            return self.forward_net(Xs, zeros, use_jvp_attn=True).softmax(dim=-1)

        pred_X, jvp_X = torch.func.jvp(_fn, (X,), (idot,))
        tgt_X = (pred_X + jvp_X).detach()
        cons_X = self._nocommit_cons(pred_X, tgt_X)

        # anchor T(state) -> x1. held cells sit at the endpoint, so they take
        # t_max and are always gated in; renoised cells are gated by their own
        # draw, which ril_nocommit_t_min keeps at/above anchor_t_min by default.
        t_row = t.view(-1, 1).expand_as(held)
        t_tok = torch.where(held, torch.full_like(t_row, float(self.t_max)),
                            t_row)
        if self.endpoint_loss in ('ce', 'ce_adaptive'):
            anc_X = F.nll_loss(
                pred_X.clamp_min(1e-9).log().transpose(-1, -2), x0,
                reduction='none')
            if self.endpoint_loss == 'ce_adaptive':
                anc_sq = ((pred_X - x1_oh) ** 2).sum(-1)
                anc_X = anc_X * _adaptive_weight(
                    anc_sq, self.endpoint_adaptive_p, self.adaptive_c)
        else:
            anc_sq = ((pred_X - x1_oh) ** 2).sum(-1)
            anc_X = (anc_sq * _adaptive_weight(
                anc_sq, self.endpoint_adaptive_p, self.adaptive_c)
                if self.endpoint_loss == 'adaptive' else anc_sq)
        anc_X = anc_X * (t_tok >= self.anchor_t_min).float()

        mask = valid.bool()
        if prefix_mask is not None:
            mask = mask & (~prefix_mask)
        maskf = mask.float()
        denom = maskf.sum().clamp(min=1)
        transport = (cons_X * maskf).sum() / denom
        anchor = (anc_X * maskf).sum() / denom

        # detached phi bce, scored on the inference-visible state (the un-held
        # cells carry no x1 there, so the labels neither leak nor saturate).
        phi_bce = pred_X.new_zeros(())
        if want_phi:
            with torch.no_grad():
                p_out = self.forward_net(
                    X_phi, zeros, return_hidden=self.predictor_shared)
                p_out, p_hidden = (p_out if self.predictor_shared
                                   else (p_out, None))
                probs = p_out.softmax(dim=-1)
                if self._content_pad_id is not None:
                    probs = probs.clone()
                    probs[..., self._content_pad_id] = 0.0
                if self.ril_nocommit_quality_label == 'agree':
                    label = probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
                else:
                    label = (probs.argmax(dim=-1) == x0).float()
            inp = p_hidden.detach() if self.predictor_shared else probs
            logit = self.predictor(inp).squeeze(-1).float()
            pos_weight = None
            if self.quality_reweight:
                n_pos = ((label >= 0.5) & mask).sum().clamp(min=1)
                n_neg = ((label < 0.5) & mask).sum().clamp(min=1)
                pos_weight = n_neg.float() / n_pos.float()
            b = F.binary_cross_entropy_with_logits(
                logit, label.float(), pos_weight=pos_weight, reduction='none')
            phi_bce = (b * maskf).sum() / denom
        return transport, anchor, phi_bce

    def _ril_nocommit_loss(self, x0, valid, prompt_len=None):
        """rilE arm: supervise the map to reconstruct x1 from its own
        non-committed partial states, at every hold depth n=1..R. phi is fit on
        the same states, so it learns the ordering that decides what gets held.
        returns (transport, anchor, phi_bce)."""
        if prompt_len is None and self.ril_nocommit_prefix_frac is not None:
            # rollout-only random prefix split: pin a clean prefix of up to
            # prefix_frac*L so an unconditional state is tied to x0 the way a
            # conditional dataset's question is. the base loss never sees it.
            hi = max(1, int(self.ril_nocommit_prefix_frac * self.num_tokens))
            prompt_len = torch.randint(0, hi + 1, (x0.shape[0],),
                                       device=x0.device)
        z, held, pred_ids, tgt_ids, t, rows = self._nocommit_rollout_set(
            x0, prompt_len, self.ril_nocommit_rounds, self.ril_nocommit_samples)
        pl = None if prompt_len is None else prompt_len[rows]
        return self._nocommit_state_loss(z, held, pred_ids, tgt_ids, t,
                                         x0[rows], valid[rows], pl)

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
            self.predictor_ema.load_state_dict(self._pending_predictor_ema_state)
            self.predictor_ema.move_shadow_params_to_device(self.device)
            self._pending_predictor_ema_state = None
        super()._eval_mode()
        if self.predictor is not None:
            if (self.predictor_ema is not None
                    and not getattr(self.config.eval, 'disable_ema', False)):
                self.predictor_ema.store(self._predictor_parameters())
                self.predictor_ema.copy_to(self._predictor_parameters())
            self.predictor.eval()

    def _train_mode(self):
        super()._train_mode()
        if self.predictor is not None:
            if (self.predictor_ema is not None
                    and not getattr(self.config.eval, 'disable_ema', False)):
                self.predictor_ema.restore(self._predictor_parameters())
            self.predictor.train()

    def _refinement_conf(self, probs, hidden=None):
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
