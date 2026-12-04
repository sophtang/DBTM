import hydra
import lightning as L
import numpy as np
import ot
import torch
import torch.nn.functional as F
import torchmetrics

from dbtm.backbone import BTMDIT
from dbtm.ema import ExponentialMovingAverage
from dbtm.metrics import GenPPL, Perplexity, sample_entropy
from dbtm.predictor import QualityHead
from dbtm.spline import TorchCubicSpline, build_argmax_schedule
from dbtm.weight import LossWeightingNetwork


class DBTM(L.LightningModule):
    def __init__(self, config, tokenizer):
        super().__init__()
        self.save_hyperparameters(ignore=['tokenizer'])
        self.config = config
        self.tokenizer = tokenizer
        self.vocab_size = len(tokenizer)
        self.num_tokens = config.model.length
        ac = config.algo
        self.backbone = BTMDIT(config, self.vocab_size)

        self.noise_scale = float(ac.noise_scale)
        self.t_min, self.t_max = float(ac.t_min), float(ac.t_max)
        self.antithetic_sampling = bool(config.training.antithetic_sampling)
        self.clean_context_zero_p = float(ac.clean_context_zero_p)
        self.boundary_lambda = float(ac.boundary_lambda)
        self.anchor_lambda = float(ac.anchor_lambda)
        self.anchor_t_min = float(ac.anchor_t_min)
        self.anchor_t_min_ctx = (None if ac.anchor_t_min_ctx is None
                                 else float(ac.anchor_t_min_ctx))
        self.anchor_ctx_min_frac = float(ac.anchor_ctx_min_frac)
        self.ot_coupling = bool(ac.ot_coupling)
        self.consistency_dt = float(ac.consistency_dt)
        self.transport_adaptive_p = float(ac.transport_adaptive_p)
        self.adaptive_c = float(ac.adaptive_c)
        self.consistency_loss = str(ac.consistency_loss)
        self.consistency_weight_net = (
            LossWeightingNetwork()
            if ac.learned_weighting and self.consistency_loss != 'ce' else None)
        self._reparam_spline = (
            TorchCubicSpline(build_argmax_schedule(self.vocab_size))
            if ac.time_reparam else None)
        self._last_clean_frac = None

        pad_id = tokenizer.pad_token_id
        self._pad_id = (int(pad_id) if ac.suppress_pad_logit
                        and pad_id is not None and pad_id < self.vocab_size
                        else None)

        self.self_distill = bool(ac.self_distill)
        self.distill_lambda = float(ac.distill_lambda)
        self.distill_teacher_rounds = int(ac.distill_teacher_rounds)
        self.distill_threshold = (None if ac.distill_threshold is None
                                  else float(ac.distill_threshold))
        self.distill_max_rows = int(ac.distill_max_rows)
        self.distill_teacher_ema = bool(ac.distill_teacher_ema)
        self.distill_teacher_refresh = int(ac.distill_teacher_refresh)
        self.distill_refresh_ema = bool(ac.distill_refresh_ema)
        self.distill_teacher_twin = bool(ac.distill_teacher_twin)
        self.distill_start_step = int(ac.distill_start_step)
        self.distill_warmup_steps = int(ac.distill_warmup_steps)
        self.distill_teacher_reppen = float(ac.distill_teacher_reppen)
        self.distill_teacher_target_reppen = bool(
            ac.distill_teacher_target_reppen)
        self.distill_soft = bool(ac.distill_soft)
        self.distill_temp = float(ac.distill_temp)
        self.distill_depths = ([0] if ac.distill_depths is None
                               else sorted({int(d) for d in ac.distill_depths}))
        self.distill_depth_mode = str(ac.distill_depth_mode)
        self._teacher = []

        self.quality_lambda = float(ac.quality_lambda)
        self.quality_reweight = bool(ac.quality_reweight)
        self.quality_start_step = int(ac.quality_start_step)
        self.quality_warmup_steps = int(ac.quality_warmup_steps)
        self.predictor = None
        self.predictor_ema = None
        if self.quality_lambda > 0:
            self.predictor = QualityHead(config, config.model.hidden_size)

        self.ril_oracle = bool(ac.ril_oracle)
        self.ril_lambda = float(ac.ril_lambda)
        self.ril_rounds = int(ac.ril_rounds)
        self.ril_threshold = float(ac.ril_threshold)

        self.ema = None
        if config.training.ema > 0:
            self.ema = ExponentialMovingAverage(
                self.backbone.parameters(), decay=config.training.ema)
            if self.predictor is not None:
                self.predictor_ema = ExponentialMovingAverage(
                    self.predictor.parameters(), decay=config.training.ema)
        self._pending_ema = None
        self._pending_predictor_ema = None

        self.eval_rounds = sorted({int(r) for r in config.sampling.eval_rounds})
        sel = config.eval.select_rounds
        self.select_rounds = self.eval_rounds[0] if sel is None else int(sel)
        self.val_ppl = torch.nn.ModuleDict(
            {str(k): Perplexity() for k in self.eval_rounds})
        self.val_ent = torch.nn.ModuleDict(
            {str(k): torchmetrics.MeanMetric() for k in self.eval_rounds})
        self._scorer = None
        self.sudoku = config.data.train == 'sudoku'
        self.val_acc = torch.nn.ModuleDict(
            {str(k): torchmetrics.MeanMetric() for k in self.eval_rounds})
        self.quality_auc = (torchmetrics.classification.BinaryAUROC()
                            if self.sudoku and self.predictor is not None
                            else None)

    def _extra_parameters(self):
        params = []
        if self.consistency_weight_net is not None:
            params += list(self.consistency_weight_net.parameters())
        if self.predictor is not None:
            params += list(self.predictor.parameters())
        return params

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            list(self.backbone.parameters()) + self._extra_parameters(),
            lr=self.config.optim.lr, betas=(0.9, 0.999), eps=1e-8,
            weight_decay=self.config.optim.weight_decay)
        sched = hydra.utils.instantiate(self.config.lr_scheduler, optimizer=opt)
        return {'optimizer': opt,
                'lr_scheduler': {'scheduler': sched, 'interval': 'step'}}

    def _sample_t(self, n):
        eps = torch.rand(n, device=self.device)
        if self.antithetic_sampling:
            offset = torch.arange(n, device=self.device) / n
            eps = (eps / n + offset) % 1
            eps = eps[torch.randperm(n, device=self.device)]
        t = (self.t_max - self.t_min) * eps + self.t_min
        if self._reparam_spline is not None:
            t = self._reparam_spline(t).clamp(0.0, 1.0)
        return t

    @staticmethod
    def _prefix(x0, prompt_len):
        pos = torch.arange(x0.shape[1], device=x0.device).view(1, -1)
        return pos < prompt_len.view(-1, 1)

    def _sample_t_clean_context(self, B, L, prompt_len=None):
        f = torch.rand(B, 1, device=self.device)
        if self.clean_context_zero_p > 0:
            zero = torch.rand(B, 1, device=self.device) < self.clean_context_zero_p
            f = torch.where(zero, torch.zeros_like(f), f)
        is_context = torch.rand(B, L, device=self.device) < f
        t_noisy = self._sample_t(B).view(B, 1).expand(B, L)
        t = torch.where(is_context, torch.full_like(t_noisy, self.t_max), t_noisy)
        if prompt_len is not None:
            pos = torch.arange(L, device=self.device).view(1, L)
            t = torch.where(pos < prompt_len.view(B, 1),
                            torch.full_like(t, self.t_max), t)
        self._last_clean_frac = is_context.float().mean(dim=1, keepdim=True)
        return t

    def _couple_noise(self, z, x0):
        B, L, _ = z.shape
        zsq = (z ** 2).sum(dim=(1, 2), dtype=torch.float32)
        idx = x0.t().unsqueeze(0).expand(B, L, B)
        cross = torch.gather(z, 2, idx).sum(dim=1)
        M = zsq[:, None] + float(L) - 2.0 * cross
        a = np.full(B, 1.0 / B)
        G = ot.emd(a, a, M.float().cpu().numpy())
        return z[torch.as_tensor(G.argmax(axis=0), device=z.device)]

    def _interpolant(self, x0, prompt_len=None):
        B, L = x0.shape
        X1 = F.one_hot(x0, self.vocab_size).float()
        z = self.noise_scale * torch.randn_like(X1)
        if self.ot_coupling:
            z = self._couple_noise(z, x0)
        t = self._sample_t_clean_context(B, L, prompt_len)
        alpha = (1.0 - t.view(B, L, 1)) ** 1.0
        return X1, z, t, (1.0 - alpha) * X1 + alpha * z

    def _edm_weighted(self, base, t):
        t_flat = t.reshape(-1)
        w = self.consistency_weight_net(
            t_flat, torch.ones_like(t_flat)).reshape(t.shape).to(base.dtype)
        return base / w.exp() + w

    def _anchor_gate(self, t):
        frac, self._last_clean_frac = self._last_clean_frac, None
        if self.anchor_t_min_ctx is None or frac is None:
            return (t >= self.anchor_t_min).float()
        t_min = torch.where(frac >= self.anchor_ctx_min_frac,
                            torch.full_like(frac, self.anchor_t_min_ctx),
                            torch.full_like(frac, self.anchor_t_min))
        return (t >= t_min).float()

    def _transport_loss(self, x0, weighted=True, prompt_len=None):
        X1, z, t, I_X = self._interpolant(x0, prompt_len)
        idot_X = X1 - z
        if prompt_len is not None:
            # the prompt is pinned clean, so it carries no tangent
            idot_X = idot_X.masked_fill(
                self._prefix(x0, prompt_len).unsqueeze(-1), 0.0)

        def fn(X):
            return self.backbone(X, use_jvp_attn=True).softmax(dim=-1)

        pred_X, jvp_X = torch.func.jvp(fn, (I_X,), (idot_X,))
        tgt_X = (pred_X + self.consistency_dt * jvp_X).detach()
        if self.consistency_loss == 'ce':
            cons = -(tgt_X * pred_X.clamp_min(1e-9).log()).sum(-1)
        else:
            delta_sq = ((pred_X - tgt_X) ** 2).sum(-1)
            cons = delta_sq * (1.0 / (delta_sq + self.adaptive_c)
                               ** self.transport_adaptive_p).detach()
        if self.consistency_weight_net is not None and weighted:
            cons = self._edm_weighted(cons, t)
        bnd = F.cross_entropy(self.backbone(X1).transpose(-1, -2), x0,
                              reduction='none')
        anc = F.nll_loss(pred_X.clamp_min(1e-9).log().transpose(-1, -2), x0,
                         reduction='none') * self._anchor_gate(t)
        if self.training:
            for name, term in (('transport', cons), ('endpoint', bnd),
                               ('anchor', anc)):
                self.log(f'train/term_{name}', term.mean().detach(),
                         sync_dist=True)
        return cons + self.boundary_lambda * bnd + self.anchor_lambda * anc

    def _quality_preds(self, x0, valid, prompt_len=None):
        X1, z, t, I_X = self._interpolant(x0, prompt_len)
        with torch.no_grad():
            out, hidden = self.backbone(I_X, return_hidden=True)
            Y = out.softmax(dim=-1)
            if self._pad_id is not None:
                Y = Y.clone()
                Y[..., self._pad_id] = 0.0
        label = (Y.argmax(dim=-1) == x0).float()
        logit = self.predictor(hidden).squeeze(-1).float()
        return logit, label, valid.bool() & (t < self.t_max)

    def _quality_loss(self, x0, valid, prompt_len=None):
        return self._bce(*self._quality_preds(x0, valid, prompt_len))

    def _bce(self, logit, label, mask):
        pos_weight = None
        if self.quality_reweight:
            n_pos = (label.bool() & mask).sum().clamp(min=1)
            n_neg = ((~label.bool()) & mask).sum().clamp(min=1)
            pos_weight = n_neg.float() / n_pos.float()
        bce = F.binary_cross_entropy_with_logits(
            logit, label, pos_weight=pos_weight, reduction='none')
        maskf = mask.float()
        return (bce * maskf).sum() / maskf.sum().clamp(min=1)

    def _ramp(self, start, warmup):
        step = int(self.global_step)
        if step < start:
            return 0.0
        if warmup <= 0:
            return 1.0
        return min(1.0, (step - start) / warmup)

    def _loss(self, x0, valid, weighted=True, prompt_len=None):
        active = valid.float()
        loss_pos = self._transport_loss(x0, weighted, prompt_len)
        loss = (loss_pos * active).sum() / active.sum().clamp(min=1)
        if weighted and self.self_distill and self.training:
            w = self.distill_lambda * self._ramp(self.distill_start_step,
                                                 self.distill_warmup_steps)
            if w > 0:
                distill = self._self_distill_loss(x0, valid)
                self.log('train/distill_ce', distill.detach(), sync_dist=True)
                loss = loss + w * distill
            self.log('train/distill_weight', w, sync_dist=True)
        if weighted and self.predictor is not None:
            q = self._quality_loss(x0, valid, prompt_len)
            factor = self._ramp(self.quality_start_step,
                                self.quality_warmup_steps)
            self.log('train/quality_loss', q.detach(), sync_dist=True)
            loss = loss + factor * self.quality_lambda * q
        if weighted and self.ril_oracle:
            map_ce, phi_bce = self._ril_oracle_loss(x0, valid, prompt_len)
            factor = self._ramp(self.quality_start_step,
                                self.quality_warmup_steps)
            self.log('train/ril_map_ce', map_ce.detach(), sync_dist=True)
            self.log('train/ril_phi_bce', phi_bce.detach(), sync_dist=True)
            loss = loss + factor * self.ril_lambda * (
                map_ce + self.quality_lambda * phi_bce)
        return loss

    @torch.no_grad()
    def _ril_rollout(self, x0, prompt_len):
        # one on-policy refinement chain. after each round but the last, the
        # cells that agree most with the data are committed with their true
        # tokens and the rest renoised; those states are what the map learns to
        # complete
        B, L, V = x0.shape[0], self.num_tokens, self.vocab_size
        R = self.ril_rounds
        arangeL = torch.arange(L, device=self.device).view(1, L).expand(B, L)
        x0_oh = F.one_hot(x0, V).to(self.dtype)
        X = self.noise_scale * torch.randn(B, L, V, device=self.device,
                                           dtype=self.dtype)
        if self.ot_coupling:
            X = self._couple_noise(X, x0)
        frozen = torch.zeros(B, L, dtype=torch.bool, device=self.device)
        if prompt_len is not None:
            frozen = self._prefix(x0, prompt_len)
            X = torch.where(frozen.unsqueeze(-1), x0_oh, X)
        states, masks = [], []
        for r in range(R - 1):
            out, hidden = self.backbone(X, return_hidden=True)
            probs = self._probs(out)
            kmin = self._kmin(frozen, r, R)
            agree = probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
            sel = self._floored_commit(agree, frozen, kmin, arangeL, None)
            fb = frozen | sel
            Xb = torch.where(sel.unsqueeze(-1), x0_oh, X)
            states.append(torch.where(fb.unsqueeze(-1), Xb,
                                      self.noise_scale * torch.randn_like(Xb)))
            masks.append(fb)
            if r == R - 2:
                break
            commit = self._floored_commit(self._conf(probs, hidden), frozen,
                                          kmin, arangeL, self.ril_threshold)
            X = torch.where(commit.unsqueeze(-1),
                            F.one_hot(probs.argmax(dim=-1), V).to(self.dtype), X)
            frozen = frozen | commit
            X = torch.where(frozen.unsqueeze(-1), X,
                            self.noise_scale * torch.randn_like(X))
        return torch.cat(states), torch.cat(masks)

    def _ril_oracle_loss(self, x0, valid, prompt_len=None):
        X, frozen = self._ril_rollout(x0, prompt_len)
        k = X.shape[0] // x0.shape[0]
        x0, valid = x0.repeat(k, 1), valid.repeat(k, 1)
        out, hidden = self.backbone(X, return_hidden=True)
        mask = valid.bool() & (~frozen)
        maskf = mask.float()
        ce = F.cross_entropy(out.transpose(-1, -2), x0, reduction='none')
        map_ce = (ce * maskf).sum() / maskf.sum().clamp(min=1)
        if self.predictor is None:
            return map_ce, map_ce.new_zeros(())
        with torch.no_grad():
            label = (self._probs(out).argmax(dim=-1) == x0).float()
        logit = self.predictor(hidden.detach()).squeeze(-1).float()
        return map_ce, self._bce(logit, label, mask)

    def training_step(self, batch, batch_idx):
        x0 = batch['input_ids']
        loss = self._loss(x0, batch.get('attention_mask', torch.ones_like(x0)),
                          prompt_len=batch.get('prompt_len'))
        self.log('train/loss', loss, prog_bar=True, sync_dist=True)
        return loss

    def _conf(self, probs, hidden):
        if (self.predictor is None
                or not self.config.sampling.quality_refinement):
            return probs.max(dim=-1).values
        return self.predictor(hidden).squeeze(-1).sigmoid()

    def _probs(self, out):
        probs = out.softmax(dim=-1)
        if self._pad_id is not None:
            probs = probs.clone()
            probs[..., self._pad_id] = 0.0
        return probs

    @staticmethod
    def _penalize(probs, ids, frozen, rep_pen):
        B, _, V = probs.shape
        cnt = torch.zeros(B, V, device=probs.device, dtype=probs.dtype)
        cnt.scatter_add_(1, ids, frozen.to(probs.dtype))
        probs = probs / (1.0 + cnt).unsqueeze(1).pow(rep_pen)
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    @staticmethod
    def _floored_commit(score, frozen, kmin, arangeL, threshold):
        score = score.masked_fill(frozen, -1.0)
        order = score.argsort(dim=1, descending=True)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, arangeL)
        force = rank < kmin.unsqueeze(1)
        if threshold is not None:
            force = force | (score >= threshold)
        return force & (~frozen)

    @staticmethod
    def _kmin(frozen, r, num_rounds):
        unfrozen = (~frozen).sum(dim=1)
        if r == num_rounds - 1:
            return unfrozen
        left = num_rounds - r
        return torch.div(unfrozen + left - 1, left, rounding_mode='floor')

    @torch.no_grad()
    def generate(self, num_samples, num_rounds, prefix=None):
        sc = self.config.sampling
        p = float(sc.refinement_threshold)
        temp = float(sc.temperature)
        rep_pen = float(sc.repetition_penalty)
        B, L, V = num_samples, self.num_tokens, self.vocab_size
        dev = self.device
        X = self.noise_scale * torch.randn(B, L, V, device=dev, dtype=self.dtype)
        frozen = torch.zeros(B, L, dtype=torch.bool, device=dev)
        ids = torch.zeros(B, L, dtype=torch.long, device=dev)
        arangeL = torch.arange(L, device=dev).view(1, L).expand(B, L)
        if prefix is not None:
            P = prefix.shape[1]
            frozen[:, :P] = True
            ids[:, :P] = prefix
            X[:, :P] = F.one_hot(prefix, V).to(self.dtype)
        pred = ids
        for r in range(num_rounds):
            out, hidden = self.backbone(X, return_hidden=True)
            probs = self._probs(out)
            if rep_pen > 0:
                probs = self._penalize(probs, ids, frozen, rep_pen)
            if temp > 0:
                tp = probs.pow(1.0 / temp)
                tp = tp / tp.sum(dim=-1, keepdim=True)
                pred = torch.multinomial(tp.view(-1, V), 1).view(B, L)
            else:
                pred = probs.argmax(dim=-1)
            conf = self._conf(probs, hidden).masked_fill(frozen, -1.0)
            commit = self._floored_commit(
                conf, frozen, self._kmin(frozen, r, num_rounds), arangeL, p)
            ids = torch.where(commit, pred, ids)
            X = torch.where(commit.unsqueeze(-1),
                            F.one_hot(pred, V).to(self.dtype), X)
            frozen = frozen | commit
            if bool(frozen.all()):
                break
            if sc.refinement_fresh_noise:
                znew = self.noise_scale * torch.randn(
                    B, L, V, device=dev, dtype=self.dtype)
                X = torch.where(frozen.unsqueeze(-1), X, znew)
        return torch.where(frozen, ids, pred)

    @staticmethod
    def _twin_veto(commit, pred, conf, frozen, ids):
        B = pred.shape[0]
        dev = pred.device
        neg_i = torch.full((B, 1), -1, device=dev, dtype=ids.dtype)
        neg_c = torch.full((B, 1), -1.0, device=dev, dtype=conf.dtype)
        neg_b = torch.zeros(B, 1, dtype=torch.bool, device=dev)
        eff = torch.where(frozen, ids,
                          torch.where(commit, pred, torch.full_like(ids, -1)))
        left = torch.cat([neg_i, eff[:, :-1]], 1)
        right = torch.cat([eff[:, 1:], neg_i], 1)
        lconf = torch.cat([neg_c, conf[:, :-1]], 1)
        rconf = torch.cat([conf[:, 1:], neg_c], 1)
        lfroz = torch.cat([neg_b, frozen[:, :-1]], 1)
        rfroz = torch.cat([frozen[:, 1:], neg_b], 1)
        return ((commit & (left == pred) & (lfroz | (lconf >= conf)))
                | (commit & (right == pred) & (rfroz | (rconf > conf))))

    def _twin_commit(self, commit, pred, conf, frozen, ids, probs, kmin,
                     arangeL, last_round):
        veto = self._twin_veto(commit, pred, conf, frozen, ids)
        if last_round:
            return commit, torch.where(veto, probs.topk(2, dim=-1).indices[..., 1],
                                       pred)
        commit = commit & (~veto)
        neg_i = torch.full((pred.shape[0], 1), -1, device=pred.device,
                           dtype=ids.dtype)
        for _ in range(2):
            deficit = (kmin - commit.sum(dim=1)).clamp(min=0)
            if int(deficit.max()) == 0:
                break
            eff = torch.where(frozen, ids,
                              torch.where(commit, pred, torch.full_like(ids, -1)))
            left = torch.cat([neg_i, eff[:, :-1]], 1)
            right = torch.cat([eff[:, 1:], neg_i], 1)
            free = (~frozen) & (~commit) & (left != pred) & (right != pred)
            order = conf.masked_fill(~free, -1.0).argsort(dim=1, descending=True)
            rank = torch.empty_like(order)
            rank.scatter_(1, order, arangeL)
            add = free & (rank < deficit.unsqueeze(1))
            if not bool(add.any()):
                break
            commit = commit | add
            commit = commit & (~self._twin_veto(commit, pred, conf, frozen, ids))
        return commit, pred

    @torch.no_grad()
    def _refine_from(self, net, X, frozen, num_rounds, start_round, r_stop,
                     last_logits):
        B, L, V = X.shape
        arangeL = torch.arange(L, device=X.device).view(1, L).expand(B, L)
        rep_pen = self.distill_teacher_reppen
        pred = torch.zeros(B, L, dtype=torch.long, device=X.device)
        for step in range(r_stop):
            r = start_round + step
            out, hidden = net(X, return_hidden=True)
            probs = self._probs(out)
            if rep_pen > 0:
                probs = self._penalize(probs, X.argmax(dim=-1), frozen, rep_pen)
            pred = probs.argmax(dim=-1)
            conf = self._conf(probs, hidden)
            kmin = self._kmin(frozen, r, num_rounds)
            commit = self._floored_commit(conf, frozen, kmin, arangeL,
                                          self.distill_threshold)
            if self.distill_teacher_twin:
                commit, pred = self._twin_commit(
                    commit, pred, conf, frozen, X.argmax(dim=-1), probs, kmin,
                    arangeL, r == num_rounds - 1)
            if last_logits is not None:
                if self.distill_teacher_target_reppen:
                    last_logits.copy_(probs.clamp_min_(1e-12).log_())
                else:
                    last_logits.copy_(out)
            X = torch.where(commit.unsqueeze(-1),
                            F.one_hot(pred, V).to(self.dtype), X)
            frozen = frozen | commit
        return X, frozen, torch.where(frozen, X.argmax(dim=-1), pred)

    @torch.no_grad()
    def _teacher_chain(self, X, frozen):
        net, R = self._teacher[0], self.distill_teacher_rounds
        buf = torch.zeros_like(X) if self.distill_soft else None
        snaps, prev = {}, 0
        for d in self.distill_depths:
            if d > prev:
                X, frozen, _ = self._refine_from(net, X, frozen, R, prev,
                                                 d - prev, buf)
                prev = d
            snaps[d] = (X.clone(), frozen.clone())
        _, t_frozen, y = self._refine_from(net, X, frozen, R, prev, R - prev,
                                           buf)
        return snaps, t_frozen, y, buf

    def _soft_ce(self, student_logits, teacher_logits):
        tau = self.distill_temp
        t = teacher_logits.float() / tau
        if self._pad_id is not None:
            t[..., self._pad_id] = -1000000.0
        logp = (student_logits.float() / tau).log_softmax(dim=-1)
        return -(t.softmax(dim=-1) * logp).sum(dim=-1) * (tau ** 2)

    def _self_distill_loss(self, x0, valid):
        if 0 < self.distill_max_rows < x0.shape[0]:
            x0, valid = x0[:self.distill_max_rows], valid[:self.distill_max_rows]
        B, L, V = x0.shape[0], self.num_tokens, self.vocab_size
        dev = self.device
        X = self.noise_scale * torch.randn(B, L, V, device=dev, dtype=self.dtype)
        frozen = torch.zeros(B, L, dtype=torch.bool, device=dev)
        snaps, t_frozen, y, t_last = self._teacher_chain(X, frozen)
        ds = sorted(snaps)
        ar = torch.arange(B, device=dev)
        if len(ds) == 1:
            X_sel, f_sel = snaps[ds[0]]
            rows = ar
        elif self.distill_depth_mode == 'all':
            X_sel = torch.cat([snaps[d][0] for d in ds], 0)
            f_sel = torch.cat([snaps[d][1] for d in ds], 0)
            rows = ar.repeat(len(ds))
        else:
            pick = torch.randint(0, len(ds), (B,), device=dev)
            X_sel = torch.stack([snaps[d][0] for d in ds], 0)[pick, ar]
            f_sel = torch.stack([snaps[d][1] for d in ds], 0)[pick, ar]
            rows = ar
        out = self.backbone(X_sel)
        maskf = (valid[rows].bool() & t_frozen[rows] & (~f_sel)).float()
        if self.distill_soft:
            ce = self._soft_ce(out, t_last[rows])
        else:
            ce = F.cross_entropy(out.transpose(-1, -2), y[rows],
                                 reduction='none')
        return (ce * maskf).sum() / maskf.sum().clamp(min=1)

    def on_train_start(self):
        if self.ema is not None:
            if self._pending_ema is not None:
                self.ema.load_state_dict(self._pending_ema)
                self._pending_ema = None
            self.ema.move_shadow_params_to_device(self.device)
        if self.predictor_ema is not None:
            if self._pending_predictor_ema is not None:
                self.predictor_ema.load_state_dict(self._pending_predictor_ema)
                self._pending_predictor_ema = None
            self.predictor_ema.move_shadow_params_to_device(self.device)
        if self.self_distill and not self._teacher:
            teacher = BTMDIT(self.config, self.vocab_size)
            teacher.load_state_dict(self.backbone.state_dict())
            if self.distill_teacher_ema and self.ema is not None:
                self.ema.copy_to(teacher.parameters())
            teacher = teacher.to(self.device).eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            self._teacher.append(teacher)

    @torch.no_grad()
    def on_train_batch_end(self, *args, **kwargs):
        if (not self._teacher or self.distill_teacher_refresh <= 0
                or int(self.global_step) % self.distill_teacher_refresh != 0):
            return
        teacher = self._teacher[0]
        if self.distill_refresh_ema and self.ema is not None:
            for s, p in zip(self.ema.shadow_params, teacher.parameters()):
                p.data.copy_(s.data)
        else:
            teacher.load_state_dict(self.backbone.state_dict())

    def on_before_optimizer_step(self, optimizer):
        if self.ema is not None:
            self.ema.update(self.backbone.parameters())
        if self.predictor_ema is not None:
            self.predictor_ema.update(self.predictor.parameters())

    def on_save_checkpoint(self, checkpoint):
        if self.ema is not None:
            checkpoint['ema'] = self.ema.state_dict()
        if self.predictor_ema is not None:
            checkpoint['predictor_ema'] = self.predictor_ema.state_dict()

    def on_load_checkpoint(self, checkpoint):
        self._pending_ema = checkpoint.get('ema')
        self._pending_predictor_ema = checkpoint.get('predictor_ema')

    def load_ema(self):
        for ema, key in ((self.ema, '_pending_ema'),
                         (self.predictor_ema, '_pending_predictor_ema')):
            if ema is not None and getattr(self, key) is not None:
                ema.load_state_dict(getattr(self, key))
                setattr(self, key, None)
            if ema is not None:
                ema.move_shadow_params_to_device(self.device)

    def _swap(self, module, ema):
        if ema is not None and not self.config.eval.disable_ema:
            ema.store(module.parameters())
            ema.copy_to(module.parameters())
        module.eval()

    def _unswap(self, module, ema):
        if ema is not None and not self.config.eval.disable_ema:
            ema.restore(module.parameters())
        module.train()

    def eval_mode(self):
        self._swap(self.backbone, self.ema)
        if self.predictor is not None:
            self._swap(self.predictor, self.predictor_ema)

    def train_mode(self):
        self._unswap(self.backbone, self.ema)
        if self.predictor is not None:
            self._unswap(self.predictor, self.predictor_ema)

    def validation_step(self, batch, batch_idx):
        if self.sudoku:
            devices = [self.device.index] if self.device.type == 'cuda' else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(1234 + batch_idx + 100003 * self.global_rank)
                return self._sudoku_validation_step(batch, batch_idx)
        x0 = batch['input_ids']
        valid = batch.get('attention_mask', torch.ones_like(x0))
        self.log('val/loss', self._loss(x0, valid), sync_dist=True)
        self.log('val/loss_eval', self._loss(x0, valid, weighted=False),
                 sync_dist=True)
        if (self.global_step > 0
                and batch_idx < int(self.config.eval.gen_ppl_val_batches)):
            self._record_samples()

    def _sudoku_validation_step(self, batch, batch_idx):
        x0, valid = batch['input_ids'], batch['attention_mask']
        pl = batch['prompt_len']
        self.log('val/loss', self._loss(x0, valid, prompt_len=pl),
                 sync_dist=True)
        self.log('val/loss_eval',
                 self._loss(x0, valid, weighted=False, prompt_len=pl),
                 sync_dist=True)
        if (self.global_step > 0
                and batch_idx < int(self.config.eval.solve_acc_val_batches)):
            P = int(pl.max())
            self.eval_mode()
            try:
                for k in self.eval_rounds:
                    gen = self.generate(x0.shape[0], k, prefix=x0[:, :P])
                    self.val_acc[str(k)].update(
                        (gen[:, P:] == x0[:, P:]).all(dim=1).float())
            finally:
                self.train_mode()
        if self.quality_auc is not None:
            with torch.no_grad():
                logit, label, mask = self._quality_preds(x0, valid, pl)
            self.quality_auc.update(logit[mask].sigmoid(), label[mask].long())

    @torch.no_grad()
    def _record_samples(self):
        if self._scorer is None:
            self._scorer = GenPPL(self.config.eval.val_gen_ppl_model,
                                  self.config.eval.perplexity_batch_size)
        n = int(self.config.eval.gen_ppl_batch_size)
        self.eval_mode()
        try:
            for k in self.eval_rounds:
                samples = self.generate(n, k)
                for e in sample_entropy(samples):
                    self.val_ent[str(k)].update(e)
                self._scorer.update(self.val_ppl[str(k)],
                                    self.tokenizer.batch_decode(samples),
                                    self.num_tokens, self.device)
        finally:
            self.train_mode()

    def on_validation_epoch_start(self):
        for m in (list(self.val_ppl.values()) + list(self.val_ent.values())
                  + list(self.val_acc.values())):
            m.reset()
        if self.quality_auc is not None:
            self.quality_auc.reset()

    def on_validation_epoch_end(self):
        if self.global_step == 0:
            return
        if self.sudoku:
            for k in self.eval_rounds:
                acc = self.val_acc[str(k)].compute()
                self.log(f'val/solve_acc_steps_{k}', acc)
                if k == self.select_rounds:
                    self.log('val/solve_acc', acc, prog_bar=True)
            if self.quality_auc is not None:
                self.log('val/quality_auc', self.quality_auc.compute())
            return
        for k in self.eval_rounds:
            ppl = self.val_ppl[str(k)].compute()
            ent = self.val_ent[str(k)].compute()
            self.log(f'val/gen_ppl_steps_{k}', ppl)
            self.log(f'val/sample_entropy_steps_{k}', ent)
            if k == self.select_rounds:
                self.log('val/gen_ppl', ppl, prog_bar=True)
                self.log('val/sample_entropy', ent)
                ok = float(ent) >= float(self.config.eval.entropy_gate_threshold)
                self.log('val/gen_ppl_gated', ppl if ok else ppl.new_tensor(1e9))
