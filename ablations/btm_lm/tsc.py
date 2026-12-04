"""§6 temporal state consistency, ported TIME-INDEPENDENTLY.

LIVES IN btm_lm BECAUSE BOTH TRACKS USE IT. this file was btm_emb/tsc.py while
the emb track was its only caller; the vocab track (btm_lm.algo_wselfdistill,
which is where every deltaflow arm actually runs) now uses it too, and the
codebase's direction of sharing is btm_emb -> btm_lm, never the reverse
(btm_emb/backbone.py imports _JVPBlock from btm_lm.backbone; gdn.py is in
btm_lm and serves both).

the paper aligns hidden states at two points on one shared-noise trajectory,
t and t+ = (1+t)/2, with the cleaner branch a stop-grad target. the network
reads t as a control token; btm's map cannot (ATM pins autonomous=True,
algo.py:1375-1376).

the resolution is a distinction worth stating plainly: **the LOSS may read t
freely -- only forward_net may not.** autonomy constrains the network's inputs,
not the training objective. so the pair is built here, in loss(), from the
existing interpolant, and BOTH branches run the ordinary constant-time forward.
nothing about §6 actually required the network to see t.

what §6 needs, and how each piece is obtained without t reaching the net:
  a pair on one trajectory   -> same x1, same z, two alphas
  one strictly cleaner       -> asserted on ALPHA, not on t (see below)
  a stop-grad target         -> torch.no_grad on the cleaner branch

CONVENTION TRAP (§6.2). the paper's t=1 is clean and btm's alpha_t=(1-t)^a also
makes t=1 clean, so t+=(1+t)/2 is cleaner in both -- BUT emb_atm_lm runs
time_schedule=logit_normal and the vocab track can run interp_schedule=argmax
with a spline, where alpha is not (1-t)^a. so "cleaner" is derived from alpha
directly and checked, never assumed from t. getting this backwards makes the
target strictly NOISIER and TSC actively harmful, while the loss still falls.
"""

import torch


class TSCMixin:
    """adds the §6 auxiliary loss. inert unless algo.tsc_lambda > 0."""

    def _tsc_init(self, ac):
        # peak weight. §6's schedule is omega(p) = 0.025*(1 + cos(...)), i.e.
        # 0.05 at p <= 0.5 decaying to 0 by p = 0.9. tsc_lambda scales that.
        self.tsc_lambda = float(getattr(ac, 'tsc_lambda', 0.0))
        # which backbone block's hidden to align: §6's b_TSC = 6, i.e. the
        # output of the 6th block of 12. an ABSOLUTE index, not a fraction --
        # the previous comment here said fraction and the code never was one.
        #
        # this is now LOAD-BEARING in two directions and the caller must honour
        # both, because nothing downstream can detect a mismatch (the two
        # states have identical shape at every depth):
        #   target -- run with stop_at_block=tsc_block, so the truncated
        #             forward IS the §6.4 [IMPL] truncation and the blocks
        #             above it are never built.
        #   source -- must be the SAME depth, tapped from the forward loss()
        #             already runs, via tap_block=_tsc_tap(). passing the final
        #             trunk hidden instead aligns block 12 against block 6 and
        #             the loss still falls.
        self.tsc_block = int(getattr(ac, 'tsc_block', 6))
        self.tsc_warm = float(getattr(ac, 'tsc_decay_start', 0.5))
        self.tsc_end = float(getattr(ac, 'tsc_decay_end', 0.9))

    def _tsc_tap(self):
        """the backbone `tap_block` the source hidden must come from, or None
        when tsc is off so no forward pays for a tap it will not use."""
        return self.tsc_block if self.tsc_lambda > 0 else None

    def _tsc_weight(self):
        """omega(p), §6. p is training progress in [0, 1]."""
        if self.tsc_lambda <= 0:
            return 0.0
        try:
            total = float(self.trainer.max_steps)
            p = float(self.global_step) / total if total > 0 else 0.0
        except (AttributeError, RuntimeError):
            p = 0.0
        import math
        span = max(self.tsc_end - self.tsc_warm, 1e-9)
        c = min(max((p - self.tsc_warm) / span, 0.0), 1.0)
        return self.tsc_lambda * 0.5 * (1.0 + math.cos(math.pi * c))

    @staticmethod
    def _tsc_normalize(h, eps=1e-6):
        """§6: RMSNorm then unit-normalize."""
        h = h.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
        return h / h.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def _tsc_loss(self, x1, z, t, a, tap_src, active, prefix_mask=None):
        """the §6 term on the CLEANER paired state.

        tap_src is the block-`tsc_block` hidden from the forward loss() ALREADY
        runs (tap_block=_tsc_tap()), so the source branch is free and the only
        added cost is the target's TRUNCATED forward -- §6 [IMPL]'s one partial
        pass, not the full second forward this used to run.

        prefix_mask pins the inpainted prefix clean in the paired input exactly
        as the source branch pins it. without it the pair is built at a state
        the map is never trained at, and tsc would pull the trunk toward it.

        returns (loss_map (B, L), diagnostics dict) or (None, {}) when inert.
        """
        w = self._tsc_weight()
        if w <= 0:
            return None, {}

        B, L = t.shape
        # the pair: same x1, same z, a strictly cleaner alpha.
        t_plus = 0.5 * (1.0 + t)
        alpha, _ = self._interp_coeffs(t.unsqueeze(-1), a)
        alpha_p, _ = self._interp_coeffs(t_plus.unsqueeze(-1), a)

        # §6.2: the invariant is on ALPHA. if the schedule does not make t+
        # cleaner, the target would be noisier than the source and the term
        # would train the wrong direction -- refuse rather than run.
        if not bool((alpha_p <= alpha + 1e-6).all()):
            raise ValueError(
                'tsc: t+ = (1+t)/2 is NOT cleaner under this schedule '
                f'(max alpha_plus - alpha = '
                f'{(alpha_p - alpha).max().item():.3e}). the pair would make '
                'the stop-grad target NOISIER than the source. check '
                'interp_schedule / time_schedule before enabling tsc_lambda.')

        I_plus = (1.0 - alpha_p) * x1 + alpha_p * z
        if prefix_mask is not None:
            I_plus = torch.where(prefix_mask.unsqueeze(-1), x1, I_plus)
        zeros = torch.zeros(B, device=x1.device)
        # the cleaner branch is a STOP-GRAD TARGET: no grad, and TRUNCATED at
        # the attachment block (§6 [IMPL]) -- stop_at_block returns that
        # block's hidden directly, so the stack above it and the output layer
        # are never run.
        with torch.no_grad():
            hidden_tgt = self.forward_net(I_plus, zeros,
                                          stop_at_block=self.tsc_block)

        r_src = self._tsc_normalize(tap_src)
        r_tgt = self._tsc_normalize(hidden_tgt).detach()
        loss_map = ((r_src - r_tgt) ** 2).sum(-1)            # (B, L)

        # detach before the scalar read: this is a LOG value, and keeping it
        # attached both warns and pins the graph alive.
        diag = {'tsc_weight': w,
                'tsc_raw': float((loss_map.detach() * active).sum()
                                 / active.sum().clamp(min=1))}
        return w * loss_map, diag
