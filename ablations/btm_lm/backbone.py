"""
btm-lm backbone: autonomous dit over token latents. a standard flm dit over a
continuous (b, l, v) latent and a scalar time token; when autonomous the time
token is held constant so the network is state-only.
"""

import os

import omegaconf
import torch
import torch.nn as nn
import torch.nn.functional as F

# reusable components from flm's dit (handles continuous (b, l, v) input)
import models.dit as flm_dit

from btm_lm.jvp_sdpa.functional import sdpa_jvp

Rotary = flm_dit.Rotary
TimestepEmbedder = flm_dit.TimestepEmbedder
EmbeddingLayer = flm_dit.EmbeddingLayer
DDiTBlock = flm_dit.DDiTBlock
DDiTFinalLayer = flm_dit.DDiTFinalLayer


env_val = os.getenv('DIT_USE_COMPILE', '0').lower()
USE_COMPILE = env_val in ['1', 'true', 'yes', 'on']

if USE_COMPILE:
    torch_compile_deco = torch.compile(
        model=None, mode=None, dynamic=False,
        options={"max_autotune": True, "triton.cudagraphs": False})
else:
    torch_compile_deco = lambda x: x


class _JVPBlock(DDiTBlock):
    """DDiTBlock whose forward-mode attention can route through tvm's fused
    triton kernel instead of the O(L^2) materialized sdpa. fast_jvp=False is
    the inherited path, unchanged."""

    fast_jvp = False

    def custom_sdpa(self, q, k, v, softcap=-1.0):
        if not self.fast_jvp:
            return super().custom_sdpa(q, k, v, softcap=softcap)
        assert torch.autograd.forward_ad.unpack_dual(q).tangent is not None, \
            'fused jvp kernel returns garbage outside forward-mode ad'
        # the kernel has no softcap; its own scale is 1/sqrt(D_head), so q is
        # passed unscaled (super() divides q instead).
        return sdpa_jvp(q, k, v)


class BTMDIT(nn.Module):
    """autonomous dit backbone over token latents. input is a continuous
    (b, l, v) latent and a scalar time t; with autonomous the time token is
    replaced by a constant so the net cannot read t.
    """

    def __init__(self, config, vocab_size: int):
        super().__init__()
        if isinstance(config, dict):
            config = omegaconf.OmegaConf.create(config)
        self.config = config
        self.vocab_size = vocab_size

        dim = config.model.hidden_size
        cond_dim = config.model.cond_dim
        n_heads = config.model.n_heads
        n_blocks = config.model.n_blocks
        dropout = config.model.dropout

        self.autonomous = bool(getattr(config.algo, 'autonomous', True))

        # weight-tied recursion (mor-style): apply the interior blocks k times
        # per forward for effective depth without new parameters. 1 = off, the
        # stock stack. middle_cycle keeps the first and last block unique and
        # recurses blocks[1:-1]; full_cycle recurses the whole stack. pure
        # control flow: no module, no rng draw, no state_dict change at any k.
        self.recursion_k = int(getattr(config.model, 'recursion_k', 1))
        self.recursion_scheme = str(
            getattr(config.model, 'recursion_scheme', 'middle_cycle'))
        if self.recursion_scheme not in ('middle_cycle', 'full_cycle'):
            raise ValueError(
                f'recursion_scheme must be middle_cycle|full_cycle, got '
                f'{self.recursion_scheme}')
        if self.recursion_k > 1 and self.recursion_scheme == 'middle_cycle':
            assert n_blocks >= 3, (
                'middle_cycle recursion needs >= 3 blocks '
                f'(got n_blocks={n_blocks})')
        # 1-step-grad (hrm/eqr deep_recursion): 'last' runs the first k-1
        # recursion passes under no_grad so reverse-mode backward and
        # activation memory cost one pass at any k. forward-mode tangents pass
        # through no_grad unchanged (measured 2026-09-04), so the jvp transport
        # term is bit-identical; only the ce/anchor/rollout grads truncate.
        # never detach here: detach DOES zero the tangent.
        self.recursion_grad = str(getattr(config.model, 'recursion_grad', 'all'))
        if self.recursion_grad not in ('all', 'last'):
            raise ValueError(
                f'recursion_grad must be all|last, got {self.recursion_grad}')
        # eqr/hrm input injection: every recursed pass reads the pre-recursion
        # state h0 (block(h + h0)). required by 'last': without it the no_grad
        # settle cuts the reverse chain and everything upstream of the recursed
        # blocks (embedding, first block) would never receive a gradient.
        self.recursion_inject = bool(
            getattr(config.model, 'recursion_inject', False))
        if self.recursion_grad == 'last' and not self.recursion_inject:
            raise ValueError(
                'recursion_grad=last needs recursion_inject=true: the no_grad '
                'settle leaves the embedding and pre-recursion blocks without '
                'a reverse-mode gradient otherwise')
        # eqr's damped noisy update on the recursed passes:
        # h <- (1-d) h + d block(h) + noise * randn. defaults (1.0, 0.0)
        # reduce to h <- block(h) with no extra op and no rng draw.
        self.recursion_damping = float(
            getattr(config.model, 'recursion_damping', 1.0))
        self.recursion_noise = float(
            getattr(config.model, 'recursion_noise', 0.0))
        # mor-style per-cell recursion router (function level: every cell
        # still runs the block, only the residual update is masked to a
        # per-sequence top-k). 'deltanorm' ranks cells by |block(h) - h| with
        # no parameters; 'learned' scores with a shared linear router trained
        # through the gate g = alpha * 2 * sigmoid(score / temp) (== 1 at
        # init, so capacity 1.0 is plain recursion). unselected cells: identity.
        self.recursion_router = str(
            getattr(config.model, 'recursion_router', 'none'))
        if self.recursion_router not in ('none', 'deltanorm', 'learned'):
            raise ValueError(
                f'recursion_router must be none|deltanorm|learned, got '
                f'{self.recursion_router}')
        if self.recursion_router != 'none':
            if self.recursion_k <= 1:
                raise ValueError('recursion_router needs recursion_k > 1')
            if self.recursion_damping != 1.0 or self.recursion_noise > 0:
                raise ValueError(
                    'recursion_router is mutually exclusive with '
                    'recursion_damping/recursion_noise in v1')
            for knob in ('router_aux', 'router_capacity_warmup'):
                if getattr(config.model, knob, 0):
                    raise NotImplementedError(f'{knob}: reserved for v2')
        cap = getattr(config.model, 'recursion_capacity', 1.0)
        if isinstance(cap, (int, float)):
            self.recursion_capacity = [float(cap)] * self.recursion_k
        else:
            self.recursion_capacity = [float(c) for c in cap]
        if len(self.recursion_capacity) != self.recursion_k:
            raise ValueError(
                f'recursion_capacity needs recursion_k={self.recursion_k} '
                f'entries, got {len(self.recursion_capacity)}')
        self.router_alpha = float(getattr(config.model, 'router_alpha', 1.0))
        self.router_temp = float(getattr(config.model, 'router_temp', 1.0))
        self.router_gating = str(
            getattr(config.model, 'router_gating', 'weighted'))
        if self.router_gating not in ('weighted', 'none'):
            raise ValueError(
                f'router_gating must be weighted|none, got {self.router_gating}')
        # eval-side probe hook: a list assigned from outside collects
        # (cycle_idx, per-cell score) per pass; None costs nothing.
        self._score_log = None

        # handles both discrete indices and continuous latents
        self.vocab_embed = EmbeddingLayer(dim, vocab_size)
        self.sigma_map = TimestepEmbedder(cond_dim)
        self.rotary_emb = Rotary(dim // n_heads)
        fast_jvp = bool(getattr(config.algo, 'fast_jvp_attn', False))
        # deltaflow (docs/plan_deltaflow_integration.md): model.block_pattern
        # swaps some blocks for bidirectional gdn mixers. unset -> _pattern is
        # None -> the else branch below, which is the original construction
        # verbatim: no import, no module, no rng draw (section 3a).
        self._block_pattern = None
        if getattr(config.model, 'block_pattern', None) is not None:
            # lazy import: btm_lm.gdn pulls in flm's dit and (later) triton, so
            # a top-level import here would make a gdn-side failure take down
            # every arm that never asked for it.
            from btm_lm import gdn as _gdn
            self._block_pattern = _gdn.resolve_block_pattern(config, n_blocks)
        if self._block_pattern is not None:
            blocks, n_gdn = [], 0
            for kind in self._block_pattern:
                if kind == 'gdn':
                    blocks.append(_gdn.build_gdn_block(
                        config, dim, n_heads, cond_dim, dropout, n_gdn))
                    n_gdn += 1
                else:
                    blocks.append(_JVPBlock(
                        dim=dim, n_heads=n_heads, cond_dim=cond_dim,
                        adaLN=True, dropout=dropout))
            self.blocks = nn.ModuleList(blocks)
        else:
            self.blocks = nn.ModuleList([
                _JVPBlock(dim=dim, n_heads=n_heads, cond_dim=cond_dim,
                          adaLN=True, dropout=dropout)
                for _ in range(n_blocks)
            ])
        for block in self.blocks:
            if isinstance(block, _JVPBlock):
                block.fast_jvp = fast_jvp
        self.output_layer = DDiTFinalLayer(
            hidden_size=dim, out_channels=vocab_size,
            cond_dim=cond_dim, adaLN=True)

        # nextlat lookahead head (docs/nextlat.md head B). appended AFTER every
        # existing module so the knob-off state_dict/param order is unchanged;
        # excluded from the shared map ema (see NextLatMixin._get_parameters),
        # ema'd with phi instead. lazy import: off means no import, no module,
        # no rng draw.
        if float(getattr(config.algo, 'lookahead_lambda', 0.0)) > 0:
            from btm_lm.nextlat import LatentHead
            self.lookahead_head = LatentHead(config, dim_in=dim)

        # learned recursion router, constructed last (state_dict/ema order of
        # everything above is unchanged when off); joins the map ema, so a
        # router-on run is a fresh run (BTMBase.on_train_start guards it).
        if self.recursion_router == 'learned':
            self.router = nn.Linear(dim, 1, bias=False)

    @torch_compile_deco
    def forward(self, x: torch.Tensor, t: torch.Tensor,
                use_jvp_attn: bool = False, return_hidden: bool = False,
                cond_prefix: torch.Tensor = None,
                cond_tokens: torch.Tensor = None,
                tap_block=None, stop_at_block=None):
        """forward pass. x is a (b, l, v) latent (or (b, l) discrete indices),
        t is (b,) scalar time (ignored when autonomous). use_jvp_attn routes
        attention through the jvp-compatible sdpa path for forward-mode ad.
        return_hidden also returns the pre-output_layer trunk state (b, l, d) so
        a shared quality head can score it without a second network forward.
        cond_prefix (b, k, d) is prepended after token embedding and sliced off
        after the trunk, so outputs stay (b, l, v) (hrm-style puzzle embedding).
        cond_tokens (b, l, d) is ADDED to the token embedding in place, so each
        position can read its own source cell locally (hrm-style per-position
        input injection); it changes no shape.
        tap_block adds the hidden after block tap_block (1-based) as a THIRD
        return when return_hidden is set; stop_at_block truncates the stack
        there and returns that hidden alone (tsc, section 6). both default None,
        and with both None the block loop is the original one verbatim.
        """
        if tap_block is not None or stop_at_block is not None:
            if self.recursion_k > 1 or cond_prefix is not None:
                raise NotImplementedError(
                    'tap_block/stop_at_block are wired for the plain lm stack '
                    'only (no recursion_k > 1, no cond_prefix)')
        h = self.vocab_embed(x)  # (B, L, D)
        if cond_tokens is not None:
            h = h + cond_tokens.to(h.dtype)
        if cond_prefix is not None:
            h = torch.cat([cond_prefix.to(h.dtype), h], dim=1)

        if self.autonomous:
            # constant time token -> net cannot condition on time
            t = torch.full_like(t, 0.5)
        t_cond = F.silu(self.sigma_map(t))  # (B, cond_dim)

        rotary_cos_sin = self.rotary_emb(h)
        with torch.amp.autocast(device_type=h.device.type,
                                dtype=torch.bfloat16):
            if self.recursion_k <= 1:
                # tap_block is an EXTRA return, not a replacement for `hidden`:
                # `hidden` is the final trunk state and has other consumers
                # (the shared phi head). tsc needs a different depth from the
                # SAME forward, so it gets its own value.
                tap = None
                for i, block in enumerate(self.blocks):
                    if stop_at_block is not None and i >= stop_at_block:
                        break
                    h = block(h, rotary_cos_sin, c=t_cond,
                              use_jvp_attn=use_jvp_attn)
                    if tap_block is not None and i + 1 == tap_block:
                        tap = h
                # a tap_block past the end of the stack would leave `tap` None
                # and hand tsc a None to normalize several frames later.
                if tap_block is not None and tap is None:
                    raise ValueError(
                        f'tap_block={tap_block} never fired: the stack has '
                        f'{len(self.blocks)} blocks. tsc_block must be '
                        f'<= n_blocks.')
                # truncated: tsc's stop-grad target reads a mid-stack hidden,
                # so every block above it and the output layer are dead work.
                if stop_at_block is not None:
                    return h
            else:
                d, sig = self.recursion_damping, self.recursion_noise

                router = self.recursion_router

                def _pass(h, block, h0, cyc):
                    newh = block(h if h0 is None else h + h0, rotary_cos_sin,
                                 c=t_cond, use_jvp_attn=use_jvp_attn)
                    if router != 'none':
                        delta = newh - h
                        if router == 'deltanorm':
                            score = delta.detach().float().norm(dim=-1)
                        else:
                            score = self.router(h / self.router_temp).squeeze(-1)
                        cap = self.recursion_capacity[cyc]
                        Lr = score.shape[-1]
                        k_keep = max(1, int(round(cap * Lr)))
                        # the selection is discrete: indices from the primal
                        # only (detach here is correct, the mask has no tangent)
                        idx = score.detach().topk(k_keep, dim=-1).indices
                        mask = torch.zeros_like(score, dtype=h.dtype).scatter(
                            -1, idx, 1.0).unsqueeze(-1)
                        if self._score_log is not None:
                            self._score_log.append(
                                (cyc, score.detach().float().cpu()))
                        if router == 'learned' and self.router_gating == 'weighted':
                            gate = self.router_alpha * 2.0 * torch.sigmoid(score)
                            newh = h + mask * gate.unsqueeze(-1).to(h.dtype) * delta
                        else:
                            newh = h + mask * delta
                    if d < 1.0:
                        newh = (1.0 - d) * h + d * newh
                    if sig > 0:
                        newh = newh + sig * torch.randn_like(newh)
                    return newh

                def _cycles(h, blocks, k):
                    h0 = h if self.recursion_inject else None
                    cyc = 0
                    if self.recursion_grad == 'last' and k > 1:
                        with torch.no_grad():
                            for _ in range(k - 1):
                                for block in blocks:
                                    h = _pass(h, block, h0, cyc)
                                cyc += 1
                        # autocast caches the bf16 weight casts made under
                        # no_grad; the graded pass would reuse those graph-less
                        # copies and the recursed blocks would never train.
                        torch.clear_autocast_cache()
                        k = 1
                    for _ in range(k):
                        for block in blocks:
                            h = _pass(h, block, h0, cyc)
                        cyc += 1
                    return h

                if self.recursion_scheme == 'middle_cycle':
                    h = self.blocks[0](h, rotary_cos_sin, c=t_cond,
                                       use_jvp_attn=use_jvp_attn)
                    h = _cycles(h, self.blocks[1:-1], self.recursion_k)
                    h = self.blocks[-1](h, rotary_cos_sin, c=t_cond,
                                        use_jvp_attn=use_jvp_attn)
                else:  # full_cycle
                    h = _cycles(h, self.blocks, self.recursion_k)
            if cond_prefix is not None:
                h = h[:, cond_prefix.shape[1]:]
            hidden = h
            h = self.output_layer(h, c=t_cond)
        if return_hidden and tap_block is not None:
            return h, hidden, tap
        if return_hidden:
            return h, hidden  # (B, L, V), (B, L, D)
        return h  # (B, L, V)
