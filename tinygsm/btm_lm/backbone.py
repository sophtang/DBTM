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
    """DDiTBlock whose forward-mode attention can route through the fused flash
    jvp triton kernel instead of the O(l^2) materialized sdpa. off by default,
    in which case this is exactly the base block.
    """

    fast_jvp = False

    def custom_sdpa(self, q, k, v, softcap=-1.0):
        if not self.fast_jvp:
            return super().custom_sdpa(q, k, v, softcap=softcap)
        # the kernel fuses the primal and tangent forwards, so outside
        # forward-mode ad the primal output is uninitialized memory.
        assert torch.autograd.forward_ad.unpack_dual(q).tangent is not None, \
            'fast_jvp_attn kernel returns garbage outside forward-mode ad'
        from btm_lm.jvp_sdpa import sdpa_jvp
        return sdpa_jvp(q, k, v, softcap=softcap)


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
        fast_jvp = bool(getattr(config.algo, 'fast_jvp_attn', False))

        # handles both discrete indices and continuous latents
        self.vocab_embed = EmbeddingLayer(dim, vocab_size)
        self.sigma_map = TimestepEmbedder(cond_dim)
        self.rotary_emb = Rotary(dim // n_heads)
        self.blocks = nn.ModuleList([
            _JVPBlock(dim=dim, n_heads=n_heads, cond_dim=cond_dim,
                      adaLN=True, dropout=dropout)
            for _ in range(n_blocks)
        ])
        for block in self.blocks:
            block.fast_jvp = fast_jvp
        self.output_layer = DDiTFinalLayer(
            hidden_size=dim, out_channels=vocab_size,
            cond_dim=cond_dim, adaLN=True)

    @torch_compile_deco
    def forward(self, x: torch.Tensor, t: torch.Tensor,
                use_jvp_attn: bool = False, return_hidden: bool = False):
        """forward pass. x is a (b, l, v) latent (or (b, l) discrete indices),
        t is (b,) scalar time (ignored when autonomous). use_jvp_attn routes
        attention through the jvp-compatible sdpa path for forward-mode ad.
        return_hidden also returns the pre-output_layer trunk state (b, l, d) so
        a shared quality head can score it without a second network forward.
        """
        h = self.vocab_embed(x)  # (B, L, D)

        if self.autonomous:
            # constant time token -> net cannot condition on time
            t = torch.full_like(t, 0.5)
        t_cond = F.silu(self.sigma_map(t))  # (B, cond_dim)

        rotary_cos_sin = self.rotary_emb(h)
        with torch.amp.autocast(device_type=h.device.type,
                                dtype=torch.bfloat16):
            for block in self.blocks:
                h = block(h, rotary_cos_sin, c=t_cond,
                          use_jvp_attn=use_jvp_attn)
            hidden = h
            h = self.output_layer(h, c=t_cond)
        if return_hidden:
            return h, hidden  # (B, L, V), (B, L, D)
        return h  # (B, L, V)
