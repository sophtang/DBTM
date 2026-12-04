"""refine-style quality predictor for the btm transport map.

small autonomous dit that reads the map output T(z) and emits a per-token logit;
sigmoid -> quality mu = p(x^i = argmax T(z)^i). trained by bce against
1[argmax T(z) == x] (see REFINE_ATM in algo.py).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# reusable components from flm's dit (handles continuous (B, L, V) input)
import models.dit as flm_dit

Rotary = flm_dit.Rotary
TimestepEmbedder = flm_dit.TimestepEmbedder
EmbeddingLayer = flm_dit.EmbeddingLayer
DDiTBlock = flm_dit.DDiTBlock
DDiTFinalLayer = flm_dit.DDiTFinalLayer


class QualityPredictor(nn.Module):
    """autonomous dit head over token latents with a per-token scalar output.

    input is a continuous (B, L, V) simplex (the map output T(z)); output is
    (B, L, 1) raw logits. constant time token, so it scores a state without
    conditioning on time, matching the map.
    """

    def __init__(self, config, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        ac = config.algo

        dim = int(getattr(ac, 'predictor_hidden_size', 256))
        n_heads = int(getattr(ac, 'predictor_n_heads', 4))
        n_blocks = int(getattr(ac, 'predictor_n_blocks', 4))
        cond_dim = int(config.model.cond_dim)
        dropout = float(getattr(config.model, 'dropout', 0.0))

        self.vocab_embed = EmbeddingLayer(dim, vocab_size)
        self.sigma_map = TimestepEmbedder(cond_dim)
        self.rotary_emb = Rotary(dim // n_heads)
        self.blocks = nn.ModuleList([
            DDiTBlock(dim=dim, n_heads=n_heads, cond_dim=cond_dim,
                      adaLN=True, dropout=dropout)
            for _ in range(n_blocks)
        ])
        self.output_layer = DDiTFinalLayer(
            hidden_size=dim, out_channels=1, cond_dim=cond_dim, adaLN=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """forward pass: (B, L, V) continuous latent -> (B, L, 1) raw logits."""
        h = self.vocab_embed(x)  # (B, L, D)
        # constant time token -> the head cannot condition on time
        t = torch.full((x.shape[0],), 0.5, device=x.device, dtype=torch.float32)
        t_cond = F.silu(self.sigma_map(t))  # (B, cond_dim)

        rotary_cos_sin = self.rotary_emb(h)
        with torch.amp.autocast(device_type=h.device.type,
                                dtype=torch.bfloat16):
            for block in self.blocks:
                h = block(h, rotary_cos_sin, c=t_cond)
            h = self.output_layer(h, c=t_cond)
        return h  # (B, L, 1)


class SharedQualityHead(nn.Module):
    """quality head over the map backbone's own trunk state.

    same output as QualityPredictor, but the input is the trunk's
    pre-output_layer hidden (B, L, D_in) rather than the map output simplex, so
    scoring costs no extra backbone forward: it is a second head on the map's
    trunk, alongside the map's output_layer. n_blocks=0 is a pure per-token
    projection (no cross-token mixing beyond what the trunk already did).
    """

    def __init__(self, config, dim_in: int):
        super().__init__()
        ac = config.algo

        dim = int(getattr(ac, 'predictor_head_dim', 256))
        n_heads = int(getattr(ac, 'predictor_n_heads', 4))
        n_blocks = int(getattr(ac, 'predictor_head_blocks', 2))
        cond_dim = int(config.model.cond_dim)
        dropout = float(getattr(config.model, 'dropout', 0.0))

        self.proj = nn.Linear(dim_in, dim)
        self.sigma_map = TimestepEmbedder(cond_dim)
        self.rotary_emb = Rotary(dim // n_heads)
        self.blocks = nn.ModuleList([
            DDiTBlock(dim=dim, n_heads=n_heads, cond_dim=cond_dim,
                      adaLN=True, dropout=dropout)
            for _ in range(n_blocks)
        ])
        self.output_layer = DDiTFinalLayer(
            hidden_size=dim, out_channels=1, cond_dim=cond_dim, adaLN=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """forward pass: (B, L, D_in) trunk state -> (B, L, 1) raw logits."""
        h = self.proj(x)  # (B, L, D)
        # constant time token -> the head cannot condition on time
        t = torch.full((x.shape[0],), 0.5, device=x.device, dtype=torch.float32)
        t_cond = F.silu(self.sigma_map(t))  # (B, cond_dim)

        rotary_cos_sin = self.rotary_emb(h)
        with torch.amp.autocast(device_type=h.device.type,
                                dtype=torch.bfloat16):
            for block in self.blocks:
                h = block(h, rotary_cos_sin, c=t_cond)
            h = self.output_layer(h, c=t_cond)
        return h  # (B, L, 1)
