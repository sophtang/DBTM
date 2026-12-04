import torch
import torch.nn as nn
import torch.nn.functional as F

from dbtm.backbone import DDiTBlock, DDiTFinalLayer, Rotary, TimestepEmbedder


class QualityHead(nn.Module):
    def __init__(self, config, dim_in):
        super().__init__()
        ac = config.algo
        dim, n_heads = ac.predictor_head_dim, ac.predictor_n_heads
        cond_dim = config.model.cond_dim
        self.proj = nn.Linear(dim_in, dim)
        self.sigma_map = TimestepEmbedder(cond_dim)
        self.rotary_emb = Rotary(dim // n_heads)
        self.blocks = nn.ModuleList([
            DDiTBlock(dim, n_heads, cond_dim, dropout=config.model.dropout)
            for _ in range(ac.predictor_head_blocks)])
        self.output_layer = DDiTFinalLayer(dim, 1, cond_dim)

    def forward(self, x):
        h = self.proj(x)
        t = torch.full((x.shape[0],), 0.5, device=x.device, dtype=torch.float32)
        t_cond = F.silu(self.sigma_map(t))
        rotary_cos_sin = self.rotary_emb(h)
        with torch.amp.autocast(device_type=h.device.type, dtype=torch.bfloat16):
            for block in self.blocks:
                h = block(h, rotary_cos_sin, c=t_cond)
            h = self.output_layer(h, c=t_cond)
        return h
