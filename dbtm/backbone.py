# dit layers adapted from https://github.com/david3684/flm (apache-2.0)

import math

import einops
import flash_attn
import flash_attn.layers.rotary
import torch
import torch.nn as nn
import torch.nn.functional as F

from dbtm.jvp_sdpa import sdpa_jvp


def bias_dropout_add_scale(x, bias, scale, residual, prob, training):
    if bias is not None:
        x = x + bias
    out = scale * F.dropout(x, p=prob, training=training)
    if residual is not None:
        out = residual + out
    return out


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class Rotary(nn.Module):
    def __init__(self, dim, base=10_000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x, seq_dim=1):
        seq_len = x.shape[seq_dim]
        if seq_len != self.seq_len_cached:
            self.seq_len_cached = seq_len
            t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
            freqs = torch.einsum('i,j->ij', t, self.inv_freq.clone())
            emb = torch.cat((freqs, freqs), dim=-1).to(x.device)
            self.cos_cached = emb.cos()[None, :, None, None, :].repeat(
                1, 1, 3, 1, 1)
            self.sin_cached = emb.sin()[None, :, None, None, :].repeat(
                1, 1, 3, 1, 1)
            self.cos_cached[:, :, 2, :, :].fill_(1.)
            self.sin_cached[:, :, 2, :, :].fill_(0.)
        return self.cos_cached, self.sin_cached


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(qkv, cos, sin, use_flash=True):
    cos = cos[0, :, 0, 0, :cos.shape[-1] // 2]
    sin = sin[0, :, 0, 0, :sin.shape[-1] // 2]
    if use_flash:
        return flash_attn.layers.rotary.apply_rotary_emb_qkv_(qkv, cos, sin)
    q, k, v = qkv.unbind(dim=2)
    cos = torch.cat([cos, cos], dim=-1)[None, :, None]
    sin = torch.cat([sin, sin], dim=-1)[None, :, None]
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    return torch.stack([q, k, v], dim=2)


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones([dim]))
        self.dim = dim

    def forward(self, x):
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x = F.layer_norm(x.float(), [self.dim])
        return x * self.weight[None, None, :]


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True))
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(
            start=0, end=half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, t):
        return self.mlp(self.timestep_embedding(
            t, self.frequency_embedding_size))


class EmbeddingLayer(nn.Module):
    def __init__(self, dim, vocab_dim):
        super().__init__()
        self.embedding = nn.Parameter(torch.empty((vocab_dim, dim)))
        torch.nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(self, x):
        return torch.einsum('blv,ve->ble', x.float(),
                            self.embedding.float()).to(x.dtype)


class DDiTBlock(nn.Module):
    def __init__(self, dim, n_heads, cond_dim, mlp_ratio=4, dropout=0.1,
                 fast_jvp=False):
        super().__init__()
        self.n_heads = n_heads
        self.softcap = 50
        self.fast_jvp = fast_jvp
        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim, bias=True),
            nn.GELU(approximate='tanh'),
            nn.Linear(mlp_ratio * dim, dim, bias=True))
        self.dropout = dropout
        self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def _sdpa(self, q, k, v):
        if self.fast_jvp:
            return sdpa_jvp(q, k, v, softcap=self.softcap)
        q = q / (q.shape[-1] ** 0.5)
        w = torch.einsum('bhid,bhjd->bhij', q, k)
        w = self.softcap * torch.tanh(w / self.softcap)
        return torch.einsum('bhij,bhjd->bhid', torch.softmax(w, dim=-1), v)

    def forward(self, x, rotary_cos_sin, c, use_jvp_attn=False):
        x_skip = x
        x = self.norm1(x)
        (shift_msa, scale_msa, gate_msa, shift_mlp,
         scale_mlp, gate_mlp) = self.adaLN_modulation(c)[:, None].chunk(6, dim=2)
        x = modulate(x, shift_msa, scale_msa)
        qkv = einops.rearrange(self.attn_qkv(x),
                               'b s (three h d) -> b s three h d',
                               three=3, h=self.n_heads)
        with torch.amp.autocast(device_type=qkv.device.type, enabled=False):
            cos, sin = rotary_cos_sin
            qkv = apply_rotary_pos_emb(qkv, cos.to(qkv.dtype),
                                       sin.to(qkv.dtype),
                                       use_flash=not use_jvp_attn)
        if use_jvp_attn:
            q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
            x = self._sdpa(q, k, v).transpose(1, 2)
        else:
            x = flash_attn.flash_attn_qkvpacked_func(
                qkv, 0.0, causal=False, softcap=self.softcap)
        x = einops.rearrange(x, 'b s h d -> b s (h d)')
        x = bias_dropout_add_scale(self.attn_out(x), None, gate_msa, x_skip,
                                   self.dropout, self.training)
        return bias_dropout_add_scale(
            self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp)), None,
            gate_mlp, x, self.dropout, self.training)


class DDiTFinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels, cond_dim):
        super().__init__()
        self.norm_final = LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_channels)
        self.linear.weight.data.zero_()
        self.linear.bias.data.zero_()
        self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c)[:, None].chunk(2, dim=2)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class BTMDIT(nn.Module):
    def __init__(self, config, vocab_size):
        super().__init__()
        m = config.model
        dim, cond_dim, n_heads = m.hidden_size, m.cond_dim, m.n_heads
        fast_jvp = bool(config.algo.fast_jvp_attn)
        self.vocab_embed = EmbeddingLayer(dim, vocab_size)
        self.sigma_map = TimestepEmbedder(cond_dim)
        self.rotary_emb = Rotary(dim // n_heads)
        pattern = m.get('block_pattern', None)
        blocks, n_gdn = [], 0
        for i in range(m.n_blocks):
            if pattern is not None and pattern[i % len(pattern)] == 'gdn':
                from dbtm.gdn import BiGDNBlock
                blocks.append(BiGDNBlock(
                    dim, n_heads, cond_dim, dropout=m.dropout,
                    reverse=n_gdn % 2 == 1, chunk_size=m.gdn_chunk_size))
                n_gdn += 1
            else:
                blocks.append(DDiTBlock(dim, n_heads, cond_dim,
                                        dropout=m.dropout, fast_jvp=fast_jvp))
        self.blocks = nn.ModuleList(blocks)
        self.output_layer = DDiTFinalLayer(dim, vocab_size, cond_dim)

    def forward(self, x, use_jvp_attn=False, return_hidden=False):
        h = self.vocab_embed(x)
        t = torch.full((x.shape[0],), 0.5, device=x.device)
        t_cond = F.silu(self.sigma_map(t))
        rotary_cos_sin = self.rotary_emb(h)
        with torch.amp.autocast(device_type=h.device.type, dtype=torch.bfloat16):
            for block in self.blocks:
                h = block(h, rotary_cos_sin, c=t_cond, use_jvp_attn=use_jvp_attn)
            hidden = h
            h = self.output_layer(h, c=t_cond)
        if return_hidden:
            return h, hidden
        return h
