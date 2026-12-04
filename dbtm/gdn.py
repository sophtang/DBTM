import torch
import torch.nn as nn
import torch.nn.functional as F

from dbtm.backbone import LayerNorm, bias_dropout_add_scale, modulate


def _l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


class GDNMixer(nn.Module):
    def __init__(self, dim, n_heads, chunk_size=256, conv_size=4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.chunk_size = chunk_size
        self.conv_size = conv_size
        h = n_heads
        inner = h * self.head_dim
        self.q_proj = nn.Linear(dim, inner, bias=False)
        self.k_proj = nn.Linear(dim, inner, bias=False)
        self.v_proj = nn.Linear(dim, inner, bias=False)
        self.g_proj = nn.Linear(dim, inner, bias=False)
        self.ab_proj = nn.Linear(dim, 2 * h, bias=True)
        self.q_conv = nn.Conv1d(inner, inner, conv_size, groups=inner, bias=False)
        self.k_conv = nn.Conv1d(inner, inner, conv_size, groups=inner, bias=False)
        self.v_conv = nn.Conv1d(inner, inner, conv_size, groups=inner, bias=False)
        self.A_log = nn.Parameter(torch.zeros(h))
        self.dt_bias = nn.Parameter(torch.zeros(h))
        self.sa_mlp = nn.Sequential(
            nn.Linear(2, 4 * h), nn.SiLU(), nn.Linear(4 * h, 2 * h))
        self.sa_mlp[-1].weight.data.zero_()
        self.sa_mlp[-1].bias.data.zero_()
        self.out_norm = LayerNorm(inner)
        self.out_proj = nn.Linear(inner, dim, bias=False)

    def _state_shift(self, x):
        xf = x.to(self.sa_mlp[0].weight.dtype)
        rms = xf.pow(2).mean(-1, keepdim=True).sqrt()
        mu = xf.mean(dim=1, keepdim=True)
        cos = F.cosine_similarity(xf, mu.expand_as(xf), dim=-1,
                                  eps=1e-6).unsqueeze(-1)
        u = self.sa_mlp(torch.cat([rms.clamp_min(1e-6).log(), cos], dim=-1))
        return u.to(x.dtype).chunk(2, dim=-1)

    def _causal_conv(self, conv, x):
        xt = F.pad(x.transpose(1, 2), (self.conv_size - 1, 0))
        return conv(xt).transpose(1, 2)

    def forward(self, x):
        b, l, _ = x.shape
        h, dh = self.n_heads, self.head_dim
        q = _l2norm(self._causal_conv(self.q_conv, F.silu(self.q_proj(x)))
                    .view(b, l, h, dh))
        k = _l2norm(self._causal_conv(self.k_conv, F.silu(self.k_proj(x)))
                    .view(b, l, h, dh))
        v = self._causal_conv(self.v_conv, F.silu(self.v_proj(x))).view(
            b, l, h, dh)
        ab = self.ab_proj(x)
        u_a, u_b = self._state_shift(x)
        a, bl = ab[..., :h] + u_a, ab[..., h:] + u_b
        d = torch.exp(-torch.exp(self.A_log) * F.softplus(a + self.dt_bias))
        beta = torch.sigmoid(bl)
        y = self._scan(q, k, v, d, beta).reshape(b, l, h * dh)
        return self.out_proj(self.out_norm(y) * F.silu(self.g_proj(x)))

    def _scan(self, q, k, v, d, beta):
        b, l, h, dv = v.shape
        dk = k.shape[-1]
        C = self.chunk_size
        pad = (C - l % C) % C
        if pad:
            q, k, v = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, k, v))
            d = F.pad(d, (0, 0, 0, pad), value=1.0)
            beta = F.pad(beta, (0, 0, 0, pad), value=0.0)
        n = (l + pad) // C

        def rs(t, e):
            return t.view(b, n, C, h, e).permute(0, 3, 1, 2, 4)

        q, k, v = rs(q, dk), rs(k, dk), rs(v, dv)
        d = d.view(b, n, C, h).permute(0, 3, 1, 2)
        beta = beta.view(b, n, C, h).permute(0, 3, 1, 2)
        lcp = torch.cumsum(torch.log(d.clamp_min(1e-30)), dim=-1)
        cp = torch.exp(lcp)
        tri = torch.ones(C, C, device=q.device, dtype=torch.bool).tril()
        ratio = torch.exp((lcp.unsqueeze(-1) - lcp.unsqueeze(-2)).clamp_max(0.0))

        S = q.new_zeros(b, h, dk, dv)
        outs = []
        for c in range(n):
            qc, kc, vc = q[:, :, c], k[:, :, c], v[:, :, c]
            bc = beta[:, :, c].unsqueeze(-1)
            cpc = cp[:, :, c].unsqueeze(-1)
            rat = ratio[:, :, c]
            r_S = torch.matmul(kc, S) * cpc
            kk = torch.matmul(kc, kc.transpose(-1, -2)) * rat * tri
            M = torch.eye(C, device=kc.device, dtype=kc.dtype) + bc * kk.tril(-1)
            w = torch.linalg.solve_triangular(M, bc * (vc - r_S), upper=False)
            qk = torch.matmul(qc, kc.transpose(-1, -2)) * rat * tri
            outs.append(torch.matmul(qc, S) * cpc + torch.matmul(qk, w))
            lcpc = lcp[:, :, c]
            tail = torch.exp((lcpc[..., -1:] - lcpc).clamp_max(0.0)).unsqueeze(-1)
            S = cp[:, :, c, -1].view(b, h, 1, 1) * S + torch.matmul(
                (kc * tail).transpose(-1, -2), w)

        y = torch.stack(outs, dim=2).permute(0, 2, 3, 1, 4).reshape(
            b, n * C, h, dv)
        return y[:, :l] if pad else y


class BiGDNBlock(nn.Module):
    def __init__(self, dim, n_heads, cond_dim, mlp_ratio=4, dropout=0.1,
                 reverse=False, chunk_size=256):
        super().__init__()
        self.reverse = reverse
        self.dropout = dropout
        self.norm1 = LayerNorm(dim)
        self.mixer = GDNMixer(dim, n_heads, chunk_size=chunk_size)
        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim, bias=True),
            nn.GELU(approximate='tanh'),
            nn.Linear(mlp_ratio * dim, dim, bias=True))
        self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def forward(self, x, rotary_cos_sin=None, c=None, use_jvp_attn=False):
        x_skip = x
        (shift_msa, scale_msa, gate_msa, shift_mlp,
         scale_mlp, gate_mlp) = self.adaLN_modulation(c)[:, None].chunk(6, dim=2)
        h = modulate(self.norm1(x), shift_msa, scale_msa)
        h = self.mixer(h.flip(1)).flip(1) if self.reverse else self.mixer(h)
        x = bias_dropout_add_scale(h, None, gate_msa, x_skip, self.dropout,
                                   self.training)
        return bias_dropout_add_scale(
            self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp)), None,
            gate_mlp, x, self.dropout, self.training)
