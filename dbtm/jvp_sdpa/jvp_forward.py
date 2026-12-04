# adapted from https://github.com/lumalabs/tvm (cc by-nc-sa 4.0), itself based on https://github.com/Ryu1845/min-sCM

import math
from typing import Tuple

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice as _libdevice
except ImportError:
    from triton.language.extra.cuda import libdevice as _libdevice


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=8, num_stages=1),
    ],
    key=["B", "H", "L", "D_head"],
)
@triton.jit
def _flash_attention_jvp_multihead_kernel(
    Q,
    K,
    V,
    T_Q,
    T_K,
    T_V,
    Y,
    T_Y,
    M,
    MU,
    LI,
    stride_qb,
    stride_qh,
    stride_ql,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kl,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vl,
    stride_vd,
    stride_tqb,
    stride_tqh,
    stride_tql,
    stride_tqd,
    stride_tkb,
    stride_tkh,
    stride_tkl,
    stride_tkd,
    stride_tvb,
    stride_tvh,
    stride_tvl,
    stride_tvd,
    stride_yb,
    stride_yh,
    stride_yl,
    stride_yd,
    stride_tyb,
    stride_tyh,
    stride_tyl,
    stride_tyd,
    B: tl.constexpr,
    H: tl.constexpr,
    L: tl.constexpr,
    L_kv: tl.constexpr,
    L_div_up: tl.constexpr,
    D_head: tl.constexpr,
    D_head_pow2: tl.constexpr,
    scale: tl.constexpr,
    SOFTCAP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_m = tl.program_id(1)

    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D_head_pow2)

    q_base = Q + pid_b * stride_qb + pid_h * stride_qh
    k_base = K + pid_b * stride_kb + pid_h * stride_kh
    v_base = V + pid_b * stride_vb + pid_h * stride_vh
    tq_base = T_Q + pid_b * stride_tqb + pid_h * stride_tqh
    tk_base = T_K + pid_b * stride_tkb + pid_h * stride_tkh
    tv_base = T_V + pid_b * stride_tvb + pid_h * stride_tvh
    y_base = Y + pid_b * stride_yb + pid_h * stride_yh
    ty_base = T_Y + pid_b * stride_tyb + pid_h * stride_tyh

    q_ptrs = q_base + offs_m[:, None] * stride_ql + offs_d[None, :] * stride_qd
    tq_ptrs = tq_base + offs_m[:, None] * stride_tql + offs_d[None, :] * stride_tqd

    mask_d = offs_d < D_head
    mask_m = offs_m < L
    mask_m_d = mask_m[:, None] & mask_d[None, :]

    q = tl.load(q_ptrs, mask=mask_m_d, other=0.0)
    tq = tl.load(tq_ptrs, mask=mask_m_d, other=0.0)

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, D_head_pow2], dtype=tl.float32)
    g_acc = tl.zeros([BLOCK_M, D_head_pow2], dtype=tl.float32)
    mu_i = tl.zeros(
        [BLOCK_M], dtype=tl.float32
    )
    p_tv_acc = tl.zeros([BLOCK_M, D_head_pow2], dtype=tl.float32)

    for start_n in range(0, L_kv, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_n_curr = start_n + offs_n
        mask_n = offs_n_curr < L_kv
        mask_n_d = mask_n[:, None] & mask_d[None, :]

        k_ptrs = k_base + offs_n_curr[:, None] * stride_kl + offs_d[None, :] * stride_kd
        v_ptrs = v_base + offs_n_curr[:, None] * stride_vl + offs_d[None, :] * stride_vd
        tk_ptrs = (
            tk_base + offs_n_curr[:, None] * stride_tkl + offs_d[None, :] * stride_tkd
        )
        tv_ptrs = (
            tv_base + offs_n_curr[:, None] * stride_tvl + offs_d[None, :] * stride_tvd
        )

        k = tl.load(k_ptrs, mask=mask_n_d, other=0.0)
        v = tl.load(v_ptrs, mask=mask_n_d, other=0.0)
        tk = tl.load(tk_ptrs, mask=mask_n_d, other=0.0)
        tv = tl.load(tv_ptrs, mask=mask_n_d, other=0.0)

        qk = tl.dot(q, tl.trans(k))
        tqk = tl.dot(tq, tl.trans(k)) + tl.dot(q, tl.trans(tk))

        s = qk * scale
        ts = tqk * scale
        if SOFTCAP > 0:
            u = _libdevice.tanh(s / SOFTCAP)
            ts = ts * (1.0 - u * u)
            s = SOFTCAP * u

        s = tl.where(mask_n[None, :], s, float("-inf"))
        ts = tl.where(mask_n[None, :], ts, 0.0)

        m_ij = tl.maximum(m_i, tl.max(s, 1))
        qk = s - m_ij[:, None]
        p = tl.math.exp(qk)

        alpha = tl.math.exp(m_i - m_ij)
        l_ij = tl.sum(p, 1)

        l_i = l_i * alpha + l_ij

        p_typed = p.to(q.dtype)

        acc = acc * alpha[:, None] + tl.dot(p_typed, v)

        p_tqk = p * ts

        mu_ij = tl.sum(p_tqk, 1)
        mu_i = mu_i * alpha + mu_ij

        p_tqk_typed = p_tqk.to(q.dtype)
        g_acc = g_acc * alpha[:, None] + tl.dot(
            p_tqk_typed, v
        )


        p_tv_acc = p_tv_acc * alpha[:, None] + tl.dot(
            p_typed, tv
        )

        m_i = m_ij

    m_i += tl.math.log(l_i)
    y_out = acc / l_i[:, None]

    t_p_v = g_acc - mu_i[:, None] * y_out
    t_y_out = (t_p_v + p_tv_acc) / l_i[:, None]

    y_ptrs = y_base + offs_m[:, None] * stride_yl + offs_d[None, :] * stride_yd
    ty_ptrs = ty_base + offs_m[:, None] * stride_tyl + offs_d[None, :] * stride_tyd

    tl.store(y_ptrs, y_out, mask=mask_m_d)
    tl.store(ty_ptrs, t_y_out, mask=mask_m_d)

    m_ptrs = M + pid_bh * L_div_up + offs_m
    mu_ptrs = MU + pid_bh * L_div_up + offs_m
    li_ptrs = LI + pid_bh * L_div_up + offs_m
    tl.store(m_ptrs, m_i)
    tl.store(mu_ptrs, mu_i / l_i)
    tl.store(li_ptrs, l_i)


def flash_attention_jvp_multihead_triton_kernel_wrapper(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    t_Q: torch.Tensor,
    t_K: torch.Tensor,
    t_V: torch.Tensor,
    scale: float | None = None,
    y: torch.Tensor | None = None,
    t_y: torch.Tensor | None = None,
    M: torch.Tensor | None = None,
    MU: torch.Tensor | None = None,
    LI: torch.Tensor | None = None,
    return_M: bool = False,
    softcap: float = -1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = Q.device
    dtype = Q.dtype
    B, H, L, D_head = Q.shape
    L_kv = K.shape[-2]

    if D_head < 16:
        raise ValueError(
            f"D_head must be >= 16 for efficient Triton kernel, got {D_head}"
        )

    if scale is None:
        scale = 1.0 / (D_head**0.5)

    assert Q.shape == (B, H, L, D_head), f"Q shape mismatch: {Q.shape}"
    assert K.shape == (B, H, L_kv, D_head), f"K shape mismatch: {K.shape}"
    assert V.shape == (B, H, L_kv, D_head), f"V shape mismatch: {V.shape}"
    assert t_Q.shape == (B, H, L, D_head), f"t_Q shape mismatch: {t_Q.shape}"
    assert t_K.shape == (B, H, L_kv, D_head), f"t_K shape mismatch: {t_K.shape}"
    assert t_V.shape == (B, H, L_kv, D_head), f"t_V shape mismatch: {t_V.shape}"

    if y is None:
        y = torch.zeros((B, H, L, D_head), dtype=dtype, device=device)
    if t_y is None:
        t_y = torch.zeros((B, H, L, D_head), dtype=dtype, device=device)

    stride_qb, stride_qh, stride_ql, stride_qd = Q.stride()
    stride_kb, stride_kh, stride_kl, stride_kd = K.stride()
    stride_vb, stride_vh, stride_vl, stride_vd = V.stride()
    stride_tqb, stride_tqh, stride_tql, stride_tqd = t_Q.stride()
    stride_tkb, stride_tkh, stride_tkl, stride_tkd = t_K.stride()
    stride_tvb, stride_tvh, stride_tvl, stride_tvd = t_V.stride()
    stride_yb, stride_yh, stride_yl, stride_yd = y.stride()
    stride_tyb, stride_tyh, stride_tyl, stride_tyd = t_y.stride()

    L_div_up = triton.cdiv(L, 128) * 128

    if M is None:
        M = torch.empty((B, H, L_div_up), device=Q.device, dtype=torch.float32)
    if MU is None:
        MU = torch.empty((B, H, L_div_up), device=Q.device, dtype=torch.float32)
    if LI is None:
        LI = torch.empty((B, H, L_div_up), device=Q.device, dtype=torch.float32)

    D_head_pow2 = 2 ** math.ceil(math.log2(D_head))
    grid = lambda meta: (B * H, triton.cdiv(L, meta["BLOCK_M"]))

    _flash_attention_jvp_multihead_kernel[grid](
        Q,
        K,
        V,
        t_Q,
        t_K,
        t_V,
        y,
        t_y,
        M,
        MU,
        LI,
        stride_qb,
        stride_qh,
        stride_ql,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kl,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vl,
        stride_vd,
        stride_tqb,
        stride_tqh,
        stride_tql,
        stride_tqd,
        stride_tkb,
        stride_tkh,
        stride_tkl,
        stride_tkd,
        stride_tvb,
        stride_tvh,
        stride_tvl,
        stride_tvd,
        stride_yb,
        stride_yh,
        stride_yl,
        stride_yd,
        stride_tyb,
        stride_tyh,
        stride_tyl,
        stride_tyd,
        B,
        H,
        L,
        L_kv,
        L_div_up,
        D_head,
        D_head_pow2,
        scale,
        softcap,
    )
    if return_M:
        return y, t_y, M, MU, LI
    else:
        return y, t_y


