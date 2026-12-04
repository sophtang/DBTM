# adapted from https://github.com/lumalabs/tvm (cc by-nc-sa 4.0)

import math

import torch

from dbtm.jvp_sdpa.flash_backward import _flash_attn_backward
from dbtm.jvp_sdpa.jvp_forward import (
    flash_attention_jvp_multihead_triton_kernel_wrapper)


class _JVPInner(torch.autograd.Function):
    @staticmethod
    def forward(q, k, v, t_q, t_k, t_v, o, M, MU, LI, softcap=-1.0):
        with torch.no_grad():
            _, t_o, M, MU, LI = flash_attention_jvp_multihead_triton_kernel_wrapper(
                Q=q, K=k, V=v, t_Q=t_q, t_K=t_k, t_V=t_v, y=o, M=M, MU=MU,
                LI=LI, return_M=True, softcap=softcap)
        return t_o, M, MU, LI

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, grad_output):
        pass


class _JVPForward(torch.autograd.Function):
    @staticmethod
    def forward(q, k, v, t_q, t_k, t_v, y, M, softcap=-1.0):
        B, H, S, _ = q.shape
        S_kv = k.shape[-2]
        S_div_up = ((S + 127) // 128) * 128
        MU = torch.zeros((B, H, S_div_up), device=q.device, dtype=torch.float32)
        LI = torch.full((B, H, S_div_up), fill_value=S_kv, device=q.device,
                        dtype=torch.float32)
        return _JVPInner.apply(q, k, v, t_q, t_k, t_v, y, M, MU, LI, softcap)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, *args):
        raise NotImplementedError(
            'gradients through the jvp tangent are not supported')


class _SDPABackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, o, do, M, softcap=-1.0):
        with torch.inference_mode():
            q, k, v, o, do = (x.transpose(-2, -3) for x in (q, k, v, o, do))
            dq, dk, dv = (torch.empty_like(x) for x in (q, k, v))
            _flash_attn_backward(do, q, k, v, o, M, dq, dk, dv, bias=None,
                                 causal=False, softmax_scale=None,
                                 softcap=softcap)
        return tuple(x.transpose(-2, -3) for x in (dq, dk, dv))

    @staticmethod
    def backward(ctx, *args):
        raise NotImplementedError


class _SDPA(torch.autograd.Function):
    @staticmethod
    def forward(q, k, v, softcap=-1.0):
        B, H, S, _ = q.shape
        S_kv = k.shape[-2]
        y = torch.empty((B, H, S, v.shape[-1]), device=q.device, dtype=q.dtype)
        S_div_up = ((S + 127) // 128) * 128
        M = torch.full((B, H, S_div_up), fill_value=math.log(S_kv),
                       device=q.device, dtype=torch.float32)
        return y, M

    @staticmethod
    def setup_context(ctx, inputs, output):
        q, k, v, softcap = inputs
        ctx.softcap = softcap
        ctx.save_for_forward(q, k, v, *output)
        ctx.save_for_backward(q, k, v, *output)
        ctx.set_materialize_grads(False)

    @staticmethod
    def jvp(ctx, t_q, t_k, t_v, t_softcap=None):
        q, k, v, y, M = ctx.saved_for_forward
        t_y, _, _, _ = _JVPForward.apply(q, k, v, t_q, t_k, t_v, y, M,
                                         ctx.softcap)
        return t_y, M

    @staticmethod
    def backward(ctx, d_y, d_M):
        with torch.inference_mode():
            if d_y is None:
                return None, None, None, None
            q, k, v, y, M = ctx.saved_tensors
            dq, dk, dv = _SDPABackward.apply(q, k, v, y, d_y, M, ctx.softcap)
        return dq, dk, dv, None


@torch._dynamo.disable
def sdpa_jvp(q, k, v, softcap=-1.0):
    y, _ = _SDPA.apply(q, k, v, softcap)
    return y
