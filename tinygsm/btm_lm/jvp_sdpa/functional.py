"""fused flash attention with forward-mode (jvp) support, plus tanh softcap.

vendored from tvm/jvp_utils (Terminal Velocity Matching, Luma AI) and modified:

- added tanh softcap to the fused jvp forward (ryu_triton.py) and to the primal
  backward (flash_attn_triton.py). btm_lm's DDiTBlock runs softcap=50 and its
  attention logits reach ~2880, so the cap is fully saturating and dropping it
  is not an option.
- dropped the jaxtyping dependency (annotation-only, not installed here).
- did NOT vendor flash_jvp_backward.py -- the tangent backward. every jvp site
  in btm_lm/algo.py detaches the tangent (`tgt = (pred + jvp).detach()`), so it
  never runs. it is also the one kernel that would need softcap threaded
  through a second time; leaving it out turns "silently wrong gradients" into a
  loud error if anyone ever removes a detach.
"""

import math
from typing import Any

import torch


class TritonJVPSDPAInnerFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        t_q: torch.Tensor,
        t_k: torch.Tensor,
        t_v: torch.Tensor,
        o: torch.Tensor,
        M: torch.Tensor,
        MU: torch.Tensor,
        LI: torch.Tensor,
        softcap: float,
    ):
        from .ryu_triton import (
            flash_attention_jvp_multihead_triton_kernel_wrapper,
        )

        with torch.no_grad():
            o_new, t_o, M, MU, LI = flash_attention_jvp_multihead_triton_kernel_wrapper(
                Q=q,
                K=k,
                V=v,
                t_Q=t_q,
                t_K=t_k,
                t_V=t_v,
                y=o,
                M=M,
                MU=MU,
                LI=LI,
                return_M=True,
                softcap=softcap,
            )
        return t_o, M, MU, LI

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        pass


class SDPAJVPForwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(q, k, v, t_q, t_k, t_v, y, M, softcap):
        B, H, S, D = q.shape
        S_kv = k.shape[-2]
        S_div_up = ((S + 127) // 128) * 128
        MU = torch.zeros((B, H, S_div_up), device=q.device, dtype=torch.float32)
        LI = torch.full((B, H, S_div_up), fill_value=S_kv, device=q.device, dtype=torch.float32)
        t_y, M, MU, LI = TritonJVPSDPAInnerFunction.apply(
            q, k, v, t_q, t_k, t_v, y, M, MU, LI, softcap
        )

        return t_y, M, MU, LI

    @staticmethod
    def setup_context(ctx, inputs: tuple[Any, ...], output: Any) -> Any:
        pass

    @staticmethod
    def backward(ctx, d_t_y, *args):
        raise NotImplementedError(
            'the tangent backward (flash_jvp_backward.py) is not vendored, so '
            'gradients cannot flow through the jvp output. btm_lm detaches it '
            '(`tgt = (pred + jvp).detach()`); if you removed that detach, either '
            'restore it or port flash_jvp_backward.py AND thread the softcap '
            'derivative through it.'
        )


class SDPABackwardFunction(torch.autograd.Function):
    def forward(ctx, q, k, v, o, do, M, softcap):
        with torch.inference_mode():
            q = q.transpose(-2, -3)
            k = k.transpose(-2, -3)
            v = v.transpose(-2, -3)
            o = o.transpose(-2, -3)
            do = do.transpose(-2, -3)
            lse = M
            dq = torch.empty_like(q)
            dk = torch.empty_like(k)
            dv = torch.empty_like(v)
            from .flash_attn_triton import (
                _flash_attn_backward,
            )

            S_lse = lse.shape[-1]
            assert (
                S_lse % 128 == 0
            ), f"lse seq length must be divisible by 128, got {S_lse}"

            _flash_attn_backward(
                do,
                q,
                k,
                v,
                o,
                lse,
                dq,
                dk,
                dv,
                bias=None,
                causal=False,
                softmax_scale=None,
                softcap=softcap,
            )
            dq = dq.transpose(-2, -3)
            dk = dk.transpose(-2, -3)
            dv = dv.transpose(-2, -3)
        return dq, dk, dv

    @staticmethod
    def backward(ctx, *args):
        raise NotImplementedError("Not implemented")


class SDPAFunction(torch.autograd.Function):
    @staticmethod
    def forward(q, k, v, softcap):
        """
        Creates some empty tensors which will be used only in the jvp forward.
        We have to allocate all of them here instead of in the setup_context function,
        because the backward of this function would otherwise not a different copy of the tensors with invalid values.
        """
        B, H, S, D = q.shape
        S_kv = k.shape[-2]
        D_v = v.shape[-1]
        y = torch.empty((B, H, S, D_v), device=q.device, dtype=q.dtype)
        S_div_up = ((S + 127) // 128) * 128
        M = torch.full((B, H, S_div_up), fill_value=math.log(S_kv), device=q.device, dtype=torch.float32)

        return y, M

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> Any:
        q, k, v, softcap = inputs
        ctx.softcap = softcap
        ctx.save_for_forward(q, k, v, *output)
        ctx.save_for_backward(q, k, v, *output)
        ctx.set_materialize_grads(False)

    @staticmethod
    def jvp(ctx, t_q, t_k, t_v, t_softcap):
        (
            q,
            k,
            v,
            y,
            M,
        ) = ctx.saved_for_forward
        t_y, _, _, _ = SDPAJVPForwardFunction.apply(  # type: ignore
            q,
            k,
            v,
            t_q,
            t_k,
            t_v,
            y,
            M,
            ctx.softcap,
        )
        return t_y, M

    @staticmethod
    def backward(ctx, d_y, d_M):
        with torch.inference_mode():
            if d_y is None:
                return None, None, None, None
            q, k, v, y, M = ctx.saved_tensors
            dq, dk, dv = SDPABackwardFunction.apply(q, k, v, y, d_y, M, ctx.softcap)  # type: ignore

        return dq, dk, dv, None


@torch._dynamo.disable
def sdpa_jvp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softcap: float = -1.0,
) -> torch.Tensor:
    """
    Fused scaled dot product attention with jvp support.

    Pytorch's torch.nn.functional.scaled_dot_product_attention does not support jvp which is why we had to implement it ourselves.
    Please note that jvp is VERY heavy even with special triton kernels. The main benefit of these kernels over vanilla sdpa is that the peak memory usage is much lower.

    Supports FP16 and BF16. Not tested with FP32.

    `softcap > 0` applies `softcap * tanh(score / softcap)` to the scaled scores
    before the softmax, matching flm's DDiTBlock. `softcap <= 0` disables it.

    WARNING:
    - running this kernel without JVP will produce wrong results!

    How this sdpa works:
    - First, the normal "forward" of the sdpa is called. After that, the autograd function tools call "setup_context" followed by "jvp"
    - As we can fuse the triton kernels for "normal" and "jvp" forward, we pre-allocate the outputs of the
      normal forward in the "forward", but initialize them only later in the "jvp" method using our fused kernel.
    - In the backward pass, jvp and normal are processed separately since pytorch does not provide a way to track and combine the gradients of the two outputs.
    - The forward of the jvp sdpa uses a customized version of Ryu's jvp triton kernel (ryu_triton.py).
    - The backward of the normal sdpa uses Tri Dao's triton flash attention kernel (flash_attn_triton.py).
    - The backward of the jvp sdpa is NOT vendored; the tangent must stay detached.

    usage example:
    ```
    y, t_y = torch.func.jvp(sdpa_jvp, (q, k, v), (t_q, t_k, t_v))
    ```
    Or just wrap the entire model that is using this sdpa with torch.func.jvp

    """

    y, _ = SDPAFunction.apply(q, k, v, softcap)
    return y
