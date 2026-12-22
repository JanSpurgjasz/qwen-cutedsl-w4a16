import torch
import triton
import triton.language as tl


@triton.jit
def _fused_swiglu_kernel(
    gate_up_ptr,
    out_ptr,
    stride_gu_m,
    stride_out_m,
    inter_dim,
    BLOCK_SIZE: tl.constexpr,
):
    pid_col = tl.program_id(0)
    row = tl.program_id(1)

    cols = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < inter_dim

    base_in = gate_up_ptr + row * stride_gu_m
    g = tl.load(base_in + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base_in + inter_dim + cols, mask=mask, other=0.0).to(tl.float32)

    silu_g = g * tl.sigmoid(g)
    out = (silu_g * u).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out_m + cols, out, mask=mask)


def triton_fused_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    *batch_dims, two_i = gate_up.shape
    inter_dim = two_i // 2
    x_2d = gate_up.reshape(-1, two_i).contiguous()
    M = x_2d.shape[0]
    out = torch.empty((M, inter_dim), device=gate_up.device, dtype=gate_up.dtype)

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(inter_dim, BLOCK_SIZE), M)
    _fused_swiglu_kernel[grid](
        x_2d,
        out,
        x_2d.stride(0),
        out.stride(0),
        inter_dim,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4,
    )
    return out.view(*batch_dims, inter_dim)