import torch
import triton
import triton.language as tl


def _pick_num_warps(block_size: int) -> int:
    if block_size >= 4096:
        return 16
    if block_size >= 2048:
        return 8
    if block_size >= 1024:
        return 4
    return 2


@triton.jit
def _fused_add_rmsnorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    stride_x_m,
    stride_res_m,
    stride_out_m,
    H,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < H

    x = tl.load(x_ptr + row * stride_x_m + cols,
                mask=mask, other=0.0).to(tl.float32)

    if HAS_RESIDUAL:
        res = tl.load(res_ptr + row * stride_res_m + cols,
                      mask=mask, other=0.0).to(tl.float32)
        val = x + res
        tl.store(
            res_ptr + row * stride_res_m + cols,
            val.to(res_ptr.dtype.element_ty),
            mask=mask,
        )
    else:
        val = x

    mean_sq = tl.sum(val * val, axis=0) / H
    rstd = tl.rsqrt(mean_sq + eps)

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out = (val * rstd * w).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out_m + cols, out, mask=mask)


def triton_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    H = orig_shape[-1]
    x_2d = x.reshape(-1, H).contiguous()
    M = x_2d.shape[0]
    out = torch.empty_like(x_2d)

    BLOCK_SIZE = triton.next_power_of_2(H)
    _fused_add_rmsnorm_kernel[(M,)](
        x_2d,
        x_2d,
        weight,
        out,
        x_2d.stride(0),
        x_2d.stride(0),
        out.stride(0),
        H,
        float(eps),
        HAS_RESIDUAL=False,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=_pick_num_warps(BLOCK_SIZE),
    )
    return out.view(orig_shape)


def triton_fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aktualizuje residual in-place (residual += x) i zwraca (normed_out, updated_residual)."""
    orig_shape = x.shape
    H = orig_shape[-1]
    x_2d = x.reshape(-1, H).contiguous()
    res_2d = residual.reshape(-1, H).contiguous()
    M = x_2d.shape[0]
    out = torch.empty_like(x_2d)

    BLOCK_SIZE = triton.next_power_of_2(H)
    _fused_add_rmsnorm_kernel[(M,)](
        x_2d,
        res_2d,
        weight,
        out,
        x_2d.stride(0),
        res_2d.stride(0),
        out.stride(0),
        H,
        float(eps),
        HAS_RESIDUAL=True,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=_pick_num_warps(BLOCK_SIZE),
    )
    return out.view(orig_shape), res_2d.view(orig_shape)
