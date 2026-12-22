from functools import lru_cache
import torch
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int8, Int32, Constexpr
from cutlass.memory import SmemAllocator

WARPS_PER_BLOCK = 4
ROWS_PER_WARP = 2
ROWS_PER_BLOCK = WARPS_PER_BLOCK * ROWS_PER_WARP  # 8 wierszy na blok
THREADS_PER_BLOCK = WARPS_PER_BLOCK * 32          # 128 wątków
VEC_W = 16                                        # 16 x INT8 = 16B (LDG.128)


@cute.kernel
def _w8a16_gemv_vec128_kernel(
    x: cute.Tensor,       # [K]    bf16 (K podzielne przez 16)
    w_q: cute.Tensor,     # [N, K] int8
    scales: cute.Tensor,  # [N]    fp32
    bias: cute.Tensor,    # [N]    bf16
    out: cute.Tensor,     # [N]    bf16
    has_bias: Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    N, K = w_q.shape[0], w_q.shape[1]

    num_w_chunks = K // VEC_W
    warp_id = tidx // 32
    lane_id = tidx % 32

    row0 = bidx * ROWS_PER_BLOCK + warp_id * ROWS_PER_WARP
    row1 = row0 + 1

    if row0 < N:
        w_row0 = w_q[row0, None]
        has_row1 = row1 < N

        acc0_a = Float32(0.0)
        acc0_b = Float32(0.0)
        acc1_a = Float32(0.0)
        acc1_b = Float32(0.0)

        gw_chunk = lane_id
        while gw_chunk < num_w_chunks:
            x_vec = cute.local_tile(
                x, (VEC_W,), (gw_chunk,)).load().to(Float32)
            w0_vec = cute.local_tile(
                w_row0, (VEC_W,), (gw_chunk,)).load().to(Float32)

            for pair in cutlass.range_constexpr(VEC_W // 2):
                i = pair * 2
                acc0_a = acc0_a + x_vec[i] * w0_vec[i]
                acc0_b = acc0_b + x_vec[i + 1] * w0_vec[i + 1]

            if has_row1:
                w_row1 = w_q[row1, None]
                w1_vec = cute.local_tile(
                    w_row1, (VEC_W,), (gw_chunk,)).load().to(Float32)
                for pair in cutlass.range_constexpr(VEC_W // 2):
                    i = pair * 2
                    acc1_a = acc1_a + x_vec[i] * w1_vec[i]
                    acc1_b = acc1_b + x_vec[i + 1] * w1_vec[i + 1]

            gw_chunk = gw_chunk + 32

        acc0 = acc0_a + acc0_b
        acc1 = acc1_a + acc1_b

        for offset in cutlass.range_constexpr(5):
            shift = 16 >> offset
            acc0 = acc0 + cute.arch.shuffle_sync_bfly(acc0, shift)
            if has_row1:
                acc1 = acc1 + cute.arch.shuffle_sync_bfly(acc1, shift)

        if lane_id == 0:
            res0 = acc0 * scales[row0]
            if cutlass.const_expr(has_bias):
                res0 = res0 + Float32(bias[row0])
            out[row0] = BFloat16(res0)

            if has_row1:
                res1 = acc1 * scales[row1]
                if cutlass.const_expr(has_bias):
                    res1 = res1 + Float32(bias[row1])
                out[row1] = BFloat16(res1)


@cute.jit
def _launch_w8a16_gemv(
    x: cute.Tensor,
    w_q: cute.Tensor,
    scales: cute.Tensor,
    bias: cute.Tensor,
    out: cute.Tensor,
    stream,
    has_bias: Constexpr[bool],
):
    N = w_q.shape[0]
    grid_x = (N + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK
    _w8a16_gemv_vec128_kernel(x, w_q, scales, bias, out, has_bias).launch(
        grid=(grid_x, 1, 1),
        block=(THREADS_PER_BLOCK, 1, 1),
        stream=stream,
    )


@lru_cache(maxsize=4)
def _compile_w8a16_gemv(has_bias: bool):
    n = cute.sym_int()
    k = cute.sym_int(divisibility=VEC_W)
    f_x = cute.runtime.make_fake_compact_tensor(
        BFloat16, (k,), assumed_align=16)
    f_w = cute.runtime.make_fake_compact_tensor(
        Int8, (n, k), stride_order=(1, 0), assumed_align=16)
    f_s = cute.runtime.make_fake_compact_tensor(
        Float32, (n,), assumed_align=16)
    f_b = cute.runtime.make_fake_compact_tensor(
        BFloat16, (n,), assumed_align=16)
    f_o = cute.runtime.make_fake_compact_tensor(
        BFloat16, (n,), assumed_align=16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        _launch_w8a16_gemv,
        f_x, f_w, f_s, f_b, f_o,
        stream,
        has_bias,
        options="--enable-tvm-ffi",
    )


@torch.library.custom_op("qwen_hybrid::w8a16_gemv_nobias", mutates_args=())
def _w8a16_gemv_nobias_op(
    x_1d: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    out_1d = torch.empty(
        (w_q.shape[0],), device=x_1d.device, dtype=torch.bfloat16)
    _compile_w8a16_gemv(False)(x_1d, w_q, scales, out_1d, out_1d)
    return out_1d.unsqueeze(0)


@_w8a16_gemv_nobias_op.register_fake
def _(x_1d: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return torch.empty((1, w_q.shape[0]), device=x_1d.device, dtype=torch.bfloat16)


@torch.library.custom_op("qwen_hybrid::w8a16_gemv_bias", mutates_args=())
def _w8a16_gemv_bias_op(
    x_1d: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    out_1d = torch.empty(
        (w_q.shape[0],), device=x_1d.device, dtype=torch.bfloat16)
    _compile_w8a16_gemv(True)(x_1d, w_q, scales, bias, out_1d)
    return out_1d.unsqueeze(0)


@_w8a16_gemv_bias_op.register_fake
def _(
    x_1d: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return torch.empty((1, w_q.shape[0]), device=x_1d.device, dtype=torch.bfloat16)


def cutedsl_w8a16_gemv(
    x: torch.Tensor,
    w_q: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Wektorowy W8A16 GEMV (LDG.128) w CuTe DSL dla dekodowania batch=1."""
    assert w_q.shape[1] % VEC_W == 0, f"Wymiar K ({w_q.shape[1]}) musi być podzielny przez {VEC_W}"
    x_1d = x.reshape(-1).to(torch.bfloat16).contiguous()
    if bias is not None:
        return _w8a16_gemv_bias_op(x_1d, w_q, scales, bias)
    return _w8a16_gemv_nobias_op(x_1d, w_q, scales)
