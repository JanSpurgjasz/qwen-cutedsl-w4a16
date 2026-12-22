from functools import lru_cache
import torch
import triton
import triton.language as tl
import cutlass
import cutlass.cute as cute
import cutlass.memory as cute_mem
from cutlass import BFloat16, Float16, Float32, Int32, Uint8, Constexpr

from cutedsl_ops.w4a16_tc_gemm import triton_w4a16_tc_gemm_fast

GROUP_SIZE = 128
VEC_PACKED = 8   # 8 x uint8 = 8B (LDG.64) = 16 wag INT4
VEC_X = 16       # 16 x (fp16|bf16) = 32B

# Progi 3-drożnego routingu dla M == 1 (zweryfikowane Cold-L2 + Nsight Compute):
#   N > 4096             -> 2row-4w (gate_up, lm_head: mały grid, reuse x)
#   N <= 4096, K >= 4096 -> 4wpr    (down_proj: 4 warpy/wiersz, ~100% occupancy na 66 SM)
#   N <= 4096, K <  4096 -> 1row-2w (qkv, o_proj: 3 pełne iteracje/warp bez bariery SMEM)
GEMV_SMALL_N_THRESHOLD = 4096
GEMV_LONG_K_THRESHOLD = 4096

SMALL_M_WARPS = 4
SMALL_M_THREADS = SMALL_M_WARPS * 32


def quantize_w4a16_g128_packed(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymetryczna kwantyzacja RTN INT4 (group_size=128) w układzie 1-kopiowym:
    zwraca (w_packed [N, K//2] uint8, scales_t [G, N] fp16, zeros_adj_t [G, N] fp16),
    gdzie zeros_adj_t = z - 16.0 * s (wyliczone w FP32).
    """
    N, K = weight.shape
    assert K % GROUP_SIZE == 0, f"Wymiar K ({K}) musi być podzielny przez {GROUP_SIZE}"
    w_g = weight.float().reshape(N, K // GROUP_SIZE, GROUP_SIZE)
    w_min = w_g.amin(dim=-1)
    w_max = w_g.amax(dim=-1)
    scales = ((w_max - w_min) / 15.0).clamp(min=1e-7)
    q = torch.round(
        (w_g - w_min.unsqueeze(-1)) / scales.unsqueeze(-1)
    ).clamp(0, 15).to(torch.uint8)
    q_pairs = q.reshape(N, K // 2, 2)
    w_packed = (q_pairs[..., 0] | (q_pairs[..., 1] << 4)).contiguous()
    zeros_adj = w_min - 16.0 * scales
    scales_t = scales.t().contiguous().to(torch.float16)
    zeros_adj_t = zeros_adj.t().contiguous().to(torch.float16)
    return w_packed, scales_t, zeros_adj_t


def quantize_w4a16_group128(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Legacy wrapper zwracający (w_packed [N, K//2], scales [N, G], zeros [N, G])."""
    w_packed, scales_t, zeros_adj_t = quantize_w4a16_g128_packed(weight)
    s_f = scales_t.t().contiguous().float()
    z_f = zeros_adj_t.t().contiguous().float() + 16.0 * s_f
    return w_packed, s_f.to(torch.bfloat16), z_f.to(torch.bfloat16)


@triton.jit
def _dequant_w4a16_g128_packed_kernel(
    W_ptr,     # [N, K // 2] uint8
    ST_ptr,    # [G, N] fp16/bf16
    ZAT_ptr,   # [G, N] fp16/bf16 (zeros_adj = z - 16*s)
    Out_ptr,   # [N, K] fp16/bf16
    N,
    K,
    IS_FP16: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    K_half = K // 2
    b_offs = tl.arange(0, 64)

    p = tl.load(
        W_ptr + offs_n[:, None] * K_half + pid_g * 64 + b_offs[None, :],
        mask=mask_n[:, None],
        other=0,
    )
    s = tl.load(ST_ptr + pid_g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    z_adj = tl.load(ZAT_ptr + pid_g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    z = z_adj + 16.0 * s

    lo_f = (p & 0x0F).to(tl.float32) * s[:, None] + z[:, None]
    hi_f = (p >> 4).to(tl.float32) * s[:, None] + z[:, None]
    lo = lo_f.to(tl.float16 if IS_FP16 else tl.bfloat16)
    hi = hi_f.to(tl.float16 if IS_FP16 else tl.bfloat16)
    w_out = tl.interleave(lo, hi)

    out_offs = tl.arange(0, 128)
    tl.store(
        Out_ptr + offs_n[:, None] * K + pid_g * 128 + out_offs[None, :],
        w_out,
        mask=mask_n[:, None],
    )


def dequantize_w4a16_g128_packed(
    w_packed: torch.Tensor,
    scales_t: torch.Tensor,
    zeros_adj_t: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Sfuzowana dekwantyzacja z 1-kopiowego formatu [G, N] prosto do FP16 lub BF16 (M > 256)."""
    N, K_half = w_packed.shape
    K = K_half * 2
    G = K // GROUP_SIZE
    is_fp16 = out_dtype == torch.float16
    out = torch.empty((N, K), device=w_packed.device, dtype=out_dtype)
    BLOCK_N = 16
    _dequant_w4a16_g128_packed_kernel[(triton.cdiv(N, BLOCK_N), G)](
        w_packed, scales_t, zeros_adj_t, out, N, K,
        IS_FP16=is_fp16, BLOCK_N=BLOCK_N, num_warps=4,
    )
    return out


def dequantize_w4a16_group128(
    w_packed: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Legacy wrapper przyjmujący scales/zeros w układzie [N, G]."""
    s_t = scales.t().contiguous().float()
    z_adj_t = (zeros.t().contiguous().float() - 16.0 * s_t).to(torch.float16)
    return dequantize_w4a16_g128_packed(w_packed, s_t.to(torch.float16), z_adj_t, out_dtype=out_dtype)


# =====================================================================
# 1A. GEMV M == 1: 1row-2w (qkv, o_proj) i 2row-4w (gate_up, lm_head)
# =====================================================================
@cute.kernel
def _w4a16_gemv_g128_kernel(
    x: cute.Tensor,            # [K]           fp16/bf16
    w_q: cute.Tensor,          # [N, K // 2]   uint8
    scales_t: cute.Tensor,     # [K // 128, N] fp16
    zeros_adj_t: cute.Tensor,  # [K // 128, N] fp16 (z - 16*s)
    bias: cute.Tensor,         # [N]           fp16/bf16
    out: cute.Tensor,          # [N]           fp16/bf16
    has_bias: Constexpr[bool],
    warps_per_block: Constexpr[int],
    rows_per_warp: Constexpr[int],
    is_fp16: Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    N = w_q.shape[0]
    rows_per_block = warps_per_block * rows_per_warp
    num_chunks = w_q.shape[1] // VEC_PACKED  # K // 16

    warp_id = tidx // 32
    lane_id = tidx % 32
    row0 = bidx * rows_per_block + warp_id * rows_per_warp
    row1 = row0 + 1

    if row0 < N:
        w_row0 = w_q[row0, None]
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)

        if cutlass.const_expr(rows_per_warp == 1):
            gw_chunk = lane_id
            while gw_chunk < num_chunks:
                g_idx = gw_chunk // 8
                p0 = cute.local_tile(w_row0, (VEC_PACKED,), (gw_chunk,)).load()
                x_vec = cute.local_tile(x, (VEC_X,), (gw_chunk,)).load().to(Float32)

                xs_a = Float32(0.0)
                xs_b = Float32(0.0)
                for i in cutlass.range_constexpr(8):
                    xs_a = xs_a + x_vec[2 * i]
                    xs_b = xs_b + x_vec[2 * i + 1]
                x_sum = xs_a + xs_b

                g0_a = Float32(0.0)
                g0_b = Float32(0.0)
                for i in cutlass.range_constexpr(8):
                    b = Int32(p0[i])
                    g0_a = g0_a + x_vec[2 * i] * Float32(b & 15)
                    g0_b = g0_b + x_vec[2 * i + 1] * Float32((b >> 4) & 15)

                s0 = Float32(scales_t[g_idx, row0])
                z0 = Float32(zeros_adj_t[g_idx, row0]) + Float32(16.0) * s0
                acc0 = acc0 + (g0_a + g0_b) * s0 + x_sum * z0
                gw_chunk = gw_chunk + 32

            for offset in cutlass.range_constexpr(5):
                shift = 16 >> offset
                acc0 = acc0 + cute.arch.shuffle_sync_bfly(acc0, shift)

            if lane_id == 0:
                res0 = acc0
                if cutlass.const_expr(has_bias):
                    res0 = res0 + Float32(bias[row0])
                if cutlass.const_expr(is_fp16):
                    out[row0] = Float16(res0)
                else:
                    out[row0] = BFloat16(res0)
        else:
            has_row1 = row1 < N
            gw_chunk = lane_id
            while gw_chunk < num_chunks:
                g_idx = gw_chunk // 8
                p0 = cute.local_tile(w_row0, (VEC_PACKED,), (gw_chunk,)).load()
                x_vec = cute.local_tile(x, (VEC_X,), (gw_chunk,)).load().to(Float32)

                xs_a = Float32(0.0)
                xs_b = Float32(0.0)
                for i in cutlass.range_constexpr(8):
                    xs_a = xs_a + x_vec[2 * i]
                    xs_b = xs_b + x_vec[2 * i + 1]
                x_sum = xs_a + xs_b

                g0_a = Float32(0.0)
                g0_b = Float32(0.0)
                for i in cutlass.range_constexpr(8):
                    b = Int32(p0[i])
                    g0_a = g0_a + x_vec[2 * i] * Float32(b & 15)
                    g0_b = g0_b + x_vec[2 * i + 1] * Float32((b >> 4) & 15)

                s0 = Float32(scales_t[g_idx, row0])
                z0 = Float32(zeros_adj_t[g_idx, row0]) + Float32(16.0) * s0
                acc0 = acc0 + (g0_a + g0_b) * s0 + x_sum * z0

                if has_row1:
                    w_row1 = w_q[row1, None]
                    p1 = cute.local_tile(w_row1, (VEC_PACKED,), (gw_chunk,)).load()
                    g1_a = Float32(0.0)
                    g1_b = Float32(0.0)
                    for i in cutlass.range_constexpr(8):
                        b = Int32(p1[i])
                        g1_a = g1_a + x_vec[2 * i] * Float32(b & 15)
                        g1_b = g1_b + x_vec[2 * i + 1] * Float32((b >> 4) & 15)
                    s1 = Float32(scales_t[g_idx, row1])
                    z1 = Float32(zeros_adj_t[g_idx, row1]) + Float32(16.0) * s1
                    acc1 = acc1 + (g1_a + g1_b) * s1 + x_sum * z1

                gw_chunk = gw_chunk + 32

            for offset in cutlass.range_constexpr(5):
                shift = 16 >> offset
                acc0 = acc0 + cute.arch.shuffle_sync_bfly(acc0, shift)
                if has_row1:
                    acc1 = acc1 + cute.arch.shuffle_sync_bfly(acc1, shift)

            if lane_id == 0:
                res0 = acc0
                if cutlass.const_expr(has_bias):
                    res0 = res0 + Float32(bias[row0])
                if cutlass.const_expr(is_fp16):
                    out[row0] = Float16(res0)
                else:
                    out[row0] = BFloat16(res0)
                if has_row1:
                    res1 = acc1
                    if cutlass.const_expr(has_bias):
                        res1 = res1 + Float32(bias[row1])
                    if cutlass.const_expr(is_fp16):
                        out[row1] = Float16(res1)
                    else:
                        out[row1] = BFloat16(res1)


@cute.jit
def _launch_w4a16_gemv(
    x: cute.Tensor, w_q: cute.Tensor, scales_t: cute.Tensor, zeros_adj_t: cute.Tensor,
    bias: cute.Tensor, out: cute.Tensor, stream,
    has_bias: Constexpr[bool],
    warps_per_block: Constexpr[int],
    rows_per_warp: Constexpr[int],
    is_fp16: Constexpr[bool],
):
    rows_per_block = warps_per_block * rows_per_warp
    threads_per_block = warps_per_block * 32
    grid_x = (w_q.shape[0] + rows_per_block - 1) // rows_per_block
    _w4a16_gemv_g128_kernel(
        x, w_q, scales_t, zeros_adj_t, bias, out, has_bias, warps_per_block, rows_per_warp, is_fp16
    ).launch(
        grid=(grid_x, 1, 1), block=(threads_per_block, 1, 1), stream=stream
    )


# =====================================================================
# 1B. GEMV M == 1 Multi-Warp-Per-Row (4 warpy / wiersz -> down_proj)
# =====================================================================
@cute.kernel
def _w4a16_gemv_4wpr_kernel(
    x: cute.Tensor,            # [K]           fp16/bf16
    w_q: cute.Tensor,          # [N, K // 2]   uint8
    scales_t: cute.Tensor,     # [K // 128, N] fp16
    zeros_adj_t: cute.Tensor,  # [K // 128, N] fp16
    bias: cute.Tensor,         # [N]           fp16/bf16
    out: cute.Tensor,          # [N]           fp16/bf16
    has_bias: Constexpr[bool],
    is_fp16: Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    N = w_q.shape[0]
    num_chunks = w_q.shape[1] // VEC_PACKED
    warp_id = tidx // 32
    lane_id = tidx % 32
    row = bidx

    smem = cute_mem.SmemAllocator()
    s_acc = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)

    acc = Float32(0.0)
    if row < N:
        w_row = w_q[row, None]
        gw_chunk = tidx
        while gw_chunk < num_chunks:
            g_idx = gw_chunk // 8
            p = cute.local_tile(w_row, (VEC_PACKED,), (gw_chunk,)).load()
            x_vec = cute.local_tile(x, (VEC_X,), (gw_chunk,)).load().to(Float32)

            xs_a = Float32(0.0)
            xs_b = Float32(0.0)
            for i in cutlass.range_constexpr(8):
                xs_a = xs_a + x_vec[2 * i]
                xs_b = xs_b + x_vec[2 * i + 1]
            x_sum = xs_a + xs_b

            g0 = Float32(0.0)
            g1 = Float32(0.0)
            for i in cutlass.range_constexpr(8):
                b = Int32(p[i])
                g0 = g0 + x_vec[2 * i] * Float32(b & 15)
                g1 = g1 + x_vec[2 * i + 1] * Float32((b >> 4) & 15)

            s_v = Float32(scales_t[g_idx, row])
            z_v = Float32(zeros_adj_t[g_idx, row]) + Float32(16.0) * s_v
            acc = acc + (g0 + g1) * s_v + x_sum * z_v
            gw_chunk = gw_chunk + 128

        for offset in cutlass.range_constexpr(5):
            shift = 16 >> offset
            acc = acc + cute.arch.shuffle_sync_bfly(acc, shift)

    if lane_id == 0:
        s_acc[warp_id] = acc
    cute.arch.sync_threads()

    if tidx == 0:
        if row < N:
            total = s_acc[0] + s_acc[1] + s_acc[2] + s_acc[3]
            if cutlass.const_expr(has_bias):
                total = total + Float32(bias[row])
            if cutlass.const_expr(is_fp16):
                out[row] = Float16(total)
            else:
                out[row] = BFloat16(total)


@cute.jit
def _launch_w4a16_gemv_4wpr(
    x: cute.Tensor, w_q: cute.Tensor, scales_t: cute.Tensor, zeros_adj_t: cute.Tensor,
    bias: cute.Tensor, out: cute.Tensor, stream,
    has_bias: Constexpr[bool], is_fp16: Constexpr[bool],
):
    _w4a16_gemv_4wpr_kernel(x, w_q, scales_t, zeros_adj_t, bias, out, has_bias, is_fp16).launch(
        grid=(w_q.shape[0], 1, 1), block=(128, 1, 1), smem=64, stream=stream
    )


def _make_gemv_fake_args(is_fp16: bool):
    n = cute.sym_int()
    k = cute.sym_int(divisibility=GROUP_SIZE)
    k_half = cute.sym_int(divisibility=GROUP_SIZE // 2)
    k_groups = cute.sym_int()
    act_ty = Float16 if is_fp16 else BFloat16
    f_x = cute.runtime.make_fake_compact_tensor(act_ty, (k,), assumed_align=16)
    f_w = cute.runtime.make_fake_compact_tensor(Uint8, (n, k_half), stride_order=(1, 0), assumed_align=16)
    f_st = cute.runtime.make_fake_compact_tensor(Float16, (k_groups, n), stride_order=(1, 0), assumed_align=2)
    f_zt = cute.runtime.make_fake_compact_tensor(Float16, (k_groups, n), stride_order=(1, 0), assumed_align=2)
    f_b = cute.runtime.make_fake_compact_tensor(act_ty, (n,), assumed_align=16)
    f_o = cute.runtime.make_fake_compact_tensor(act_ty, (n,), assumed_align=16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return f_x, f_w, f_st, f_zt, f_b, f_o, stream


@lru_cache(maxsize=16)
def _compile_w4a16_gemv_variant(has_bias: bool, warps_per_block: int, rows_per_warp: int, is_fp16: bool = False):
    f_x, f_w, f_st, f_zt, f_b, f_o, stream = _make_gemv_fake_args(is_fp16)
    return cute.compile(
        _launch_w4a16_gemv, f_x, f_w, f_st, f_zt, f_b, f_o, stream,
        has_bias, warps_per_block, rows_per_warp, is_fp16, options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=8)
def _compile_w4a16_gemv_4wpr(has_bias: bool, is_fp16: bool = False):
    f_x, f_w, f_st, f_zt, f_b, f_o, stream = _make_gemv_fake_args(is_fp16)
    return cute.compile(
        _launch_w4a16_gemv_4wpr, f_x, f_w, f_st, f_zt, f_b, f_o, stream,
        has_bias, is_fp16, options="--enable-tvm-ffi",
    )


def _compile_w4a16_gemv(has_bias: bool, is_fp16: bool = False):
    """Pre-kompiluje wszystkie 3 ścieżki M==1 dla zadanego typu aktywacji."""
    _compile_w4a16_gemv_variant(has_bias, 2, 1, is_fp16)
    _compile_w4a16_gemv_4wpr(has_bias, is_fp16)
    return _compile_w4a16_gemv_variant(has_bias, 4, 2, is_fp16)


def _dispatch_gemv_fast(
    x_1d: torch.Tensor, w_q: torch.Tensor, scales_t: torch.Tensor, zeros_adj_t: torch.Tensor,
    bias: torch.Tensor | None, out_1d: torch.Tensor,
):
    N = w_q.shape[0]
    K = w_q.shape[1] * 2
    has_bias = bias is not None
    is_fp16 = x_1d.dtype == torch.float16
    b_arg = bias if has_bias else out_1d
    if N > GEMV_SMALL_N_THRESHOLD:
        fn = _compile_w4a16_gemv_variant(has_bias, 4, 2, is_fp16)
    elif K >= GEMV_LONG_K_THRESHOLD:
        fn = _compile_w4a16_gemv_4wpr(has_bias, is_fp16)
    else:
        fn = _compile_w4a16_gemv_variant(has_bias, 2, 1, is_fp16)
    fn(x_1d, w_q, scales_t, zeros_adj_t, b_arg, out_1d)


# =====================================================================
# 2. Small-M GEMM dla 2 <= M <= 8 w CuTe DSL (używane dla M = 2, 3)
# =====================================================================
@cute.kernel
def _w4a16_small_m_g128_kernel(
    x: cute.Tensor, w_q: cute.Tensor, scales_t: cute.Tensor, zeros_adj_t: cute.Tensor,
    bias: cute.Tensor, out: cute.Tensor,
    m_val: Constexpr[int], has_bias: Constexpr[bool], is_fp16: Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    N = w_q.shape[0]
    num_chunks = w_q.shape[1] // VEC_PACKED
    row = bidx * SMALL_M_WARPS + (tidx // 32)
    lane_id = tidx % 32

    if row < N:
        w_row = w_q[row, None]
        acc0 = Float32(0.0); acc1 = Float32(0.0); acc2 = Float32(0.0); acc3 = Float32(0.0)
        acc4 = Float32(0.0); acc5 = Float32(0.0); acc6 = Float32(0.0); acc7 = Float32(0.0)

        gw_chunk = lane_id
        while gw_chunk < num_chunks:
            group_idx = gw_chunk // 8
            p = cute.local_tile(w_row, (VEC_PACKED,), (gw_chunk,)).load()
            s_val = Float32(scales_t[group_idx, row])
            z_val = Float32(zeros_adj_t[group_idx, row]) + Float32(16.0) * s_val

            b0 = Int32(p[0]); w00 = Float32(b0 & 15) * s_val + z_val; w01 = Float32((b0 >> 4) & 15) * s_val + z_val
            b1 = Int32(p[1]); w02 = Float32(b1 & 15) * s_val + z_val; w03 = Float32((b1 >> 4) & 15) * s_val + z_val
            b2 = Int32(p[2]); w04 = Float32(b2 & 15) * s_val + z_val; w05 = Float32((b2 >> 4) & 15) * s_val + z_val
            b3 = Int32(p[3]); w06 = Float32(b3 & 15) * s_val + z_val; w07 = Float32((b3 >> 4) & 15) * s_val + z_val
            b4 = Int32(p[4]); w08 = Float32(b4 & 15) * s_val + z_val; w09 = Float32((b4 >> 4) & 15) * s_val + z_val
            b5 = Int32(p[5]); w10 = Float32(b5 & 15) * s_val + z_val; w11 = Float32((b5 >> 4) & 15) * s_val + z_val
            b6 = Int32(p[6]); w12 = Float32(b6 & 15) * s_val + z_val; w13 = Float32((b6 >> 4) & 15) * s_val + z_val
            b7 = Int32(p[7]); w14 = Float32(b7 & 15) * s_val + z_val; w15 = Float32((b7 >> 4) & 15) * s_val + z_val

            x0 = cute.local_tile(x[0, None], (VEC_X,), (gw_chunk,)).load().to(Float32)
            acc0 = acc0 + (x0[0]*w00+x0[1]*w01+x0[2]*w02+x0[3]*w03) + (x0[4]*w04+x0[5]*w05+x0[6]*w06+x0[7]*w07) + (x0[8]*w08+x0[9]*w09+x0[10]*w10+x0[11]*w11) + (x0[12]*w12+x0[13]*w13+x0[14]*w14+x0[15]*w15)
            if cutlass.const_expr(m_val > 1):
                x1 = cute.local_tile(x[1, None], (VEC_X,), (gw_chunk,)).load().to(Float32)
                acc1 = acc1 + (x1[0]*w00+x1[1]*w01+x1[2]*w02+x1[3]*w03) + (x1[4]*w04+x1[5]*w05+x1[6]*w06+x1[7]*w07) + (x1[8]*w08+x1[9]*w09+x1[10]*w10+x1[11]*w11) + (x1[12]*w12+x1[13]*w13+x1[14]*w14+x1[15]*w15)
            if cutlass.const_expr(m_val > 2):
                x2 = cute.local_tile(x[2, None], (VEC_X,), (gw_chunk,)).load().to(Float32)
                acc2 = acc2 + (x2[0]*w00+x2[1]*w01+x2[2]*w02+x2[3]*w03) + (x2[4]*w04+x2[5]*w05+x2[6]*w06+x2[7]*w07) + (x2[8]*w08+x2[9]*w09+x2[10]*w10+x2[11]*w11) + (x2[12]*w12+x2[13]*w13+x2[14]*w14+x2[15]*w15)
            if cutlass.const_expr(m_val > 3):
                x3 = cute.local_tile(x[3, None], (VEC_X,), (gw_chunk,)).load().to(Float32)
                acc3 = acc3 + (x3[0]*w00+x3[1]*w01+x3[2]*w02+x3[3]*w03) + (x3[4]*w04+x3[5]*w05+x3[6]*w06+x3[7]*w07) + (x3[8]*w08+x3[9]*w09+x3[10]*w10+x3[11]*w11) + (x3[12]*w12+x3[13]*w13+x3[14]*w14+x3[15]*w15)
            if cutlass.const_expr(m_val > 4):
                x4 = cute.local_tile(x[4, None], (VEC_X,), (gw_chunk,)).load().to(Float32)
                acc4 = acc4 + (x4[0]*w00+x4[1]*w01+x4[2]*w02+x4[3]*w03) + (x4[4]*w04+x4[5]*w05+x4[6]*w06+x4[7]*w07) + (x4[8]*w08+x4[9]*w09+x4[10]*w10+x4[11]*w11) + (x4[12]*w12+x4[13]*w13+x4[14]*w14+x4[15]*w15)
            if cutlass.const_expr(m_val > 5):
                x5 = cute.local_tile(x[5, None], (VEC_X,), (gw_chunk,)).load().to(Float32)
                acc5 = acc5 + (x5[0]*w00+x5[1]*w01+x5[2]*w02+x5[3]*w03) + (x5[4]*w04+x5[5]*w05+x5[6]*w06+x5[7]*w07) + (x5[8]*w08+x5[9]*w09+x5[10]*w10+x5[11]*w11) + (x5[12]*w12+x5[13]*w13+x5[14]*w14+x5[15]*w15)
            if cutlass.const_expr(m_val > 6):
                x6 = cute.local_tile(x[6, None], (VEC_X,), (gw_chunk,)).load().to(Float32)
                acc6 = acc6 + (x6[0]*w00+x6[1]*w01+x6[2]*w02+x6[3]*w03) + (x6[4]*w04+x6[5]*w05+x6[6]*w06+x6[7]*w07) + (x6[8]*w08+x6[9]*w09+x6[10]*w10+x6[11]*w11) + (x6[12]*w12+x6[13]*w13+x6[14]*w14+x6[15]*w15)
            if cutlass.const_expr(m_val > 7):
                x7 = cute.local_tile(x[7, None], (VEC_X,), (gw_chunk,)).load().to(Float32)
                acc7 = acc7 + (x7[0]*w00+x7[1]*w01+x7[2]*w02+x7[3]*w03) + (x7[4]*w04+x7[5]*w05+x7[6]*w06+x7[7]*w07) + (x7[8]*w08+x7[9]*w09+x7[10]*w10+x7[11]*w11) + (x7[12]*w12+x7[13]*w13+x7[14]*w14+x7[15]*w15)
            gw_chunk = gw_chunk + 32

        for offset in cutlass.range_constexpr(5):
            shift = 16 >> offset
            acc0 = acc0 + cute.arch.shuffle_sync_bfly(acc0, shift)
            if cutlass.const_expr(m_val > 1): acc1 = acc1 + cute.arch.shuffle_sync_bfly(acc1, shift)
            if cutlass.const_expr(m_val > 2): acc2 = acc2 + cute.arch.shuffle_sync_bfly(acc2, shift)
            if cutlass.const_expr(m_val > 3): acc3 = acc3 + cute.arch.shuffle_sync_bfly(acc3, shift)
            if cutlass.const_expr(m_val > 4): acc4 = acc4 + cute.arch.shuffle_sync_bfly(acc4, shift)
            if cutlass.const_expr(m_val > 5): acc5 = acc5 + cute.arch.shuffle_sync_bfly(acc5, shift)
            if cutlass.const_expr(m_val > 6): acc6 = acc6 + cute.arch.shuffle_sync_bfly(acc6, shift)
            if cutlass.const_expr(m_val > 7): acc7 = acc7 + cute.arch.shuffle_sync_bfly(acc7, shift)

        if lane_id == 0:
            b_val = Float32(0.0)
            if cutlass.const_expr(has_bias):
                b_val = Float32(bias[row])
            if cutlass.const_expr(is_fp16):
                out[0, row] = Float16(acc0 + b_val)
                if cutlass.const_expr(m_val > 1): out[1, row] = Float16(acc1 + b_val)
                if cutlass.const_expr(m_val > 2): out[2, row] = Float16(acc2 + b_val)
                if cutlass.const_expr(m_val > 3): out[3, row] = Float16(acc3 + b_val)
                if cutlass.const_expr(m_val > 4): out[4, row] = Float16(acc4 + b_val)
                if cutlass.const_expr(m_val > 5): out[5, row] = Float16(acc5 + b_val)
                if cutlass.const_expr(m_val > 6): out[6, row] = Float16(acc6 + b_val)
                if cutlass.const_expr(m_val > 7): out[7, row] = Float16(acc7 + b_val)
            else:
                out[0, row] = BFloat16(acc0 + b_val)
                if cutlass.const_expr(m_val > 1): out[1, row] = BFloat16(acc1 + b_val)
                if cutlass.const_expr(m_val > 2): out[2, row] = BFloat16(acc2 + b_val)
                if cutlass.const_expr(m_val > 3): out[3, row] = BFloat16(acc3 + b_val)
                if cutlass.const_expr(m_val > 4): out[4, row] = BFloat16(acc4 + b_val)
                if cutlass.const_expr(m_val > 5): out[5, row] = BFloat16(acc5 + b_val)
                if cutlass.const_expr(m_val > 6): out[6, row] = BFloat16(acc6 + b_val)
                if cutlass.const_expr(m_val > 7): out[7, row] = BFloat16(acc7 + b_val)


@cute.jit
def _launch_w4a16_small_m(
    x: cute.Tensor, w_q: cute.Tensor, scales_t: cute.Tensor, zeros_adj_t: cute.Tensor,
    bias: cute.Tensor, out: cute.Tensor, stream,
    m_val: Constexpr[int], has_bias: Constexpr[bool], is_fp16: Constexpr[bool],
):
    grid_x = (w_q.shape[0] + SMALL_M_WARPS - 1) // SMALL_M_WARPS
    _w4a16_small_m_g128_kernel(x, w_q, scales_t, zeros_adj_t, bias, out, m_val, has_bias, is_fp16).launch(
        grid=(grid_x, 1, 1), block=(SMALL_M_THREADS, 1, 1), stream=stream
    )


@lru_cache(maxsize=32)
def _compile_w4a16_small_m(m_val: int, has_bias: bool, is_fp16: bool = False):
    n = cute.sym_int()
    k = cute.sym_int(divisibility=GROUP_SIZE)
    k_half = cute.sym_int(divisibility=GROUP_SIZE // 2)
    k_groups = cute.sym_int()
    act_ty = Float16 if is_fp16 else BFloat16
    f_x = cute.runtime.make_fake_compact_tensor(act_ty, (m_val, k), stride_order=(1, 0), assumed_align=16)
    f_w = cute.runtime.make_fake_compact_tensor(Uint8, (n, k_half), stride_order=(1, 0), assumed_align=16)
    f_st = cute.runtime.make_fake_compact_tensor(Float16, (k_groups, n), stride_order=(1, 0), assumed_align=2)
    f_zt = cute.runtime.make_fake_compact_tensor(Float16, (k_groups, n), stride_order=(1, 0), assumed_align=2)
    f_b = cute.runtime.make_fake_compact_tensor(act_ty, (n,), assumed_align=16)
    f_o = cute.runtime.make_fake_compact_tensor(act_ty, (m_val, n), stride_order=(1, 0), assumed_align=2)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        _launch_w4a16_small_m, f_x, f_w, f_st, f_zt, f_b, f_o, stream,
        m_val, has_bias, is_fp16, options="--enable-tvm-ffi",
    )


def cutedsl_w4a16_small_m_fast(
    x_2d: torch.Tensor, w_q: torch.Tensor, scales_t: torch.Tensor, zeros_adj_t: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    M, K = x_2d.shape
    assert 2 <= M <= 8 and K % GROUP_SIZE == 0
    is_fp16 = x_2d.dtype == torch.float16
    act_dtype = torch.float16 if is_fp16 else torch.bfloat16
    x_c = x_2d if (x_2d.dtype == act_dtype and x_2d.is_contiguous()) else x_2d.to(act_dtype).contiguous()
    out = torch.empty((M, w_q.shape[0]), device=x_2d.device, dtype=act_dtype)
    if bias is not None:
        b = bias if (bias.dtype == act_dtype and bias.is_contiguous()) else bias.to(act_dtype).contiguous()
        _compile_w4a16_small_m(M, True, is_fp16)(x_c, w_q, scales_t, zeros_adj_t, b, out)
    else:
        _compile_w4a16_small_m(M, False, is_fp16)(x_c, w_q, scales_t, zeros_adj_t, out[0], out)
    return out


# =====================================================================
# 3. Główny CustomOp (1-kopiowy: w_q, scales_t, zeros_adj_t) dla vLLM
# =====================================================================
@torch.library.custom_op("qwen_hybrid::w4a16_linear_fast", mutates_args=())
def _w4a16_linear_fast_op(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    scales_t: torch.Tensor,
    zeros_adj_t: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    M = x_2d.shape[0]
    if M == 0:
        return torch.empty((0, w_q.shape[0]), device=x_2d.device, dtype=x_2d.dtype)
    is_fp16 = x_2d.dtype == torch.float16
    act_dtype = torch.float16 if is_fp16 else torch.bfloat16
    b = None
    if bias is not None:
        b = bias if (bias.dtype == act_dtype and bias.is_contiguous()) else bias.to(act_dtype).contiguous()

    if M == 1:
        x_1d = x_2d.reshape(-1)
        if x_1d.dtype != act_dtype or not x_1d.is_contiguous():
            x_1d = x_1d.to(act_dtype).contiguous()
        out_1d = torch.empty((w_q.shape[0],), device=x_2d.device, dtype=act_dtype)
        _dispatch_gemv_fast(x_1d, w_q, scales_t, zeros_adj_t, b, out_1d)
        return out_1d.unsqueeze(0)
    if M <= 8:
        return cutedsl_w4a16_small_m_fast(x_2d, w_q, scales_t, zeros_adj_t, b)
    if M <= 256:
        return triton_w4a16_tc_gemm_fast(x_2d, w_q, scales_t, zeros_adj_t, b, precomputed_zadj=True)
    w_deq = dequantize_w4a16_g128_packed(w_q, scales_t, zeros_adj_t, out_dtype=act_dtype)
    x_c = x_2d if x_2d.dtype == act_dtype else x_2d.to(act_dtype)
    return torch.nn.functional.linear(x_c, w_deq, b)


@_w4a16_linear_fast_op.register_fake
def _(x_2d, w_q, scales_t, zeros_adj_t, bias=None):
    return torch.empty((x_2d.shape[0], w_q.shape[0]), device=x_2d.device, dtype=x_2d.dtype)


def cutedsl_w4a16_linear_fast(
    x: torch.Tensor,
    w_q: torch.Tensor,
    scales_t: torch.Tensor,
    zeros_adj_t: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    out = _w4a16_linear_fast_op(x_2d, w_q, scales_t, zeros_adj_t, bias)
    return out.view(*orig_shape[:-1], w_q.shape[0])


# =====================================================================
# 4. Wrapper wstecznej kompatybilności dla starszych skryptów
# =====================================================================
def cutedsl_w4a16_linear(
    x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
    bias: torch.Tensor | None = None, scales_t: torch.Tensor | None = None, zeros_t: torch.Tensor | None = None,
) -> torch.Tensor:
    st = (scales_t if scales_t is not None else scales.t().contiguous()).float()
    zt = (zeros_t if zeros_t is not None else zeros.t().contiguous()).float()
    z_adj_t = (zt - 16.0 * st).to(torch.float16)
    return cutedsl_w4a16_linear_fast(x, w_q, st.to(torch.float16), z_adj_t, bias)


def cutedsl_w4a16_gemv(
    x: torch.Tensor, w_q: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    return cutedsl_w4a16_linear(x.reshape(1, -1), w_q, scales, zeros, bias)
