from functools import lru_cache
import torch
import triton
import triton.language as tl
import cutlass
import cutlass.cute as cute
import cutlass.memory as cute_mem
from cutlass import BFloat16, Constexpr, Float16, Float32, Int32

from cutedsl_ops.w4a16_tc_gemm import _splitk_reduce_epilogue_kernel

GROUP_SIZE = 128

# Prealokowany bufor SPLIT_K per device (stały adres w CUDA Graphs, 0 alokacji w locie)
_PARTIALS_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_partials_buf(device: torch.device, sk: int, m: int, n: int) -> torch.Tensor:
    needed = sk * m * n
    buf = _PARTIALS_CACHE.get(device)
    if buf is None or buf.numel() < needed:
        cap = max(needed, 6 * 64 * 16384)
        buf = torch.empty((cap,), device=device, dtype=torch.float32)
        _PARTIALS_CACHE[device] = buf
    return buf[:needed].view(sk, m, n)


# =====================================================================
# 0. Dekwantyzacja PTX (bit-exact z (16+q)*s + z_adj): 5 instrukcji / half2
# =====================================================================
@triton.jit
def _dequant_lo_ptx(p_u8, s_f16, z_f16):
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 p32, t, a;
            cvt.u32.u16 p32, $1;
            prmt.b32 t, p32, 0, 0x4140;
            shl.b32 a, t, 6;
            lop3.b32 a, a, 0x03C003C0, 0x4C004C00, 0xEA;
            fma.rn.f16x2 $0, a, $2, $3;
        }
        """,
        constraints="=r,h,r,r",
        args=[p_u8, s_f16, z_f16],
        dtype=tl.float16,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _dequant_hi_ptx(p_u8, s_f16, z_f16):
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 p32, t, a;
            cvt.u32.u16 p32, $1;
            prmt.b32 t, p32, 0, 0x4140;
            shl.b32 a, t, 2;
            lop3.b32 a, a, 0x03C003C0, 0x4C004C00, 0xEA;
            fma.rn.f16x2 $0, a, $2, $3;
        }
        """,
        constraints="=r,h,r,r",
        args=[p_u8, s_f16, z_f16],
        dtype=tl.float16,
        is_pure=True,
        pack=2,
    )


# =====================================================================
# 1. Repacking AutoAWQ [K, N//8] int32 -> W_nt2 [K//2, N] uint8 (ZERO tl.trans)
# =====================================================================
@triton.jit
def _repack_awq_to_nt2_kernel(
    QW_ptr,   # [K, N // 8] int32
    Out_ptr,  # [K // 2, N] uint8  (lo = k[0..63], hi = k[64..127] w grupie 128)
    N_pack,
    BLOCK_NP: tl.constexpr,
):
    pid_g = tl.program_id(0)
    pid_np = tl.program_id(1)

    r_offs = tl.arange(0, 64)
    np_offs = pid_np * BLOCK_NP + tl.arange(0, BLOCK_NP)
    mask_np = np_offs < N_pack

    w_lo = tl.load(
        QW_ptr + (pid_g * 128 + r_offs[:, None]) * N_pack + np_offs[None, :],
        mask=mask_np[None, :], other=0,
    )
    w_hi = tl.load(
        QW_ptr + (pid_g * 128 + 64 + r_offs[:, None]) * N_pack + np_offs[None, :],
        mask=mask_np[None, :], other=0,
    )

    c = tl.arange(0, 8)
    shifts = ((c // 2) * 4 + (c % 2) * 16).to(tl.int32)

    q_lo = ((w_lo[:, :, None] >> shifts[None, None, :]) & 0xF).to(tl.uint8)
    q_hi = ((w_hi[:, :, None] >> shifts[None, None, :]) & 0xF).to(tl.uint8)
    packed = tl.reshape(q_lo | (q_hi << 4), (64, BLOCK_NP * 8))

    N = N_pack * 8
    n_offs = pid_np * (BLOCK_NP * 8) + tl.arange(0, BLOCK_NP * 8)
    tl.store(
        Out_ptr + (pid_g * 64 + r_offs[:, None]) * N + n_offs[None, :],
        packed,
        mask=n_offs[None, :] < N,
    )


@triton.jit
def _repack_awq_scales_zeros_nt2_kernel(
    QZ_ptr,   # [G, N // 8] int32
    SC_ptr,   # [G, N] fp16/bf16
    ST_ptr,   # [G, N] fp16
    ZAT_ptr,  # [G, N] fp16 (zeros_adj = -(qz + 16) * sc)
    N_pack,
    BLOCK_NP: tl.constexpr,
):
    pid_g = tl.program_id(0)
    pid_np = tl.program_id(1)
    np_offs = pid_np * BLOCK_NP + tl.arange(0, BLOCK_NP)
    mask_np = np_offs < N_pack

    qz_w = tl.load(QZ_ptr + pid_g * N_pack + np_offs, mask=mask_np, other=0)
    c = tl.arange(0, 8)
    shifts = ((c // 2) * 4 + (c % 2) * 16).to(tl.int32)
    qz = tl.reshape(((qz_w[:, None] >> shifts[None, :]) & 0xF).to(tl.float32), (BLOCK_NP * 8,))

    N = N_pack * 8
    n_offs = pid_np * (BLOCK_NP * 8) + tl.arange(0, BLOCK_NP * 8)
    mask_n = n_offs < N
    sc = tl.load(SC_ptr + pid_g * N + n_offs, mask=mask_n, other=0.0).to(tl.float32)
    z_adj = -(qz + 16.0) * sc

    tl.store(ST_ptr + pid_g * N + n_offs, sc.to(tl.float16), mask=mask_n)
    tl.store(ZAT_ptr + pid_g * N + n_offs, z_adj.to(tl.float16), mask=mask_n)


def repack_awq_to_nt2(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sfuzowana, beztranspozycyjna konwersja AutoAWQ -> 1-kopiowy format NT2:
    (w_nt2 [K//2, N] uint8, scales_t [G, N] fp16, zeros_adj_t [G, N] fp16).
    """
    K, n_pack = qweight.shape
    G, z_pack = qzeros.shape
    N = n_pack * 8
    assert z_pack == n_pack and scales.shape == (G, N)
    assert K % GROUP_SIZE == 0 and K // GROUP_SIZE == G

    qw_c = qweight.contiguous()
    qz_c = qzeros.contiguous()
    sc_c = scales.contiguous()

    w_nt2 = torch.empty((K // 2, N), device=qweight.device, dtype=torch.uint8)
    BLOCK_NP = 16
    _repack_awq_to_nt2_kernel[(G, triton.cdiv(n_pack, BLOCK_NP))](
        qw_c, w_nt2, n_pack, BLOCK_NP=BLOCK_NP, num_warps=4,
    )

    scales_t = torch.empty((G, N), device=qweight.device, dtype=torch.float16)
    zeros_adj_t = torch.empty((G, N), device=qweight.device, dtype=torch.float16)
    SZ_NP = 32
    _repack_awq_scales_zeros_nt2_kernel[(G, triton.cdiv(n_pack, SZ_NP))](
        qz_c, sc_c, scales_t, zeros_adj_t, n_pack, BLOCK_NP=SZ_NP, num_warps=4,
    )
    return w_nt2, scales_t, zeros_adj_t


def quantize_w4a16_g128_nt2(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Kwantyzacja RTN INT4 (g=128) bezpośrednio do układu NT2 [K//2, N]."""
    N, K = weight.shape
    assert K % GROUP_SIZE == 0
    G = K // GROUP_SIZE
    w_g = weight.float().reshape(N, G, GROUP_SIZE)
    w_min = w_g.amin(dim=-1)
    w_max = w_g.amax(dim=-1)
    scales = ((w_max - w_min) / 15.0).clamp(min=1e-7)
    q = torch.round((w_g - w_min.unsqueeze(-1)) / scales.unsqueeze(-1)).clamp(0, 15).to(torch.uint8)
    q2 = q.reshape(N, G, 2, 64)
    w_nt2 = (q2[:, :, 0, :] | (q2[:, :, 1, :] << 4)).reshape(N, K // 2).t().contiguous()
    zeros_adj = w_min - 16.0 * scales
    return w_nt2, scales.t().contiguous().to(torch.float16), zeros_adj.t().contiguous().to(torch.float16)


# =====================================================================
# 2. CuTe DSL NT2 Split-K GEMV (M == 1, N <= 4608: qkv, o_proj, down_proj)
#    Widok int32 na ten sam W_nt2 (0 extra VRAM), 8 N-lanes (32B sektor) x 4 K-lanes x 4 warpy
# =====================================================================
_LOCKS_BUF: dict[torch.device, torch.Tensor] = {}


def _get_locks_buf(device: torch.device, num_blocks: int) -> torch.Tensor:
    need = max(1024, num_blocks)
    buf = _LOCKS_BUF.get(device)
    if buf is None or buf.numel() < need:
        buf = torch.zeros((need,), device=device, dtype=torch.int32)
        _LOCKS_BUF[device] = buf
    return buf


@cute.kernel
def _w4a16_nt2_cute_m1_sk_kernel(
    x: cute.Tensor,
    w_u32: cute.Tensor,
    scales_t: cute.Tensor,
    zeros_adj_t: cute.Tensor,
    bias: cute.Tensor,
    out: cute.Tensor,
    partials: cute.Tensor,
    locks: cute.Tensor,
    split_k: Constexpr[int],
    has_bias: Constexpr[bool],
    is_fp16: Constexpr[bool],
    bn: Constexpr[int],
    num_warps: Constexpr[int],
    fused_reduce: Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    # bn=128: 32 watki x 4B = 128B pelna linia cache (0 intra-warp shuffle)
    # bn=64 : 16 watkow x 4B = 64B x 2 po K (1 butterfly shuffle)
    if cutlass.const_expr(bn == 128):
        n_lane = tidx % 32
        k_in_warp = Int32(0)
        col_u = bidx * 32 + n_lane
        r_start = Int32(0)
        r_limit = Int32(64)
    else:
        n_lane = tidx % 16
        k_in_warp = (tidx % 32) // 16
        col_u = bidx * 16 + n_lane
        r_start = k_in_warp * 32
        r_limit = Int32(32)

    warp_id = tidx // 32
    col0 = col_u * 4
    N_u32 = w_u32.shape[1]
    num_groups = w_u32.shape[0] // 64

    groups_per_split = (num_groups + split_k - 1) // split_k
    g_start = bidy * groups_per_split
    g_end = g_start + groups_per_split
    if g_end > num_groups:
        g_end = num_groups

    smem = cute_mem.SmemAllocator()
    s_acc = smem.allocate_tensor(Float32, cute.make_layout((num_warps, bn)), byte_alignment=16)
    if cutlass.const_expr(split_k > 1 and fused_reduce):
        s_flag = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

    a0 = Float32(0.0); a1 = Float32(0.0); a2 = Float32(0.0); a3 = Float32(0.0)
    if col_u < N_u32:
        g = g_start + warp_id
        while g < g_end:
            g0 = Float32(0.0); g1 = Float32(0.0); g2 = Float32(0.0); g3 = Float32(0.0)
            xs = Float32(0.0)
            w_base = g * 64 + r_start
            x_base = g * 128 + r_start

            rb = Int32(0)
            while rb < r_limit:
                u0 = w_u32[w_base + rb + 0, col_u]
                u1 = w_u32[w_base + rb + 1, col_u]
                u2 = w_u32[w_base + rb + 2, col_u]
                u3 = w_u32[w_base + rb + 3, col_u]

                xl0 = Float32(x[0, x_base + rb + 0]); xh0 = Float32(x[0, x_base + 64 + rb + 0])
                xl1 = Float32(x[0, x_base + rb + 1]); xh1 = Float32(x[0, x_base + 64 + rb + 1])
                xl2 = Float32(x[0, x_base + rb + 2]); xh2 = Float32(x[0, x_base + 64 + rb + 2])
                xl3 = Float32(x[0, x_base + rb + 3]); xh3 = Float32(x[0, x_base + 64 + rb + 3])
                xs = xs + xl0 + xh0 + xl1 + xh1 + xl2 + xh2 + xl3 + xh3

                g0 = g0 + xl0 * Float32(u0 & 15) + xh0 * Float32((u0 >> 4) & 15)
                g1 = g1 + xl0 * Float32((u0 >> 8) & 15) + xh0 * Float32((u0 >> 12) & 15)
                g2 = g2 + xl0 * Float32((u0 >> 16) & 15) + xh0 * Float32((u0 >> 20) & 15)
                g3 = g3 + xl0 * Float32((u0 >> 24) & 15) + xh0 * Float32((u0 >> 28) & 15)

                g0 = g0 + xl1 * Float32(u1 & 15) + xh1 * Float32((u1 >> 4) & 15)
                g1 = g1 + xl1 * Float32((u1 >> 8) & 15) + xh1 * Float32((u1 >> 12) & 15)
                g2 = g2 + xl1 * Float32((u1 >> 16) & 15) + xh1 * Float32((u1 >> 20) & 15)
                g3 = g3 + xl1 * Float32((u1 >> 24) & 15) + xh1 * Float32((u1 >> 28) & 15)

                g0 = g0 + xl2 * Float32(u2 & 15) + xh2 * Float32((u2 >> 4) & 15)
                g1 = g1 + xl2 * Float32((u2 >> 8) & 15) + xh2 * Float32((u2 >> 12) & 15)
                g2 = g2 + xl2 * Float32((u2 >> 16) & 15) + xh2 * Float32((u2 >> 20) & 15)
                g3 = g3 + xl2 * Float32((u2 >> 24) & 15) + xh2 * Float32((u2 >> 28) & 15)

                g0 = g0 + xl3 * Float32(u3 & 15) + xh3 * Float32((u3 >> 4) & 15)
                g1 = g1 + xl3 * Float32((u3 >> 8) & 15) + xh3 * Float32((u3 >> 12) & 15)
                g2 = g2 + xl3 * Float32((u3 >> 16) & 15) + xh3 * Float32((u3 >> 20) & 15)
                g3 = g3 + xl3 * Float32((u3 >> 24) & 15) + xh3 * Float32((u3 >> 28) & 15)
                rb = rb + 4

            s_vec = cute.local_tile(scales_t[g, None], (4,), (col_u,)).load().to(Float32)
            za_vec = cute.local_tile(zeros_adj_t[g, None], (4,), (col_u,)).load().to(Float32)
            a0 = a0 + g0 * s_vec[0] + xs * (za_vec[0] + Float32(16.0) * s_vec[0])
            a1 = a1 + g1 * s_vec[1] + xs * (za_vec[1] + Float32(16.0) * s_vec[1])
            a2 = a2 + g2 * s_vec[2] + xs * (za_vec[2] + Float32(16.0) * s_vec[2])
            a3 = a3 + g3 * s_vec[3] + xs * (za_vec[3] + Float32(16.0) * s_vec[3])
            g = g + num_warps

    if cutlass.const_expr(bn == 64):
        a0 = a0 + cute.arch.shuffle_sync_bfly(a0, 16)
        a1 = a1 + cute.arch.shuffle_sync_bfly(a1, 16)
        a2 = a2 + cute.arch.shuffle_sync_bfly(a2, 16)
        a3 = a3 + cute.arch.shuffle_sync_bfly(a3, 16)

    if col_u < N_u32 and k_in_warp == 0:
        lc = n_lane * 4
        s_acc[warp_id, lc + 0] = a0
        s_acc[warp_id, lc + 1] = a1
        s_acc[warp_id, lc + 2] = a2
        s_acc[warp_id, lc + 3] = a3

    cute.arch.barrier()

    if warp_id == 0 and k_in_warp == 0 and col_u < N_u32:
        lc = n_lane * 4
        for j in cutlass.range_constexpr(4):
            val = s_acc[0, lc + j] + s_acc[1, lc + j] + s_acc[2, lc + j] + s_acc[3, lc + j]
            if cutlass.const_expr(num_warps == 8):
                val = val + s_acc[4, lc + j] + s_acc[5, lc + j] + s_acc[6, lc + j] + s_acc[7, lc + j]
            if cutlass.const_expr(split_k == 1):
                bv = Float32(bias[col0 + j]) if cutlass.const_expr(has_bias) else Float32(0.0)
                if cutlass.const_expr(is_fp16):
                    out[0, col0 + j] = Float16(val + bv)
                else:
                    out[0, col0 + j] = BFloat16(val + bv)
            else:
                partials[bidy, 0, col0 + j] = val

    # 1-kernelowa, samoresetujaca sie redukcja Split-K z L2 (usuwa osobny launch epilogu)
    if cutlass.const_expr(split_k > 1 and fused_reduce):
        cute.arch.barrier()
        if tidx == 0:
            cute.arch.fence_acq_rel_gpu()
            lock_ptr = locks.iterator + bidx
            old = cute.arch.atomic_add(lock_ptr, Int32(1))
            if old == Int32(split_k - 1):
                locks[bidx] = Int32(0)
                s_flag[0] = Int32(1)
            else:
                s_flag[0] = Int32(0)
        cute.arch.barrier()

        if s_flag[0] == Int32(1):
            if tidx == 0:
                cute.arch.fence_acq_rel_gpu()
            cute.arch.barrier()
            if warp_id == 0 and k_in_warp == 0 and col_u < N_u32:
                for j in cutlass.range_constexpr(4):
                    tot = Float32(bias[col0 + j]) if cutlass.const_expr(has_bias) else Float32(0.0)
                    for s_i in cutlass.range_constexpr(split_k):
                        tot = tot + partials[s_i, 0, col0 + j]
                    if cutlass.const_expr(is_fp16):
                        out[0, col0 + j] = Float16(tot)
                    else:
                        out[0, col0 + j] = BFloat16(tot)


@cute.jit
def _launch_nt2_cute_m1_sk(
    x: cute.Tensor, w_u32: cute.Tensor, st: cute.Tensor, zt: cute.Tensor,
    b: cute.Tensor, out: cute.Tensor, partials: cute.Tensor, locks: cute.Tensor, stream,
    split_k: Constexpr[int], has_bias: Constexpr[bool], is_fp16: Constexpr[bool],
    bn: Constexpr[int], num_warps: Constexpr[int], fused_reduce: Constexpr[bool],
):
    u32_per_blk = bn // 4
    gx = (w_u32.shape[1] + u32_per_blk - 1) // u32_per_blk
    smem_bytes = num_warps * bn * 4 + (16 if (split_k > 1 and fused_reduce) else 0)
    _w4a16_nt2_cute_m1_sk_kernel(
        x, w_u32, st, zt, b, out, partials, locks,
        split_k, has_bias, is_fp16, bn, num_warps, fused_reduce,
    ).launch(
        grid=(gx, split_k, 1), block=(num_warps * 32, 1, 1), smem=smem_bytes, stream=stream
    )


@lru_cache(maxsize=64)
def _compile_nt2_cute_m1(
    split_k: int, has_bias: bool, is_fp16: bool,
    bn: int = 128, num_warps: int = 4, fused_reduce: bool = False,
):
    n = cute.sym_int(divisibility=4)
    n_u32 = cute.sym_int()
    k = cute.sym_int(divisibility=GROUP_SIZE)
    k_half = cute.sym_int(divisibility=GROUP_SIZE // 2)
    g = cute.sym_int()
    nb = cute.sym_int()
    act_ty = Float16 if is_fp16 else BFloat16
    f_x = cute.runtime.make_fake_compact_tensor(act_ty, (1, k), stride_order=(1, 0), assumed_align=16)
    f_w = cute.runtime.make_fake_compact_tensor(Int32, (k_half, n_u32), stride_order=(1, 0), assumed_align=16)
    f_st = cute.runtime.make_fake_compact_tensor(Float16, (g, n), stride_order=(1, 0), assumed_align=8)
    f_zt = cute.runtime.make_fake_compact_tensor(Float16, (g, n), stride_order=(1, 0), assumed_align=8)
    f_b = cute.runtime.make_fake_compact_tensor(act_ty, (n,), assumed_align=16)
    f_o = cute.runtime.make_fake_compact_tensor(act_ty, (1, n), stride_order=(1, 0), assumed_align=16)
    f_p = cute.runtime.make_fake_compact_tensor(Float32, (split_k, 1, n), stride_order=(2, 1, 0), assumed_align=16)
    f_l = cute.runtime.make_fake_compact_tensor(Int32, (nb,), assumed_align=16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        _launch_nt2_cute_m1_sk, f_x, f_w, f_st, f_zt, f_b, f_o, f_p, f_l, stream,
        split_k, has_bias, is_fp16, bn, num_warps, fused_reduce, options="--enable-tvm-ffi",
    )


# =====================================================================
# 3. 1-kernelowy 2D-GEMV NT2 (M == 1 dla szerokich warstw N > 4608, np. gate_up)
# =====================================================================
@triton.jit
def _w4a16_nt2_gemv_m1_kernel(
    X_ptr, W_ptr, ST_ptr, ZT_ptr, Bias_ptr, Out_ptr,
    N, K,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    IS_FP16: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_r = tl.arange(0, 64)
    num_groups = K // 128

    BIAS_U16 = tl.full((), 0x4C00 if IS_FP16 else 0x4180, tl.uint16)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for g in range(0, num_groups):
        if EVEN_N:
            p = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N + offs_n[None, :], eviction_policy="evict_first")
            s_raw = tl.load(ST_ptr + g * N + offs_n)
            z_raw = tl.load(ZT_ptr + g * N + offs_n)
        else:
            p = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N + offs_n[None, :], mask=mask_n[None, :], other=0, eviction_policy="evict_first")
            s_raw = tl.load(ST_ptr + g * N + offs_n, mask=mask_n, other=0.0)
            z_raw = tl.load(ZT_ptr + g * N + offs_n, mask=mask_n, other=0.0)

        if IS_FP16:
            s_f16 = s_raw.to(tl.float16)[None, :]
            z_f16 = z_raw.to(tl.float16)[None, :]
            w0 = (((p & 0x0F).to(tl.uint16) << 6) | BIAS_U16).to(tl.float16, bitcast=True) * s_f16 + z_f16
            w1 = (((p & 0xF0).to(tl.uint16) << 2) | BIAS_U16).to(tl.float16, bitcast=True) * s_f16 + z_f16
            x0 = tl.load(X_ptr + g * 128 + offs_r, eviction_policy="evict_last").to(tl.float16)
            x1 = tl.load(X_ptr + g * 128 + 64 + offs_r, eviction_policy="evict_last").to(tl.float16)
            acc += tl.sum((w0 * x0[:, None] + w1 * x1[:, None]).to(tl.float32), axis=0)
        else:
            s_f32 = s_raw.to(tl.float32)
            z_f32 = z_raw.to(tl.float32)
            q0 = (((p & 0x0F).to(tl.uint16) << 3) | BIAS_U16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            q1 = (((p & 0xF0).to(tl.uint16) >> 1) | BIAS_U16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            x0 = tl.load(X_ptr + g * 128 + offs_r, eviction_policy="evict_last").to(tl.float32)
            x1 = tl.load(X_ptr + g * 128 + 64 + offs_r, eviction_policy="evict_last").to(tl.float32)
            acc += tl.sum(q0 * x0[:, None] + q1 * x1[:, None], axis=0) * s_f32 + tl.sum(x0 + x1, axis=0) * z_f32

    if HAS_BIAS:
        b = (tl.load(Bias_ptr + offs_n) if EVEN_N else tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0)).to(tl.float32)
        acc += b
    out_val = acc.to(tl.float16 if IS_FP16 else tl.bfloat16)
    if EVEN_N:
        tl.store(Out_ptr + offs_n, out_val)
    else:
        tl.store(Out_ptr + offs_n, out_val, mask=mask_n)


# =====================================================================
# 4. Zero-Transpose NT2 Tensor-Core GEMM (Decode M=2..256 + Prefill M>256)
#    FP16: PTX lop3.b32 + fma.rn.f16x2 + akumulacja FP16 w K=128 (2x TC) + FP32 między grupami
#    BF16: akumulacja FP32 z faktoryzacją skali/zera poza tl.dot
# =====================================================================
@triton.jit
def _w4a16_nt2_tc_kernel(
    X_ptr, W_ptr, ST_ptr, ZT_ptr, Bias_ptr, Out_ptr,
    FinalOut_ptr, Locks_ptr,
    M, N, K, stride_xm, stride_ok, stride_om, stride_fm,
    HAS_BIAS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    FUSED_REDUCE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HALF_K: tl.constexpr,     # 32 lub 64
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    IS_FP16: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    num_groups = K // 128
    groups_per_split = tl.cdiv(num_groups, SPLIT_K)
    g_start = pid_k * groups_per_split
    g_end = tl.minimum(g_start + groups_per_split, num_groups)

    offs_r = tl.arange(0, HALF_K)
    BIAS_U16 = tl.full((), 0x4180, tl.uint16)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for g in range(g_start, g_end):
        if EVEN_N:
            s_raw = tl.load(ST_ptr + g * N + offs_n)
            z_raw = tl.load(ZT_ptr + g * N + offs_n)
        else:
            s_raw = tl.load(ST_ptr + g * N + offs_n, mask=mask_n, other=0.0)
            z_raw = tl.load(ZT_ptr + g * N + offs_n, mask=mask_n, other=0.0)

        if IS_FP16:
            s_2d = tl.broadcast_to(s_raw.to(tl.float16)[None, :], (HALF_K, BLOCK_N))
            z_2d = tl.broadcast_to(z_raw.to(tl.float16)[None, :], (HALF_K, BLOCK_N))
            if HALF_K == 64:
                if EVEN_N:
                    p = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N + offs_n[None, :], eviction_policy="evict_first")
                else:
                    p = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N + offs_n[None, :], mask=mask_n[None, :], other=0, eviction_policy="evict_first")
                if EVEN_M:
                    x0 = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + offs_r[None, :]), eviction_policy="evict_last")
                else:
                    x0 = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last")
                w0 = _dequant_lo_ptx(p, s_2d, z_2d)
                g_dot = tl.dot(x0, w0, out_dtype=tl.float16)

                if EVEN_M:
                    x1 = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 64 + offs_r[None, :]), eviction_policy="evict_last")
                else:
                    x1 = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 64 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last")
                w1 = _dequant_hi_ptx(p, s_2d, z_2d)
                g_dot = tl.dot(x1, w1, g_dot, out_dtype=tl.float16)
                acc += g_dot.to(tl.float32)
            else:
                if EVEN_N:
                    p0 = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N + offs_n[None, :], eviction_policy="evict_first")
                else:
                    p0 = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N + offs_n[None, :], mask=mask_n[None, :], other=0, eviction_policy="evict_first")
                if EVEN_M:
                    x0a = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + offs_r[None, :]), eviction_policy="evict_last")
                else:
                    x0a = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last")
                w0a = _dequant_lo_ptx(p0, s_2d, z_2d)
                g_dot = tl.dot(x0a, w0a, out_dtype=tl.float16)

                if EVEN_M:
                    x1a = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 64 + offs_r[None, :]), eviction_policy="evict_last")
                else:
                    x1a = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 64 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last")
                w1a = _dequant_hi_ptx(p0, s_2d, z_2d)
                g_dot = tl.dot(x1a, w1a, g_dot, out_dtype=tl.float16)

                if EVEN_N:
                    p1 = tl.load(W_ptr + (g * 64 + 32 + offs_r[:, None]) * N + offs_n[None, :], eviction_policy="evict_first")
                else:
                    p1 = tl.load(W_ptr + (g * 64 + 32 + offs_r[:, None]) * N + offs_n[None, :], mask=mask_n[None, :], other=0, eviction_policy="evict_first")
                if EVEN_M:
                    x0b = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 32 + offs_r[None, :]), eviction_policy="evict_last")
                else:
                    x0b = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 32 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last")
                w0b = _dequant_lo_ptx(p1, s_2d, z_2d)
                g_dot = tl.dot(x0b, w0b, g_dot, out_dtype=tl.float16)

                if EVEN_M:
                    x1b = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 96 + offs_r[None, :]), eviction_policy="evict_last")
                else:
                    x1b = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 96 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last")
                w1b = _dequant_hi_ptx(p1, s_2d, z_2d)
                g_dot = tl.dot(x1b, w1b, g_dot, out_dtype=tl.float16)
                acc += g_dot.to(tl.float32)
        else:
            s_f32 = s_raw.to(tl.float32)[None, :]
            z_f32 = z_raw.to(tl.float32)[None, :]
            if HALF_K == 64:
                if EVEN_N:
                    p = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N + offs_n[None, :], eviction_policy="evict_first")
                else:
                    p = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N + offs_n[None, :], mask=mask_n[None, :], other=0, eviction_policy="evict_first")
                x0 = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last").to(tl.bfloat16)
                x1 = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 64 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last").to(tl.bfloat16)
                q0 = (((p & 0x0F).to(tl.uint16) << 3) | BIAS_U16).to(tl.bfloat16, bitcast=True)
                q1 = (((p & 0xF0).to(tl.uint16) >> 1) | BIAS_U16).to(tl.bfloat16, bitcast=True)
                g_dot = tl.dot(x0, q0)
                g_dot = tl.dot(x1, q1, g_dot)
                x_sum = tl.sum(x0.to(tl.float32) + x1.to(tl.float32), axis=1)[:, None]
                acc += g_dot * s_f32 + x_sum * z_f32
            else:
                if EVEN_N:
                    p0 = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N + offs_n[None, :], eviction_policy="evict_first")
                    p1 = tl.load(W_ptr + (g * 64 + 32 + offs_r[:, None]) * N + offs_n[None, :], eviction_policy="evict_first")
                else:
                    p0 = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N + offs_n[None, :], mask=mask_n[None, :], other=0, eviction_policy="evict_first")
                    p1 = tl.load(W_ptr + (g * 64 + 32 + offs_r[:, None]) * N + offs_n[None, :], mask=mask_n[None, :], other=0, eviction_policy="evict_first")
                x0a = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last").to(tl.bfloat16)
                x1a = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 64 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last").to(tl.bfloat16)
                x0b = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 32 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last").to(tl.bfloat16)
                x1b = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 96 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last").to(tl.bfloat16)
                q0a = (((p0 & 0x0F).to(tl.uint16) << 3) | BIAS_U16).to(tl.bfloat16, bitcast=True)
                q1a = (((p0 & 0xF0).to(tl.uint16) >> 1) | BIAS_U16).to(tl.bfloat16, bitcast=True)
                q0b = (((p1 & 0x0F).to(tl.uint16) << 3) | BIAS_U16).to(tl.bfloat16, bitcast=True)
                q1b = (((p1 & 0xF0).to(tl.uint16) >> 1) | BIAS_U16).to(tl.bfloat16, bitcast=True)
                g_dot = tl.dot(x0a, q0a)
                g_dot = tl.dot(x1a, q1a, g_dot)
                g_dot = tl.dot(x0b, q0b, g_dot)
                g_dot = tl.dot(x1b, q1b, g_dot)
                x_sum = tl.sum(x0a.to(tl.float32) + x1a.to(tl.float32) + x0b.to(tl.float32) + x1b.to(tl.float32), axis=1)[:, None]
                acc += g_dot * s_f32 + x_sum * z_f32

    if SPLIT_K == 1:
        if HAS_BIAS:
            b = tl.load(Bias_ptr + offs_n) if EVEN_N else tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0)
            acc += b.to(tl.float32)[None, :]
        out_val = acc.to(tl.float16 if IS_FP16 else tl.bfloat16)
        ptrs = Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
        if EVEN_M and EVEN_N:
            tl.store(ptrs, out_val)
        else:
            out_mask = mask_m[:, None] if EVEN_N else (mask_m[:, None] & mask_n[None, :])
            tl.store(ptrs, out_val, mask=out_mask)
    elif FUSED_REDUCE:
        out_mask = mask_m[:, None] if EVEN_N else (mask_m[:, None] & mask_n[None, :])
        tl.store(Out_ptr + pid_k * stride_ok + offs_m[:, None] * stride_om + offs_n[None, :], acc, mask=out_mask, cache_modifier=".cg")
        tl.debug_barrier()
        old = tl.atomic_add(Locks_ptr + pid, 1, sem="acq_rel", scope="gpu")
        if old == SPLIT_K - 1:
            tl.store(Locks_ptr + pid, 0)
            tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for s_i in tl.static_range(0, SPLIT_K):
                tot += tl.load(Out_ptr + s_i * stride_ok + offs_m[:, None] * stride_om + offs_n[None, :], mask=out_mask, other=0.0, cache_modifier=".cg")
            if HAS_BIAS:
                b = tl.load(Bias_ptr + offs_n) if EVEN_N else tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0)
                tot += b.to(tl.float32)[None, :]
            out_val = tot.to(tl.float16 if IS_FP16 else tl.bfloat16)
            tl.store(FinalOut_ptr + offs_m[:, None] * stride_fm + offs_n[None, :], out_val, mask=out_mask)
    else:
        out_mask = mask_m[:, None] if EVEN_N else (mask_m[:, None] & mask_n[None, :])
        tl.store(Out_ptr + pid_k * stride_ok + offs_m[:, None] * stride_om + offs_n[None, :], acc, mask=out_mask)


def _select_nt2_tc_cfg(M: int, N: int, K: int) -> tuple[int, int, int, int, int, int]:
    """Zwraca (BLOCK_M, BLOCK_N, HALF_K, num_warps, num_stages, SPLIT_K) dobrane na SM 8.9 (Cold-DRAM)."""
    num_groups = K // GROUP_SIZE

    if M <= 16:
        bm = 16
        if N > 8192:
            # Szerokie gate_up (17920 / 37888)
            return bm, 64, 32, 2, 3, 1
        if K >= 8192:
            # down_proj (18944 / 8960): 1-kernel Split-K hk=64 w4 s=4 sk=8 -> 62.5us (0.98-0.99x vs Marlin)
            return bm, 64, 64, 4, 4, min(8, num_groups)
        # qkv 7B (4608) oraz o_proj / qkv 1.5B (<=4096): 16x64 hk=64 w4 sk=7 (o_proj bije Marlina!)
        return bm, 64, 64, 4, 3, min(7, num_groups)

    if M <= 48:
        bm = 32
        if N > 8192:
            return bm, 128, 64, 8, 3, 1
        if K >= 8192:
            # down_proj B=32: 1.05x vs Marlin
            return bm, 64, 64, 4, 3, min(2, num_groups)
        if N > 4096:
            # qkv 7B B=32: 1.11x vs Marlin
            return bm, 64, 64, 4, 3, min(4, num_groups)
        # o_proj B=32: 1-kernel Split-K sk=2 -> 15.4us (1.17x vs Marlin)
        return bm, 64, 64, 4, 3, min(2, num_groups)

    if M <= 64:
        if K >= 8192 and N <= 4096:
            # down_proj B=64: 64x128 w4 sk=4 -> 103.6us vs Marlin 127.6us (1.23x!)
            return 64, 128, 64, 4, 3, min(4, num_groups)
        if N <= 4096:
            # o_proj B=64: 32x64 w4 sk=1 -> 25.2us vs Marlin 30.8us (1.22x!)
            return 32, 64, 64, 4, 3, 1
        if N <= 8192:
            # qkv 7B B=64: 32x64 w4 sk=2 -> 33.6us vs Marlin 36.8us (1.10x!)
            return 32, 64, 64, 4, 3, min(2, num_groups)
        return 64, 128, 64, 8, 3, 1

    if M <= 128:
        return 64, 128, 64, 8, 3, 1

    # M >= 256 (Decode B=256..512 oraz Prefill M=512..8192):
    # PTX lop3 bm64 bn128 w4 s3 -> ~114 TFLOPS (1.25x-1.35x vs AWQ-Marlin)
    return 64, 128, 64, 4, 3, 1


def _run_nt2_linear_2d(
    x_2d: torch.Tensor,
    w_nt2: torch.Tensor,
    scales_t: torch.Tensor,
    zeros_adj_t: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    M, K = x_2d.shape
    N = w_nt2.shape[1]
    if M == 0:
        return torch.empty((0, N), device=x_2d.device, dtype=x_2d.dtype)

    is_fp16 = x_2d.dtype == torch.float16
    act_dtype = torch.float16 if is_fp16 else torch.bfloat16
    x_c = x_2d if (x_2d.dtype == act_dtype and x_2d.is_contiguous()) else x_2d.to(act_dtype).contiguous()
    b = None
    if bias is not None:
        b = bias if (bias.dtype == act_dtype and bias.is_contiguous()) else bias.to(act_dtype).contiguous()

    # M == 1: Hybryda CuTe DSL NT2 Split-K (qkv, o_proj, down_proj) + Triton 2D-GEMV (gate_up)
    if M == 1:
        if N > 4608:
            out = torch.empty((1, N), device=x_c.device, dtype=act_dtype)
            if N % 4 == 0:
                # CuTe DSL v2 (bn=128, nw=8, sk=1): 613.9 GB/s (98.8% SoL, 1.09x vs Marlin na 28L)
                partials = _get_partials_buf(x_c.device, 1, 1, N)
                locks = _get_locks_buf(x_c.device, 1)
                _compile_nt2_cute_m1(1, b is not None, is_fp16, 128, 8, False)(
                    x_c, w_nt2.view(torch.int32), scales_t, zeros_adj_t,
                    b if b is not None else out[0], out, partials, locks,
                )
                return out
            bn = 128
            _w4a16_nt2_gemv_m1_kernel[(triton.cdiv(N, bn),)](
                x_c, w_nt2, scales_t, zeros_adj_t, b if b is not None else out, out,
                N, K, HAS_BIAS=(b is not None), BLOCK_N=bn, EVEN_N=(N % bn == 0), IS_FP16=is_fp16,
                num_warps=4, num_stages=3,
            )
            return out

        if N % 4 == 0:
            num_groups = K // GROUP_SIZE
            sk = min(7, num_groups)
            if K >= 8192:
                # down_proj (18944 / 8960): 128B koalescencja, 8 warpow, sk=7, 2-kernel szybszy o 2.4us
                bn_c, nw_c, use_1k = 128, 8, False
            elif N > 4096:
                # qkv 7B (4608): 1-kernel Split-K (usuwa 28 launchy epilogu -> 17.1us vs Marlin 17.4us)
                bn_c, nw_c, use_1k = 128, 4, (sk > 1)
            else:
                # o_proj / qkv 1.5B (<=4096): 1-kernel Split-K (usuwa 28 launchy -> 13.8us vs Marlin 14.6us)
                bn_c, nw_c, use_1k = 64, 4, (sk > 1)
            out = torch.empty((1, N), device=x_c.device, dtype=act_dtype)
            partials = _get_partials_buf(x_c.device, sk, 1, N)
            locks = _get_locks_buf(x_c.device, triton.cdiv(N, bn_c))
            _compile_nt2_cute_m1(sk, b is not None, is_fp16, bn_c, nw_c, use_1k)(
                x_c, w_nt2.view(torch.int32), scales_t, zeros_adj_t,
                b if b is not None else out[0], out, partials, locks,
            )
            if sk > 1 and not use_1k:
                RED_BN = 512
                _splitk_reduce_epilogue_kernel[(triton.cdiv(N, RED_BN), 1)](
                    partials, b if b is not None else out, out,
                    N, partials.stride(0), partials.stride(1), out.stride(0),
                    SPLIT_K=sk, HAS_BIAS=(b is not None), BLOCK_N=RED_BN, IS_FP16=is_fp16,
                    num_warps=4,
                )
            return out

    bm, bn, hk, nw, ns, sk = _select_nt2_tc_cfg(M, N, K)
    m_tiles = triton.cdiv(M, bm)
    n_tiles = triton.cdiv(N, bn)
    grid = (m_tiles * n_tiles, sk)
    even_m = (M % bm == 0)
    even_n = (N % bn == 0)
    out = torch.empty((M, N), device=x_c.device, dtype=act_dtype)

    locks = _get_locks_buf(x_c.device, m_tiles * n_tiles)
    if sk == 1:
        _w4a16_nt2_tc_kernel[grid](
            x_c, w_nt2, scales_t, zeros_adj_t, b if b is not None else out, out,
            out, locks,
            M, N, K, x_c.stride(0), 0, out.stride(0), out.stride(0),
            HAS_BIAS=(b is not None), SPLIT_K=1, FUSED_REDUCE=False, BLOCK_M=bm, BLOCK_N=bn,
            HALF_K=hk, GROUP_M=8, EVEN_M=even_m, EVEN_N=even_n, IS_FP16=is_fp16,
            num_warps=nw, num_stages=ns,
        )
        return out

    partials = _get_partials_buf(x_c.device, sk, M, N)
    use_1k = (M <= 16) or (M <= 48 and K < 8192)
    _w4a16_nt2_tc_kernel[grid](
        x_c, w_nt2, scales_t, zeros_adj_t, b if (use_1k and b is not None) else partials, partials,
        out, locks,
        M, N, K, x_c.stride(0), partials.stride(0), partials.stride(1), out.stride(0),
        HAS_BIAS=(use_1k and b is not None), SPLIT_K=sk, FUSED_REDUCE=use_1k, BLOCK_M=bm, BLOCK_N=bn,
        HALF_K=hk, GROUP_M=8, EVEN_M=even_m, EVEN_N=even_n, IS_FP16=is_fp16,
        num_warps=nw, num_stages=ns,
    )
    if not use_1k:
        RED_BN = 512
        _splitk_reduce_epilogue_kernel[(triton.cdiv(N, RED_BN), M)](
            partials, b if b is not None else out, out,
            N, partials.stride(0), partials.stride(1), out.stride(0),
            SPLIT_K=sk, HAS_BIAS=(b is not None), BLOCK_N=RED_BN, IS_FP16=is_fp16,
            num_warps=4,
        )
    return out


# =====================================================================
# 5. CustomOp dla vLLM torch.compile + CUDA Graphs
# =====================================================================
@torch.library.custom_op("qwen_hybrid::w4a16_nt2_linear", mutates_args=())
def _w4a16_nt2_linear_op(
    x_2d: torch.Tensor,
    w_nt2: torch.Tensor,
    scales_t: torch.Tensor,
    zeros_adj_t: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return _run_nt2_linear_2d(x_2d, w_nt2, scales_t, zeros_adj_t, bias)


@_w4a16_nt2_linear_op.register_fake
def _(x_2d, w_nt2, scales_t, zeros_adj_t, bias=None):
    return torch.empty((x_2d.shape[0], w_nt2.shape[1]), device=x_2d.device, dtype=x_2d.dtype)


def w4a16_nt2_linear(
    x: torch.Tensor,
    w_nt2: torch.Tensor,
    scales_t: torch.Tensor,
    zeros_adj_t: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    out = _w4a16_nt2_linear_op(x_2d, w_nt2, scales_t, zeros_adj_t, bias)
    return out.view(*orig_shape[:-1], w_nt2.shape[1])




# =====================================================================
# 4b. Fused W4A16 NT2 SwiGLU: SiLU(X @ W_gate) * (X @ W_up) dla Prefill
#     - Identyczny 1-kopiowy W_nt2 [K//2, 2*INTER] (0 zmian w wagach/VRAM)
#     - Czyta X raz na parę (gate, up), zwalnia x0 przed x1 (low reg pressure)
#     - M < 64 automatycznie wraca na _run_nt2_linear_2d (zero regresji decode)
# =====================================================================
@triton.jit
def _w4a16_nt2_fused_swiglu_kernel(
    X_ptr, W_ptr, ST_ptr, ZT_ptr, Out_ptr,
    M, INTER, K, stride_xm, stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(INTER, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_up = offs_n + INTER
    mask_m = offs_m < M
    mask_n = offs_n < INTER

    N_FULL = INTER * 2
    offs_r = tl.arange(0, 64)
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for g in range(0, K // 128):
        if EVEN_N:
            sg = tl.broadcast_to(tl.load(ST_ptr + g * N_FULL + offs_n).to(tl.float16)[None, :], (64, BLOCK_N))
            zg = tl.broadcast_to(tl.load(ZT_ptr + g * N_FULL + offs_n).to(tl.float16)[None, :], (64, BLOCK_N))
            pg = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N_FULL + offs_n[None, :], eviction_policy="evict_first")
            su = tl.broadcast_to(tl.load(ST_ptr + g * N_FULL + offs_up).to(tl.float16)[None, :], (64, BLOCK_N))
            zu = tl.broadcast_to(tl.load(ZT_ptr + g * N_FULL + offs_up).to(tl.float16)[None, :], (64, BLOCK_N))
            pu = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N_FULL + offs_up[None, :], eviction_policy="evict_first")
        else:
            sg = tl.broadcast_to(tl.load(ST_ptr + g * N_FULL + offs_n, mask=mask_n, other=0.0).to(tl.float16)[None, :], (64, BLOCK_N))
            zg = tl.broadcast_to(tl.load(ZT_ptr + g * N_FULL + offs_n, mask=mask_n, other=0.0).to(tl.float16)[None, :], (64, BLOCK_N))
            pg = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N_FULL + offs_n[None, :], mask=mask_n[None, :], other=0, eviction_policy="evict_first")
            su = tl.broadcast_to(tl.load(ST_ptr + g * N_FULL + offs_up, mask=mask_n, other=0.0).to(tl.float16)[None, :], (64, BLOCK_N))
            zu = tl.broadcast_to(tl.load(ZT_ptr + g * N_FULL + offs_up, mask=mask_n, other=0.0).to(tl.float16)[None, :], (64, BLOCK_N))
            pu = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N_FULL + offs_up[None, :], mask=mask_n[None, :], other=0, eviction_policy="evict_first")

        if EVEN_M:
            x0 = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + offs_r[None, :]), eviction_policy="evict_last")
        else:
            x0 = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last")
        g_dot = tl.dot(x0, _dequant_lo_ptx(pg, sg, zg), out_dtype=tl.float16)
        u_dot = tl.dot(x0, _dequant_lo_ptx(pu, su, zu), out_dtype=tl.float16)

        if EVEN_M:
            x1 = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 64 + offs_r[None, :]), eviction_policy="evict_last")
        else:
            x1 = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 64 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last")
        g_dot = tl.dot(x1, _dequant_hi_ptx(pg, sg, zg), g_dot, out_dtype=tl.float16)
        u_dot = tl.dot(x1, _dequant_hi_ptx(pu, su, zu), u_dot, out_dtype=tl.float16)

        acc_g += g_dot.to(tl.float32)
        acc_u += u_dot.to(tl.float32)

    out_val = ((acc_g * tl.sigmoid(acc_g)) * acc_u).to(tl.float16)
    ptrs = Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
    if EVEN_M and EVEN_N:
        tl.store(ptrs, out_val)
    else:
        tl.store(ptrs, out_val, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _fast_silu_and_mul_kernel(
    In_ptr, Out_ptr,
    INTER, stride_in, stride_out,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Wieloblokowe SiLU(gate)*up (grid=(cdiv(INTER, BN), M)) — 3.1x szybsze dla M=1 niz 1-blokowe vLLM."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    base_in = In_ptr + pid_m * stride_in
    base_out = Out_ptr + pid_m * stride_out
    if EVEN_N:
        g = tl.load(base_in + offs_n).to(tl.float32)
        u = tl.load(base_in + INTER + offs_n).to(tl.float32)
        tl.store(base_out + offs_n, (g * tl.sigmoid(g) * u).to(Out_ptr.dtype.element_ty))
    else:
        mask = offs_n < INTER
        g = tl.load(base_in + offs_n, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(base_in + INTER + offs_n, mask=mask, other=0.0).to(tl.float32)
        tl.store(base_out + offs_n, (g * tl.sigmoid(g) * u).to(Out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _w4a16_nt2_fused_swiglu_seq_kernel(
    X_ptr, W_ptr, ST_ptr, ZT_ptr, Out_ptr,
    M, INTER, K, stride_xm, stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Sekwencyjny Fused SwiGLU (gate potem up) dla M=25..47: polowa rejestrow -> 140us na B=32."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_up = offs_n + INTER
    mask_m = offs_m < M
    mask_n = offs_n < INTER
    N_FULL = INTER * 2
    offs_r = tl.arange(0, 64)

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for g in range(0, K // 128):
        if EVEN_M:
            x0 = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + offs_r[None, :]), eviction_policy="evict_last")
            x1 = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 64 + offs_r[None, :]), eviction_policy="evict_last")
        else:
            x0 = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last")
            x1 = tl.load(X_ptr + offs_m[:, None] * stride_xm + (g * 128 + 64 + offs_r[None, :]), mask=mask_m[:, None], other=0.0, eviction_policy="evict_last")

        if EVEN_N:
            sg = tl.broadcast_to(tl.load(ST_ptr + g * N_FULL + offs_n).to(tl.float16)[None, :], (64, BLOCK_N))
            zg = tl.broadcast_to(tl.load(ZT_ptr + g * N_FULL + offs_n).to(tl.float16)[None, :], (64, BLOCK_N))
            pg = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N_FULL + offs_n[None, :], eviction_policy="evict_first")
        else:
            sg = tl.broadcast_to(tl.load(ST_ptr + g * N_FULL + offs_n, mask=mask_n, other=0.0).to(tl.float16)[None, :], (64, BLOCK_N))
            zg = tl.broadcast_to(tl.load(ZT_ptr + g * N_FULL + offs_n, mask=mask_n, other=0.0).to(tl.float16)[None, :], (64, BLOCK_N))
            pg = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N_FULL + offs_n[None, :], mask=mask_n[None, :], other=0, eviction_policy="evict_first")
        gd = tl.dot(x0, _dequant_lo_ptx(pg, sg, zg), out_dtype=tl.float16)
        gd = tl.dot(x1, _dequant_hi_ptx(pg, sg, zg), gd, out_dtype=tl.float16)
        acc_g += gd.to(tl.float32)

        if EVEN_N:
            su = tl.broadcast_to(tl.load(ST_ptr + g * N_FULL + offs_up).to(tl.float16)[None, :], (64, BLOCK_N))
            zu = tl.broadcast_to(tl.load(ZT_ptr + g * N_FULL + offs_up).to(tl.float16)[None, :], (64, BLOCK_N))
            pu = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N_FULL + offs_up[None, :], eviction_policy="evict_first")
        else:
            su = tl.broadcast_to(tl.load(ST_ptr + g * N_FULL + offs_up, mask=mask_n, other=0.0).to(tl.float16)[None, :], (64, BLOCK_N))
            zu = tl.broadcast_to(tl.load(ZT_ptr + g * N_FULL + offs_up, mask=mask_n, other=0.0).to(tl.float16)[None, :], (64, BLOCK_N))
            pu = tl.load(W_ptr + (g * 64 + offs_r[:, None]) * N_FULL + offs_up[None, :], mask=mask_n[None, :], other=0, eviction_policy="evict_first")
        ud = tl.dot(x0, _dequant_lo_ptx(pu, su, zu), out_dtype=tl.float16)
        ud = tl.dot(x1, _dequant_hi_ptx(pu, su, zu), ud, out_dtype=tl.float16)
        acc_u += ud.to(tl.float32)

    out_val = (acc_g * tl.sigmoid(acc_g) * acc_u).to(tl.float16)
    ptrs = Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
    if EVEN_M and EVEN_N:
        tl.store(ptrs, out_val)
    else:
        tl.store(ptrs, out_val, mask=mask_m[:, None] & mask_n[None, :])


def _run_nt2_fused_swiglu_2d(
    x_2d: torch.Tensor,
    w_nt2: torch.Tensor,
    scales_t: torch.Tensor,
    zeros_adj_t: torch.Tensor,
) -> torch.Tensor:
    M, K = x_2d.shape
    N = w_nt2.shape[1]
    inter = N // 2
    if M == 0:
        return torch.empty((0, inter), device=x_2d.device, dtype=x_2d.dtype)

    # M = 25..47 (B=32): sekwencyjny Fused SwiGLU (bm=32, bn=64, w=4, s=4 -> 140us)
    if x_2d.dtype == torch.float16 and 25 <= M < 48:
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        out = torch.empty((M, inter), device=x_c.device, dtype=torch.float16)
        bm, bn = 32, 64
        grid = (triton.cdiv(inter, bn), triton.cdiv(M, bm))
        _w4a16_nt2_fused_swiglu_seq_kernel[grid](
            x_c, w_nt2, scales_t, zeros_adj_t, out,
            M, inter, K, x_c.stride(0), out.stride(0),
            BLOCK_M=bm, BLOCK_N=bn,
            EVEN_M=(M % bm == 0), EVEN_N=(inter % bn == 0),
            num_warps=4, num_stages=4,
        )
        return out

    # M >= 48 (B=64 i caly prefill 64..8192): Fused W4A16 SwiGLU (-46% peak VRAM, 1.09x-1.34x vs Marlin)
    if x_2d.dtype == torch.float16 and M >= 48:
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        out = torch.empty((M, inter), device=x_c.device, dtype=torch.float16)
        bm, bn, nw, ns = 64, 128, 8, 3
        grid = (triton.cdiv(M, bm) * triton.cdiv(inter, bn),)
        _w4a16_nt2_fused_swiglu_kernel[grid](
            x_c, w_nt2, scales_t, zeros_adj_t, out,
            M, inter, K, x_c.stride(0), out.stride(0),
            BLOCK_M=bm, BLOCK_N=bn, GROUP_M=8,
            EVEN_M=(M % bm == 0), EVEN_N=(inter % bn == 0),
            num_warps=nw, num_stages=ns,
        )
        return out

    # M < 48 (decode B=1..32) lub BF16: GEMM + wieloblokowe _fast_silu_and_mul_kernel
    tmp = _run_nt2_linear_2d(x_2d, w_nt2, scales_t, zeros_adj_t, None)
    out = torch.empty((M, inter), device=tmp.device, dtype=tmp.dtype)
    bn_s = 128 if M == 1 else 512
    _fast_silu_and_mul_kernel[(triton.cdiv(inter, bn_s), M)](
        tmp, out, inter, tmp.stride(0), out.stride(0),
        BLOCK_N=bn_s, EVEN_N=(inter % bn_s == 0), num_warps=4,
    )
    return out


@torch.library.custom_op("qwen_hybrid::w4a16_nt2_fused_swiglu", mutates_args=())
def _w4a16_nt2_fused_swiglu_op(
    x_2d: torch.Tensor,
    w_nt2: torch.Tensor,
    scales_t: torch.Tensor,
    zeros_adj_t: torch.Tensor,
) -> torch.Tensor:
    return _run_nt2_fused_swiglu_2d(x_2d, w_nt2, scales_t, zeros_adj_t)


@_w4a16_nt2_fused_swiglu_op.register_fake
def _(x_2d, w_nt2, scales_t, zeros_adj_t):
    return torch.empty((x_2d.shape[0], w_nt2.shape[1] // 2), device=x_2d.device, dtype=x_2d.dtype)


def w4a16_nt2_fused_swiglu(
    x: torch.Tensor,
    w_nt2: torch.Tensor,
    scales_t: torch.Tensor,
    zeros_adj_t: torch.Tensor,
) -> torch.Tensor:
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    out = _w4a16_nt2_fused_swiglu_op(x_2d, w_nt2, scales_t, zeros_adj_t)
    return out.view(*orig_shape[:-1], w_nt2.shape[1] // 2)


def precompile_nt2_kernels(device: torch.device, is_fp16: bool) -> None:
    """Prekompiluje wszystkie warianty (CuTe DSL M=1 + Triton GEMV/TC/Prefill) poza CUDA Graphs."""
    act_dtype = torch.float16 if is_fp16 else torch.bfloat16
    _get_partials_buf(device, 8, 64, 16384)
    _get_locks_buf(device, 1024)
    for sk, bn_c, nw_c, f1k in (
        (1, 64, 4, False), (1, 128, 8, False),
        (7, 64, 4, True), (7, 128, 4, True), (7, 128, 8, False),
    ):
        for hb in (False, True):
            _compile_nt2_cute_m1(sk, hb, is_fp16, bn_c, nw_c, f1k)

    for N, K, ms in (
        (2048, 1536, (1, 4, 8, 16, 24, 32, 64, 128, 256, 300, 512)),
        (4608, 3584, (1, 4, 8, 16, 24, 32, 64, 128, 256)),
        (1536, 8960, (1, 4, 8, 16, 24, 32, 64, 128, 256, 300, 512)),
        (8960, 1536, (1, 4, 8, 16, 24, 32, 64, 128, 256, 300, 512)),
    ):
        w = torch.zeros((K // 2, N), device=device, dtype=torch.uint8)
        st = torch.ones((K // GROUP_SIZE, N), device=device, dtype=torch.float16)
        zt = torch.zeros((K // GROUP_SIZE, N), device=device, dtype=torch.float16)
        b_t = torch.zeros((N,), device=device, dtype=act_dtype)
        for m in ms:
            x = torch.zeros((m, K), device=device, dtype=act_dtype)
            _run_nt2_linear_2d(x, w, st, zt, None)
            if N <= 4096 and K < 8192:
                _run_nt2_linear_2d(x, w, st, zt, b_t)
    if is_fp16:
        for N_sw, ms_sw in ((8960, (1, 8, 32, 48, 64, 65)), (1408, (1, 8, 32, 48, 64, 65))):
            w_sw = torch.zeros((1536 // 2, N_sw), device=device, dtype=torch.uint8)
            st_sw = torch.ones((1536 // GROUP_SIZE, N_sw), device=device, dtype=torch.float16)
            zt_sw = torch.zeros((1536 // GROUP_SIZE, N_sw), device=device, dtype=torch.float16)
            for m_sw in ms_sw:
                _run_nt2_fused_swiglu_2d(
                    torch.zeros((m_sw, 1536), device=device, dtype=torch.float16), w_sw, st_sw, zt_sw
                )
    torch.cuda.synchronize(device)
