import torch
import triton
import triton.language as tl

GROUP_SIZE = 128


@triton.jit
def _w4a16_tc_gemm_coalesced_kernel(
    X_ptr,       # [M, K] bf16/fp16
    W_ptr,       # [N, K // 2] uint8
    ST_ptr,      # [K // 128, N] fp16/bf16 (koalescowane po N)
    ZT_ptr,      # [K // 128, N] fp16/bf16 (zeros_adj = z - 16*s gdy PRECOMPUTED_ZADJ)
    Bias_ptr,    # [N] bf16/fp16
    Out_ptr,     # [M, N] bf16/fp16 (SPLIT_K==1) lub [SPLIT_K, M, N] fp32 (SPLIT_K>1)
    M,
    N,
    K,
    stride_xm,
    stride_ok,
    stride_om,
    HAS_BIAS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP16: tl.constexpr,
    PRECOMPUTED_ZADJ: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    K_half = K // 2
    num_groups = K // 128
    groups_per_split = tl.cdiv(num_groups, SPLIT_K)
    g_start = pid_k * groups_per_split
    g_end = tl.minimum(g_start + groups_per_split, num_groups)

    offs_b = tl.arange(0, 64)
    offs_k = tl.arange(0, 128)
    BIAS_U16 = tl.full((), 0x4C00 if IS_FP16 else 0x4180, tl.uint16)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for g in range(g_start, g_end):
        # 100% koalescowany odczyt W: offs_b (krok 1B) jest ostatnim wymiarem
        p = tl.load(
            W_ptr + offs_n[:, None] * K_half + g * 64 + offs_b[None, :],
            mask=mask_n[:, None],
            other=0,
            eviction_policy="evict_first",
        )
        x_raw = tl.load(
            X_ptr + offs_m[:, None] * stride_xm + (g * 128 + offs_k[None, :]),
            mask=mask_m[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )
        x_tile = x_raw.to(tl.float16 if IS_FP16 else tl.bfloat16)
        x_even, x_odd = tl.split(tl.reshape(x_tile, (BLOCK_M, 64, 2)))

        if IS_FP16:
            if PRECOMPUTED_ZADJ:
                s_f16 = tl.load(ST_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float16)[:, None]
                z_adj_f16 = tl.load(ZT_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float16)[:, None]
            else:
                s_f32 = tl.load(ST_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                z_f32 = tl.load(ZT_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                s_f16 = s_f32.to(tl.float16)[:, None]
                z_adj_f16 = (z_f32 - 16.0 * s_f32).to(tl.float16)[:, None]

            # 1-instrukcyjne HFMA2: (16 + q) * s + z_adj == (q - qz) * s
            # Sekwencyjne lo -> dot -> hi -> dot zmniejsza o połowę żywe rejestry na wagi
            w_lo = (((p & 0x0F).to(tl.uint16) << 6) | BIAS_U16).to(tl.float16, bitcast=True) * s_f16 + z_adj_f16
            g_dot = tl.dot(x_even, tl.trans(w_lo), out_dtype=tl.float16)
            w_hi = (((p & 0xF0).to(tl.uint16) << 2) | BIAS_U16).to(tl.float16, bitcast=True) * s_f16 + z_adj_f16
            g_dot = tl.dot(x_odd, tl.trans(w_hi), g_dot, out_dtype=tl.float16)
            acc += g_dot.to(tl.float32)
        else:
            s = tl.load(ST_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            z = tl.load(ZT_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            x_sum = tl.sum(x_tile.to(tl.float32), axis=1)
            lo = (((p & 0x0F).to(tl.uint16) << 3) | BIAS_U16).to(tl.bfloat16, bitcast=True)
            g_dot = tl.dot(x_even, tl.trans(lo))
            hi = (((p & 0xF0).to(tl.uint16) >> 1) | BIAS_U16).to(tl.bfloat16, bitcast=True)
            g_dot = tl.dot(x_odd, tl.trans(hi), g_dot)
            z_adj = z if PRECOMPUTED_ZADJ else (z - 16.0 * s)
            acc += g_dot * s[None, :] + x_sum[:, None] * z_adj[None, :]

    if SPLIT_K == 1:
        if HAS_BIAS:
            bias = tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]
        out_val = acc.to(tl.float16 if IS_FP16 else tl.bfloat16)
        tl.store(
            Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            out_val,
            mask=mask_m[:, None] & mask_n[None, :],
        )
    else:
        tl.store(
            Out_ptr + pid_k * stride_ok + offs_m[:, None] * stride_om + offs_n[None, :],
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )


@triton.jit
def _splitk_reduce_epilogue_kernel(
    Partials_ptr, Bias_ptr, Out_ptr, N,
    stride_pk, stride_pm, stride_om,
    SPLIT_K: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK_N: tl.constexpr, IS_FP16: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    base = pid_m * stride_pm + offs_n
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(Partials_ptr + k * stride_pk + base, mask=mask_n, other=0.0)
    if HAS_BIAS:
        acc += tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    out_val = acc.to(tl.float16 if IS_FP16 else tl.bfloat16)
    tl.store(Out_ptr + pid_m * stride_om + offs_n, out_val, mask=mask_n)


def triton_w4a16_tc_gemm_fast(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    scales_t: torch.Tensor,
    zeros_adj_t: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    precomputed_zadj: bool = True,
) -> torch.Tensor:
    """Zero-copy, 100% coalesced W4A16 TC GEMM (FP16 2x TC + BF16) dla 1.5B i 7B."""
    M, K = x_2d.shape
    N = w_q.shape[0]
    assert K % GROUP_SIZE == 0

    is_fp16 = x_2d.dtype == torch.float16
    act_dtype = torch.float16 if is_fp16 else torch.bfloat16
    x_c = x_2d if (x_2d.dtype == act_dtype and x_2d.is_contiguous()) else x_2d.to(act_dtype).contiguous()

    if M <= 16:
        BLOCK_M = 16
        num_stages = 3
    elif M <= 48:
        BLOCK_M = 32
        num_stages = 3
    else:
        BLOCK_M = 64
        num_stages = 2

    num_groups = K // GROUP_SIZE
    m_tiles = triton.cdiv(M, BLOCK_M)

    if BLOCK_M == 64:
        BLOCK_N = 64
        num_warps = 4
    elif N > 4096:
        BLOCK_N = 64
        num_warps = 4
    else:
        BLOCK_N = 32
        num_warps = 2

    n_tiles = triton.cdiv(N, BLOCK_N)
    base_blocks = m_tiles * n_tiles

    if base_blocks >= 66:
        SPLIT_K = 1
    elif BLOCK_M == 64:
        target = 132 if K >= 4096 else 66
        SPLIT_K = min(max(1, (target + base_blocks - 1) // base_blocks), 3, num_groups)
    else:
        target = 264 if K >= 4096 else 132
        SPLIT_K = min(max(1, (target + base_blocks - 1) // base_blocks), 6, num_groups)

    grid = (m_tiles, n_tiles, SPLIT_K)

    if SPLIT_K == 1:
        out = torch.empty((M, N), device=x_2d.device, dtype=act_dtype)
        _w4a16_tc_gemm_coalesced_kernel[grid](
            x_c, w_q, scales_t, zeros_adj_t,
            bias if bias is not None else out, out,
            M, N, K, x_c.stride(0), 0, out.stride(0),
            HAS_BIAS=(bias is not None), SPLIT_K=1, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            IS_FP16=is_fp16, PRECOMPUTED_ZADJ=precomputed_zadj,
            num_warps=num_warps, num_stages=num_stages,
        )
        return out

    partials = torch.empty((SPLIT_K, M, N), device=x_2d.device, dtype=torch.float32)
    _w4a16_tc_gemm_coalesced_kernel[grid](
        x_c, w_q, scales_t, zeros_adj_t, partials, partials,
        M, N, K, x_c.stride(0), partials.stride(0), partials.stride(1),
        HAS_BIAS=False, SPLIT_K=SPLIT_K, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        IS_FP16=is_fp16, PRECOMPUTED_ZADJ=precomputed_zadj,
        num_warps=num_warps, num_stages=num_stages,
    )
    out = torch.empty((M, N), device=x_2d.device, dtype=act_dtype)
    RED_BN = 512
    _splitk_reduce_epilogue_kernel[(triton.cdiv(N, RED_BN), M)](
        partials, bias if bias is not None else out, out,
        N, partials.stride(0), partials.stride(1), out.stride(0),
        SPLIT_K=SPLIT_K, HAS_BIAS=(bias is not None), BLOCK_N=RED_BN, IS_FP16=is_fp16,
        num_warps=4,
    )
    return out


def triton_w4a16_tc_gemm(
    x_2d: torch.Tensor,
    w_q: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    scales_t: torch.Tensor | None = None,
    zeros_t: torch.Tensor | None = None,
) -> torch.Tensor:
    st = scales_t if scales_t is not None else scales.t().contiguous()
    zt = zeros_t if zeros_t is not None else zeros.t().contiguous()
    return triton_w4a16_tc_gemm_fast(x_2d, w_q, st, zt, bias, precomputed_zadj=False)
