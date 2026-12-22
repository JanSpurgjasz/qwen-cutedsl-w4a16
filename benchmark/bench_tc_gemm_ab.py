import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from cutedsl_ops.w4a16_gemv import quantize_w4a16_group128, dequantize_w4a16_group128
from cutedsl_ops.w4a16_tc_gemm import (
    _w4a16_tc_gemm_final_kernel,
    _splitk_reduce_epilogue_kernel,
    triton_w4a16_tc_gemm,
)

PEAK_BW_GBS = 672.0


@triton.jit
def _tc_gemm_interleave_kernel(
    X_ptr, W_ptr, ST_ptr, ZT_ptr, Bias_ptr, Out_ptr,
    M, N, K, stride_xm, stride_ok, stride_om,
    HAS_BIAS: tl.constexpr, SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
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
    BIAS_U16 = tl.full((), 0x4180, tl.uint16)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for g in range(g_start, g_end):
        p = tl.load(
            W_ptr + offs_n[:, None] * K_half + g * 64 + offs_b[None, :],
            mask=mask_n[:, None], other=0, eviction_policy="evict_first",
        )
        s = tl.load(ST_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        z = tl.load(ZT_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)

        x_tile = tl.load(
            X_ptr + offs_m[:, None] * stride_xm + (g * 128 + offs_k[None, :]),
            mask=mask_m[:, None], other=0.0, eviction_policy="evict_last",
        ).to(tl.bfloat16)

        x_sum = tl.sum(x_tile.to(tl.float32), axis=1)

        lo = (((p & 0x0F).to(tl.uint16) << 3) | BIAS_U16).to(tl.bfloat16, bitcast=True)
        hi = (((p & 0xF0).to(tl.uint16) >> 1) | BIAS_U16).to(tl.bfloat16, bitcast=True)
        w_bf16 = tl.interleave(lo, hi)

        g_dot = tl.dot(x_tile, tl.trans(w_bf16))

        z_adj = z - 16.0 * s
        acc += g_dot * s[None, :] + x_sum[:, None] * z_adj[None, :]

    if SPLIT_K == 1:
        if HAS_BIAS:
            bias = tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]
        tl.store(
            Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :],
        )
    else:
        tl.store(
            Out_ptr + pid_k * stride_ok + offs_m[:, None] * stride_om + offs_n[None, :],
            acc, mask=mask_m[:, None] & mask_n[None, :],
        )


@triton.jit
def _tc_gemm_wtrans_kernel(
    X_ptr, W_ptr, ST_ptr, ZT_ptr, Bias_ptr, Out_ptr,
    M, N, K, stride_xm, stride_ok, stride_om,
    HAS_BIAS: tl.constexpr, SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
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
    BIAS_U16 = tl.full((), 0x4180, tl.uint16)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for g in range(g_start, g_end):
        # Bezpośredni odczyt w kształcie [64, BLOCK_N] -> zero tl.trans przed tl.dot
        p_t = tl.load(
            W_ptr + offs_n[None, :] * K_half + g * 64 + offs_b[:, None],
            mask=mask_n[None, :], other=0, eviction_policy="evict_first",
        )
        s = tl.load(ST_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        z = tl.load(ZT_ptr + g * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)

        x_tile = tl.load(
            X_ptr + offs_m[:, None] * stride_xm + (g * 128 + offs_k[None, :]),
            mask=mask_m[:, None], other=0.0, eviction_policy="evict_last",
        ).to(tl.bfloat16)

        x_even, x_odd = tl.split(tl.reshape(x_tile, (BLOCK_M, 64, 2)))
        x_sum = tl.sum(x_even.to(tl.float32) + x_odd.to(tl.float32), axis=1)

        lo_t = (((p_t & 0x0F).to(tl.uint16) << 3) | BIAS_U16).to(tl.bfloat16, bitcast=True)
        hi_t = (((p_t & 0xF0).to(tl.uint16) >> 1) | BIAS_U16).to(tl.bfloat16, bitcast=True)

        g_dot = tl.dot(x_even, lo_t)
        g_dot = tl.dot(x_odd, hi_t, g_dot)

        z_adj = z - 16.0 * s
        acc += g_dot * s[None, :] + x_sum[:, None] * z_adj[None, :]

    if SPLIT_K == 1:
        if HAS_BIAS:
            bias = tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]
        tl.store(
            Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :],
        )
    else:
        tl.store(
            Out_ptr + pid_k * stride_ok + offs_m[:, None] * stride_om + offs_n[None, :],
            acc, mask=mask_m[:, None] & mask_n[None, :],
        )


def run_variant(x, wq, st, zt, b, cfg):
    M, K = x.shape
    N = wq.shape[0]
    BLOCK_M = 16
    num_groups = K // 128
    m_tiles = triton.cdiv(M, BLOCK_M)

    if N <= 4096:
        BLOCK_N = cfg.get("bn_small", 32)
        base_sk = cfg["sk_long"] if K >= 4096 else cfg["sk_short"]
        if cfg.get("adaptive_sk", False):
            SPLIT_K = max(1, (base_sk + m_tiles - 1) // m_tiles)
        else:
            SPLIT_K = base_sk
        SPLIT_K = min(SPLIT_K, num_groups)
    elif N <= 32768:
        BLOCK_N = cfg.get("bn_mid", 32)
        SPLIT_K = 1
    else:
        BLOCK_N = 64
        SPLIT_K = 1

    kernel = cfg["kernel"]
    nw = cfg["num_warps"]
    ns = cfg["num_stages"]
    red_bn = cfg.get("red_bn", 128)
    grid = (m_tiles, triton.cdiv(N, BLOCK_N), SPLIT_K)

    if SPLIT_K == 1:
        out = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
        kernel[grid](
            x, wq, st, zt, b if b is not None else out, out,
            M, N, K, x.stride(0), 0, out.stride(0),
            HAS_BIAS=(b is not None), SPLIT_K=1, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=nw, num_stages=ns,
        )
        return out

    partials = torch.empty((SPLIT_K, M, N), device=x.device, dtype=torch.float32)
    kernel[grid](
        x, wq, st, zt, partials, partials,
        M, N, K, x.stride(0), partials.stride(0), partials.stride(1),
        HAS_BIAS=False, SPLIT_K=SPLIT_K, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        num_warps=nw, num_stages=ns,
    )
    out = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    _splitk_reduce_epilogue_kernel[(triton.cdiv(N, red_bn), M)](
        partials, b if b is not None else out, out,
        N, partials.stride(0), partials.stride(1), out.stride(0),
        SPLIT_K=SPLIT_K, HAS_BIAS=(b is not None), BLOCK_N=red_bn, num_warps=4,
    )
    return out


variants = [
    ("0. Baseline (sk4/2, s3, w4)",    dict(kernel=_w4a16_tc_gemm_final_kernel, sk_long=4,  sk_short=2, num_stages=3, num_warps=4, adaptive_sk=False, red_bn=128)),
    ("1. Higher SK (sk7/4, s3, adapt)",dict(kernel=_w4a16_tc_gemm_final_kernel, sk_long=7,  sk_short=4, num_stages=3, num_warps=4, adaptive_sk=True,  red_bn=512)),
    ("2. Higher SK (sk10/4, s3, adp)", dict(kernel=_w4a16_tc_gemm_final_kernel, sk_long=10, sk_short=4, num_stages=3, num_warps=4, adaptive_sk=True,  red_bn=512)),
    ("3. Stages=2 (sk7/4, s2, w4)",    dict(kernel=_w4a16_tc_gemm_final_kernel, sk_long=7,  sk_short=4, num_stages=2, num_warps=4, adaptive_sk=True,  red_bn=512)),
    ("4. Stages=2 + w2 (sk7/4, s2)",   dict(kernel=_w4a16_tc_gemm_final_kernel, sk_long=7,  sk_short=4, num_stages=2, num_warps=2, adaptive_sk=True,  red_bn=512)),
    ("5. Interleave (1dot, sk7/4, s2)",dict(kernel=_tc_gemm_interleave_kernel,  sk_long=7,  sk_short=4, num_stages=2, num_warps=4, adaptive_sk=True,  red_bn=512)),
    ("6. Interleave (1dot, sk7/4, s3)",dict(kernel=_tc_gemm_interleave_kernel,  sk_long=7,  sk_short=4, num_stages=3, num_warps=4, adaptive_sk=True,  red_bn=512)),
    ("7. W-trans load (sk7/4, s2, w4)",dict(kernel=_tc_gemm_wtrans_kernel,      sk_long=7,  sk_short=4, num_stages=2, num_warps=4, adaptive_sk=True,  red_bn=512)),
    ("8. W-trans load (sk7/4, s3, w4)",dict(kernel=_tc_gemm_wtrans_kernel,      sk_long=7,  sk_short=4, num_stages=3, num_warps=4, adaptive_sk=True,  red_bn=512)),
    ("9. W-trans + BN64_mid (s2, w4)", dict(kernel=_tc_gemm_wtrans_kernel,      sk_long=7,  sk_short=4, num_stages=2, num_warps=4, adaptive_sk=True,  red_bn=512, bn_mid=64)),
]

torch.manual_seed(0)
print("=== 1. Weryfikacja numeryczna (M=8, 16, 32) ===")
for name, N, K, use_b in [("qkv", 2048, 1536, True), ("down", 1536, 8960, False), ("gate_up", 17920, 1536, False)]:
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    b = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.02 if use_b else None
    wq, sc, zr = quantize_w4a16_group128(w)
    st, zt = sc.t().contiguous(), zr.t().contiguous()
    w_deq = dequantize_w4a16_group128(wq, sc, zr)
    for M in (8, 16, 32):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        ref = F.linear(x, w_deq, b)
        for vname, cfg in variants:
            out = run_variant(x, wq, st, zt, b, cfg)
            if not torch.allclose(out, ref, atol=4e-2, rtol=2e-2):
                diff = (out.float() - ref.float()).abs().max().item()
                raise AssertionError(f"FAIL {vname} on {name} M={M}: max_diff={diff:.4f}")
print("OK — wszystkie warianty przechodzą torch.allclose.\n")

print("=== 2. Alokacja 113 odrębnych warstw Cold-L2 (~820 MB) ===")
layer_specs = [
    ("qkv",     2048,  1536, True),
    ("o_proj",  1536,  1536, False),
    ("gate_up", 17920, 1536, False),
    ("down",    1536,  8960, False),
]
all_layers = []
by_type = {k: [] for k in ("qkv", "o_proj", "gate_up", "down", "lm_head")}

def make_layer(name, N, K, use_b):
    wq = torch.randint(0, 256, (N, K // 2), device="cuda", dtype=torch.uint8)
    st = torch.randn(K // 128, N, device="cuda", dtype=torch.bfloat16) * 0.01
    zt = torch.randn(K // 128, N, device="cuda", dtype=torch.bfloat16) * 0.01
    b = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.01 if use_b else None
    item = (name, N, K, wq, st, zt, b)
    all_layers.append(item)
    by_type[name].append(item)

for _ in range(28):
    for spec in layer_specs:
        make_layer(*spec)
make_layer("lm_head", 151936, 1536, False)

def bench_graph(items, M, cfg, iters=30):
    xs = [torch.randn(M, K, device="cuda", dtype=torch.bfloat16) for (_, _, K, _, _, _, _) in items]
    for x, (_, _, _, wq, st, zt, b) in zip(xs, items):
        _ = run_variant(x, wq, st, zt, b, cfg)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for x, (_, _, _, wq, st, zt, b) in zip(xs, items):
            _ = run_variant(x, wq, st, zt, b, cfg)
    torch.cuda.synchronize()

    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()

    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        g.replay()
    ev1.record()
    torch.cuda.synchronize()
    ms = ev0.elapsed_time(ev1) / iters
    total_bytes = sum(
        wq.numel() + (st.numel() + zt.numel() + M * K + M * N) * 2
        for (_, N, K, wq, st, zt, _) in items
    )
    bw = (total_bytes / 1e9) / (ms / 1e3)
    return ms, bw

for M in (8, 16, 32, 64):
    print(f"\n--- M = {M} ---")
    print(f"{'Wariant':<32} | {'down (ms)':>9} | {'gate_up':>8} | {'ALL 113 (ms)':>12} | {'ALL GB/s':>9} | {'vs Base':>8}")
    print("-" * 92)
    base_ms = None
    for vname, cfg in variants:
        ms_dn, _ = bench_graph(by_type["down"], M, cfg)
        ms_gu, _ = bench_graph(by_type["gate_up"], M, cfg)
        ms_all, bw_all = bench_graph(all_layers, M, cfg)
        if base_ms is None:
            base_ms = ms_all
        gain = (base_ms / ms_all - 1.0) * 100.0
        print(f"{vname:<32} | {ms_dn:>9.3f} | {ms_gu:>8.3f} | {ms_all:>12.3f} | {bw_all:>9.1f} | {gain:>+7.1f}%")
