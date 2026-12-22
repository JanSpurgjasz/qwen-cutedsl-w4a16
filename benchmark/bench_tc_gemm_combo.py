import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from cutedsl_ops.w4a16_gemv import quantize_w4a16_group128, dequantize_w4a16_group128
from cutedsl_ops.w4a16_tc_gemm import (
    _w4a16_tc_gemm_final_kernel,
    _splitk_reduce_epilogue_kernel,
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


def run_cfg(x, wq, st, zt, b, cfg):
    M, K = x.shape
    N = wq.shape[0]
    num_groups = K // 128

    BLOCK_M = cfg["bm_big"] if M > 16 else 16
    m_tiles = triton.cdiv(M, BLOCK_M)

    if N <= 4096:
        kernel = cfg["k_small"]
        BLOCK_N = 32
        nw, ns = cfg["nw_small"], cfg["ns_small"]
        base_sk = cfg["sk_long"] if K >= 4096 else cfg["sk_short"]
        SPLIT_K = min(max(1, (base_sk + m_tiles - 1) // m_tiles), num_groups)
    elif N <= 32768:
        kernel = cfg["k_large"]
        BLOCK_N = cfg["bn_mid"]
        nw, ns = cfg["nw_large"], cfg["ns_large"]
        SPLIT_K = 1
    else:
        kernel = cfg["k_large"]
        BLOCK_N = cfg["bn_lm"]
        nw, ns = cfg["nw_large"], cfg["ns_large"]
        SPLIT_K = 1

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
    red_bn = 512
    _splitk_reduce_epilogue_kernel[(triton.cdiv(N, red_bn), M)](
        partials, b if b is not None else out, out,
        N, partials.stride(0), partials.stride(1), out.stride(0),
        SPLIT_K=SPLIT_K, HAS_BIAS=(b is not None), BLOCK_N=red_bn, num_warps=4,
    )
    return out


configs = [
    ("0. Old Baseline (BM16,BN32,w4,s3)", dict(k_small=_w4a16_tc_gemm_final_kernel, k_large=_w4a16_tc_gemm_final_kernel, bm_big=16, bn_mid=32, bn_lm=64,  nw_small=4, ns_small=3, nw_large=4, ns_large=3, sk_long=4,  sk_short=2)),
    ("1. Combo W-row (s:w2s2, l:BN64w4s2)", dict(k_small=_w4a16_tc_gemm_final_kernel, k_large=_w4a16_tc_gemm_final_kernel, bm_big=16, bn_mid=64, bn_lm=64,  nw_small=2, ns_small=2, nw_large=4, ns_large=2, sk_long=7,  sk_short=4)),
    ("2. Combo W-trn (s:w2s2, l:BN64w4s2)", dict(k_small=_w4a16_tc_gemm_final_kernel, k_large=_tc_gemm_wtrans_kernel,      bm_big=16, bn_mid=64, bn_lm=64,  nw_small=2, ns_small=2, nw_large=4, ns_large=2, sk_long=7,  sk_short=4)),
    ("3. Combo W-row (sk10/4, l:BN64w4s3)", dict(k_small=_w4a16_tc_gemm_final_kernel, k_large=_w4a16_tc_gemm_final_kernel, bm_big=16, bn_mid=64, bn_lm=64,  nw_small=2, ns_small=2, nw_large=4, ns_large=3, sk_long=10, sk_short=4)),
    ("4. Combo W-trn (sk10/4, lm:BN128)",   dict(k_small=_w4a16_tc_gemm_final_kernel, k_large=_tc_gemm_wtrans_kernel,      bm_big=16, bn_mid=64, bn_lm=128, nw_small=2, ns_small=2, nw_large=4, ns_large=2, sk_long=10, sk_short=4)),
    ("5. BM32(M>16) W-row (s:w2s2,l:w4s2)", dict(k_small=_w4a16_tc_gemm_final_kernel, k_large=_w4a16_tc_gemm_final_kernel, bm_big=32, bn_mid=64, bn_lm=64,  nw_small=2, ns_small=2, nw_large=4, ns_large=2, sk_long=7,  sk_short=4)),
    ("6. BM32(M>16) W-trn (s:w2s2,l:w4s2)", dict(k_small=_w4a16_tc_gemm_final_kernel, k_large=_tc_gemm_wtrans_kernel,      bm_big=32, bn_mid=64, bn_lm=64,  nw_small=2, ns_small=2, nw_large=4, ns_large=2, sk_long=7,  sk_short=4)),
    ("7. BM32(M>16) W-row (all w4s2)",      dict(k_small=_w4a16_tc_gemm_final_kernel, k_large=_w4a16_tc_gemm_final_kernel, bm_big=32, bn_mid=64, bn_lm=64,  nw_small=4, ns_small=2, nw_large=4, ns_large=2, sk_long=7,  sk_short=4)),
]

torch.manual_seed(0)
# Weryfikacja numeryczna
for name, N, K, ub in [("qkv", 2048, 1536, True), ("down", 1536, 8960, False), ("gate_up", 17920, 1536, False)]:
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    b = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.02 if ub else None
    wq, sc, zr = quantize_w4a16_group128(w)
    st, zt = sc.t().contiguous(), zr.t().contiguous()
    ref32 = F.linear(x32 := torch.randn(32, K, device="cuda", dtype=torch.bfloat16), dequantize_w4a16_group128(wq, sc, zr), b)
    for cname, cfg in configs:
        out = run_cfg(x32, wq, st, zt, b, cfg)
        assert torch.allclose(out, ref32, atol=4e-2, rtol=2e-2), f"FAIL {cname} on {name}"
print("Weryfikacja numeryczna (M=32): OK\n")

# Alokacja 113 warstw Cold-L2 (~820 MB)
specs = [("qkv", 2048, 1536, True), ("o_proj", 1536, 1536, False), ("gate_up", 17920, 1536, False), ("down", 1536, 8960, False)]
all_layers = []
by_type = {k: [] for k in ("qkv", "o_proj", "gate_up", "down", "lm_head")}
for _ in range(28):
    for name, N, K, ub in specs:
        wq = torch.randint(0, 256, (N, K // 2), device="cuda", dtype=torch.uint8)
        st = torch.randn(K // 128, N, device="cuda", dtype=torch.bfloat16) * 0.01
        zt = torch.randn(K // 128, N, device="cuda", dtype=torch.bfloat16) * 0.01
        b = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.01 if ub else None
        it = (name, N, K, wq, st, zt, b)
        all_layers.append(it); by_type[name].append(it)
wq = torch.randint(0, 256, (151936, 768), device="cuda", dtype=torch.uint8)
st = torch.randn(12, 151936, device="cuda", dtype=torch.bfloat16) * 0.01
zt = torch.randn(12, 151936, device="cuda", dtype=torch.bfloat16) * 0.01
it = ("lm_head", 151936, 1536, wq, st, zt, None)
all_layers.append(it); by_type["lm_head"].append(it)

# Rozgrzewka zegara GPU
_tmp = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
for _ in range(20): _tmp = _tmp @ _tmp
torch.cuda.synchronize(); del _tmp

def bench_graph(items, M, cfg, iters=30):
    xs = [torch.randn(M, K, device="cuda", dtype=torch.bfloat16) for (_, _, K, _, _, _, _) in items]
    for x, (_, _, _, wq, st, zt, b) in zip(xs, items):
        run_cfg(x, wq, st, zt, b, cfg)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for x, (_, _, _, wq, st, zt, b) in zip(xs, items):
            run_cfg(x, wq, st, zt, b, cfg)
    for _ in range(5): g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters): g.replay()
    e1.record()
    torch.cuda.synchronize()
    ms = e0.elapsed_time(e1) / iters
    nbytes = sum(wq.numel() + (st.numel() + zt.numel() + M * K + M * N) * 2 for (_, N, K, wq, st, zt, _) in items)
    return ms, (nbytes / 1e9) / (ms / 1e3)

for M in (8, 16, 32, 64):
    print(f"\n--- M = {M} ---")
    print(f"{'Konfiguracja':<36} | {'down':>6} | {'gate_up':>7} | {'lm_head':>7} | {'ALL (ms)':>8} | {'GB/s':>6} | {'vs Base':>8}")
    print("-" * 96)
    base_ms = None
    for cname, cfg in configs:
        if M <= 16 and cfg["bm_big"] == 32:
            continue
        ms_dn, _ = bench_graph(by_type["down"], M, cfg)
        ms_gu, _ = bench_graph(by_type["gate_up"], M, cfg)
        ms_lm, _ = bench_graph(by_type["lm_head"], M, cfg)
        ms_all, bw = bench_graph(all_layers, M, cfg)
        if base_ms is None: base_ms = ms_all
        gain = (base_ms / ms_all - 1.0) * 100.0
        print(f"{cname:<36} | {ms_dn:>6.3f} | {ms_gu:>7.3f} | {ms_lm:>7.3f} | {ms_all:>8.3f} | {bw:>6.1f} | {gain:>+7.1f}%")
