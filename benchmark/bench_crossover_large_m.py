import torch
import torch.nn.functional as F
import triton

from cutedsl_ops.w4a16_gemv import quantize_w4a16_group128, dequantize_w4a16_group128
from cutedsl_ops.w4a16_tc_gemm import (
    _w4a16_tc_gemm_final_kernel,
    _w4a16_tc_gemm_wtrans_kernel,
    _splitk_reduce_epilogue_kernel,
    triton_w4a16_tc_gemm,
)


def tc_gemm_bm64(x_2d, w_q, st, zt, bias, num_warps_small=4, num_warps_large=4):
    M, K = x_2d.shape
    N = w_q.shape[0]
    BLOCK_M = 64
    m_tiles = triton.cdiv(M, BLOCK_M)

    if N <= 4096:
        kernel = _w4a16_tc_gemm_final_kernel
        BLOCK_N = 32
        nw = num_warps_small
        base_sk = 4 if K >= 4096 else 2
        SPLIT_K = max(1, (base_sk + m_tiles - 1) // m_tiles)
    else:
        kernel = _w4a16_tc_gemm_wtrans_kernel
        BLOCK_N = 64
        nw = num_warps_large
        SPLIT_K = 1

    grid = (m_tiles, triton.cdiv(N, BLOCK_N), SPLIT_K)
    if SPLIT_K == 1:
        out = torch.empty((M, N), device=x_2d.device, dtype=torch.bfloat16)
        kernel[grid](
            x_2d, w_q, st, zt, bias if bias is not None else out, out,
            M, N, K, x_2d.stride(0), 0, out.stride(0),
            HAS_BIAS=(bias is not None), SPLIT_K=1, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=nw, num_stages=2,
        )
        return out

    partials = torch.empty((SPLIT_K, M, N), device=x_2d.device, dtype=torch.float32)
    kernel[grid](
        x_2d, w_q, st, zt, partials, partials,
        M, N, K, x_2d.stride(0), partials.stride(0), partials.stride(1),
        HAS_BIAS=False, SPLIT_K=SPLIT_K, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        num_warps=nw, num_stages=2,
    )
    out = torch.empty((M, N), device=x_2d.device, dtype=torch.bfloat16)
    RED_BN = 512
    _splitk_reduce_epilogue_kernel[(triton.cdiv(N, RED_BN), M)](
        partials, bias if bias is not None else out, out,
        N, partials.stride(0), partials.stride(1), out.stride(0),
        SPLIT_K=SPLIT_K, HAS_BIAS=(bias is not None), BLOCK_N=RED_BN, num_warps=4,
    )
    return out


torch.manual_seed(0)
# 1. Poprawność BM=64
for name, N, K, ub in [("down", 1536, 8960, False), ("gate_up", 17920, 1536, False)]:
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    wq, sc, zr = quantize_w4a16_group128(w)
    st, zt = sc.t().contiguous(), zr.t().contiguous()
    x = torch.randn(128, K, device="cuda", dtype=torch.bfloat16)
    ref = F.linear(x, dequantize_w4a16_group128(wq, sc, zr), None)
    out = tc_gemm_bm64(x, wq, st, zt, None)
    assert torch.allclose(out, ref, atol=4e-2, rtol=2e-2), f"FAIL BM64 on {name}"
print("Weryfikacja numeryczna BM=64 (M=128): OK\n")

# 2. Alokacja 113 warstw Cold-L2 (~820 MB)
specs = [("qkv", 2048, 1536, True), ("o_proj", 1536, 1536, False), ("gate_up", 17920, 1536, False), ("down", 1536, 8960, False)]
layers = []
for _ in range(28):
    for _, N, K, ub in specs:
        wq = torch.randint(0, 256, (N, K // 2), device="cuda", dtype=torch.uint8)
        sc = torch.randn(N, K // 128, device="cuda", dtype=torch.bfloat16) * 0.01
        zr = torch.randn(N, K // 128, device="cuda", dtype=torch.bfloat16) * 0.01
        st, zt = sc.t().contiguous(), zr.t().contiguous()
        b = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.01 if ub else None
        layers.append((N, K, wq, sc, zr, st, zt, b))
wq = torch.randint(0, 256, (151936, 768), device="cuda", dtype=torch.uint8)
sc = torch.randn(151936, 12, device="cuda", dtype=torch.bfloat16) * 0.01
zr = torch.randn(151936, 12, device="cuda", dtype=torch.bfloat16) * 0.01
layers.append((151936, 1536, wq, sc, zr, sc.t().contiguous(), zr.t().contiguous(), None))

def bench_mode(M, mode, iters=15):
    xs = [torch.randn(M, K, device="cuda", dtype=torch.bfloat16) for (_, K, *_) in layers]
    def run_once():
        for x, (N, K, wq, sc, zr, st, zt, b) in zip(xs, layers):
            if mode == "tc_bm32":
                _ = triton_w4a16_tc_gemm(x, wq, sc, zr, b, scales_t=st, zeros_t=zt)
            elif mode == "tc_bm64_w4":
                _ = tc_gemm_bm64(x, wq, st, zt, b, 4, 4)
            elif mode == "tc_bm64_w24":
                _ = tc_gemm_bm64(x, wq, st, zt, b, 2, 4)
            else:
                w_deq = dequantize_w4a16_group128(wq, sc, zr)
                _ = F.linear(x, w_deq, b)

    run_once()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_once()
    for _ in range(3): g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters): g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters

print(f"{'M':>5} | {'TC BM=32 (ms)':>13} | {'TC BM=64 w4':>11} | {'TC BM=64 w2/4':>13} | {'Dequant+cuBLAS':>14} | {'Zwycięzca':>14}")
print("-" * 84)
for M in (64, 128, 192, 256, 384, 512):
    t32 = bench_mode(M, "tc_bm32")
    t64a = bench_mode(M, "tc_bm64_w4")
    t64b = bench_mode(M, "tc_bm64_w24")
    tcub = bench_mode(M, "dequant_cublas")
    best_name, best_t = min(
        [("TC BM=32", t32), ("TC BM=64 w4", t64a), ("TC BM=64 w2/4", t64b), ("cuBLAS", tcub)],
        key=lambda kv: kv[1],
    )
    print(f"{M:>5} | {t32:>13.3f} | {t64a:>11.3f} | {t64b:>13.3f} | {tcub:>14.3f} | {best_name:>14}")
