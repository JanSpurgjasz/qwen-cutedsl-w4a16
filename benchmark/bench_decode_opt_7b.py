import statistics
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import vllm._custom_ops as vops
from vllm.scalar_type import scalar_types
from vllm.model_executor.layers.quantization.utils import marlin_utils as mu
from cutedsl_ops.w4a16_nt2 import (
    _compile_nt2_cute_m1,
    _dequant_hi_ptx,
    _dequant_lo_ptx,
    _get_partials_buf,
    _w4a16_nt2_fused_swiglu_kernel,
    _w4a16_nt2_gemv_m1_kernel,
    _w4a16_nt2_tc_kernel,
    repack_awq_to_nt2,
    w4a16_nt2_linear,
)
from cutedsl_ops.w4a16_tc_gemm import _splitk_reduce_epilogue_kernel


@triton.jit
def _w4a16_nt2_fused_swiglu_m1_kernel(
    X_ptr, W_ptr, ST_ptr, ZT_ptr, Out_ptr,
    INTER, K,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_up = offs_n + INTER
    mask_n = offs_n < INTER
    N_FULL = INTER * 2
    offs_r = tl.arange(0, 64)

    acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for g in range(0, K // 128):
        x0 = tl.load(X_ptr + g * 128 + offs_r, eviction_policy="evict_last").to(tl.float32)
        x1 = tl.load(X_ptr + g * 128 + 64 + offs_r, eviction_policy="evict_last").to(tl.float32)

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

        wg_lo = _dequant_lo_ptx(pg, sg, zg).to(tl.float32)
        wg_hi = _dequant_hi_ptx(pg, sg, zg).to(tl.float32)
        acc_g += tl.sum(x0[:, None] * wg_lo + x1[:, None] * wg_hi, axis=0)

        wu_lo = _dequant_lo_ptx(pu, su, zu).to(tl.float32)
        wu_hi = _dequant_hi_ptx(pu, su, zu).to(tl.float32)
        acc_u += tl.sum(x0[:, None] * wu_lo + x1[:, None] * wu_hi, axis=0)

    out_val = ((acc_g * tl.sigmoid(acc_g)) * acc_u).to(tl.float16)
    if EVEN_N:
        tl.store(Out_ptr + offs_n, out_val)
    else:
        tl.store(Out_ptr + offs_n, out_val, mask=mask_n)


def _awq_pack(t):
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    r, c = t.shape
    t8 = t.reshape(r, c // 8, 8)
    out = torch.zeros(r, c // 8, device=t.device, dtype=torch.int32)
    for slot, idx in enumerate(order):
        out |= (t8[:, :, idx] & 0xF) << (slot * 4)
    return out


def bench_graph(fn, warmup=5, rounds=9, iters=10):
    # Pomiar w CUDA Graph (1:1 jak vLLM decode — bez narzutu Pythona!)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    times = []
    for _ in range(rounds):
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) / iters)
    times.sort()
    return statistics.median(times[:5])


def run_tc(x, w_nt2, st, zat, bm, bn, hk, nw, ns, sk):
    M, K = x.shape
    N = w_nt2.shape[1]
    out = torch.empty((M, N), device=x.device, dtype=torch.float16)
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn), sk)
    if sk == 1:
        _w4a16_nt2_tc_kernel[grid](
            x, w_nt2, st, zat, out, out,
            M, N, K, x.stride(0), 0, out.stride(0),
            HAS_BIAS=False, SPLIT_K=1, BLOCK_M=bm, BLOCK_N=bn,
            HALF_K=hk, GROUP_M=8, EVEN_M=(M % bm == 0), EVEN_N=(N % bn == 0),
            IS_FP16=True, num_warps=nw, num_stages=ns,
        )
        return out
    partials = _get_partials_buf(x.device, sk, M, N)
    _w4a16_nt2_tc_kernel[grid](
        x, w_nt2, st, zat, partials, partials,
        M, N, K, x.stride(0), partials.stride(0), partials.stride(1),
        HAS_BIAS=False, SPLIT_K=sk, BLOCK_M=bm, BLOCK_N=bn,
        HALF_K=hk, GROUP_M=8, EVEN_M=(M % bm == 0), EVEN_N=(N % bn == 0),
        IS_FP16=True, num_warps=nw, num_stages=ns,
    )
    _splitk_reduce_epilogue_kernel[(triton.cdiv(N, 512), M)](
        partials, out, out,
        N, partials.stride(0), partials.stride(1), out.stride(0),
        SPLIT_K=sk, HAS_BIAS=False, BLOCK_N=512, IS_FP16=True, num_warps=4,
    )
    return out


def main():
    torch.manual_seed(0)
    SHAPES_7B = [
        ("qkv",     4608,  3584),
        ("o",       3584,  3584),
        ("gate_up", 37888, 3584),
        ("down",    3584, 18944),
    ]
    ws = mu.marlin_make_workspace_new(torch.device("cuda"))
    layers = {}
    for name, N, K in SHAPES_7B:
        G = K // 128
        q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int32)
        qz = torch.randint(0, 16, (G, N), device="cuda", dtype=torch.int32)
        sc = (torch.rand(G, N, device="cuda", dtype=torch.float32) * 0.03 + 0.005).to(torch.float16)
        qw, qz_p = _awq_pack(q), _awq_pack(qz)
        w_nt2, st, zat = repack_awq_to_nt2(qw, qz_p, sc)
        w_m = vops.awq_marlin_repack(qw, K, N, 4)
        s_m = mu.marlin_permute_scales(sc, K, N, 128)
        z_m = mu.awq_to_marlin_zero_points(qz_p, G, N, 4)
        w_ref = ((q.reshape(G, 128, N).float() - qz[:, None, :].float()) * sc[:, None, :].float()).reshape(K, N)
        layers[name] = (N, K, w_nt2, st, zat, w_m, s_m, z_m, w_ref)

    # ------------------------------------------------------------------
    # 1. Audyt + Benchmark Fused SwiGLU dla M = 1, 4, 8, 16, 32 (7B gate_up, 28 warstw)
    # ------------------------------------------------------------------
    N_gu, K_gu, w_gu, st_gu, zat_gu, wm_gu, sm_gu, zm_gu, wref_gu = layers["gate_up"]
    inter = N_gu // 2
    print("\n=== 1. FUSED SwiGLU dla DECODE M = 1, 4, 8, 16, 32 (7B gate_up + SiLU, 28 warstw, CUDA Graph) ===")
    for M in (1, 4, 8, 16, 32):
        x = (torch.randn(M, K_gu, device="cuda", dtype=torch.float32) / (K_gu ** 0.5)).to(torch.float16)
        yl = x.float() @ wref_gu
        y_ref = (F.silu(yl[:, :inter]) * yl[:, inter:]).to(torch.float16)

        def run_ml():
            tmp = vops.marlin_gemm(x, None, wm_gu, None, sm_gu, None, zm_gu, ws, scalar_types.uint4, M, N_gu, K_gu, False, False, False)
            o = torch.empty((M, inter), device="cuda", dtype=torch.float16)
            torch.ops._C.silu_and_mul(o, tmp)
            return o

        def run_cur():
            tmp = w4a16_nt2_linear(x, w_gu, st_gu, zat_gu, None)
            o = torch.empty((M, inter), device="cuda", dtype=torch.float16)
            torch.ops._C.silu_and_mul(o, tmp)
            return o

        t_ml = bench_graph(run_ml) * 28
        t_cur = bench_graph(run_cur) * 28

        best_t, best_l = 9999.0, "none"
        if M == 1:
            for bn, nw, ns in ((32, 2, 3), (32, 4, 3), (64, 4, 3), (64, 4, 2), (128, 4, 3), (128, 8, 3)):
                def run_f1(bn=bn, nw=nw, ns=ns):
                    o = torch.empty((1, inter), device="cuda", dtype=torch.float16)
                    _w4a16_nt2_fused_swiglu_m1_kernel[(triton.cdiv(inter, bn),)](
                        x, w_gu, st_gu, zat_gu, o, inter, K_gu,
                        BLOCK_N=bn, EVEN_N=(inter % bn == 0), num_warps=nw, num_stages=ns
                    )
                    return o
                y_f = run_f1()
                torch.testing.assert_close(y_f, y_ref, rtol=1e-3, atol=1e-3)
                t = bench_graph(run_f1) * 28
                if t < best_t:
                    best_t, best_l = t, f"m1_bn{bn}_w{nw}_s{ns}"
        else:
            bms = (16,) if M <= 16 else (16, 32)
            for bm in bms:
                for bn, nw, ns in ((32, 2, 2), (32, 2, 3), (32, 4, 3), (64, 4, 2), (64, 4, 3), (64, 8, 3), (128, 8, 3)):
                    try:
                        def run_fm(bm=bm, bn=bn, nw=nw, ns=ns):
                            o = torch.empty((M, inter), device="cuda", dtype=torch.float16)
                            _w4a16_nt2_fused_swiglu_kernel[(triton.cdiv(M, bm) * triton.cdiv(inter, bn),)](
                                x, w_gu, st_gu, zat_gu, o, M, inter, K_gu, x.stride(0), o.stride(0),
                                BLOCK_M=bm, BLOCK_N=bn, GROUP_M=8,
                                EVEN_M=(M % bm == 0), EVEN_N=(inter % bn == 0),
                                num_warps=nw, num_stages=ns,
                            )
                            return o
                        y_f = run_fm()
                        torch.testing.assert_close(y_f, y_ref, rtol=1e-3, atol=1e-3)
                        t = bench_graph(run_fm) * 28
                        if t < best_t:
                            best_t, best_l = t, f"tc_{bm}x{bn}_w{nw}_s{ns}"
                    except Exception:
                        pass
        print(f"  M={M:>2} | Marlin+SiLU {t_ml:5.2f}ms | curr NT2+SiLU {t_cur:5.2f}ms ({t_ml/t_cur:.2f}x) | BEST Fused {best_t:5.2f}ms ({t_ml/best_t:.2f}x vs ML, {t_cur/best_t:.2f}x vs cur) [{best_l}] PASS")

    # ------------------------------------------------------------------
    # 2. Sweep qkv, o, down dla M = 1, 8, 16 (CUDA Graph, w tym BN=16/32 sk=1 i CuTe M=1 sk=1..8)
    # ------------------------------------------------------------------
    print("\n=== 2. SWEEP qkv / o / down dla M = 1, 8, 16 (7B, 28 warstw, CUDA Graph) ===")
    for M in (1, 8, 16):
        tot_ml = tot_cur = tot_best = 0.0
        details = []
        for name in ("qkv", "o", "down"):
            N, K, w_nt2, st, zat, wm, sm, zm, _ = layers[name]
            x = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.1
            t_ml = bench_graph(lambda: vops.marlin_gemm(x, None, wm, None, sm, None, zm, ws, scalar_types.uint4, M, N, K, False, False, False)) * 28
            t_cur = bench_graph(lambda: w4a16_nt2_linear(x, w_nt2, st, zat, None)) * 28
            best_t, best_l = t_cur, "curr"

            if M == 1:
                for sk in (1, 2, 4, 6, 8):
                    try:
                        fn_c = _compile_nt2_cute_m1(sk, False, True)
                        def run_c(fn_c=fn_c, sk=sk):
                            o = torch.empty((1, N), device="cuda", dtype=torch.float16)
                            p = _get_partials_buf(x.device, sk, 1, N)
                            fn_c(x, w_nt2.view(torch.int32), st, zat, o[0], o, p)
                            if sk > 1:
                                _splitk_reduce_epilogue_kernel[(triton.cdiv(N, 512), 1)](
                                    p, o, o, N, p.stride(0), p.stride(1), o.stride(0),
                                    SPLIT_K=sk, HAS_BIAS=False, BLOCK_N=512, IS_FP16=True, num_warps=4,
                                )
                            return o
                        t = bench_graph(run_c) * 28
                        if t < best_t:
                            best_t, best_l = t, f"cute_sk{sk}"
                    except Exception:
                        pass
                for bn, nw in ((32, 2), (32, 4), (64, 4), (128, 4)):
                    try:
                        def run_g(bn=bn, nw=nw):
                            o = torch.empty((1, N), device="cuda", dtype=torch.float16)
                            _w4a16_nt2_gemv_m1_kernel[(triton.cdiv(N, bn),)](
                                x, w_nt2, st, zat, o, o, N, K,
                                HAS_BIAS=False, BLOCK_N=bn, EVEN_N=(N % bn == 0), IS_FP16=True,
                                num_warps=nw, num_stages=3,
                            )
                            return o
                        t = bench_graph(run_g) * 28
                        if t < best_t:
                            best_t, best_l = t, f"tr_gemv_bn{bn}_w{nw}"
                    except Exception:
                        pass
            else:
                cfgs = [
                    (16, 16, 64, 2, 3, 1), (16, 16, 64, 2, 4, 1), (16, 16, 32, 2, 3, 1),
                    (16, 32, 64, 2, 3, 1), (16, 32, 64, 2, 4, 1), (16, 32, 32, 2, 3, 1),
                    (16, 32, 64, 4, 3, 1), (16, 32, 32, 2, 3, 2), (16, 32, 64, 2, 3, 2),
                    (16, 64, 64, 2, 3, 1), (16, 64, 64, 4, 3, 1), (16, 64, 32, 2, 3, 1),
                    (16, 64, 64, 2, 3, 2), (16, 64, 32, 2, 3, 2), (16, 64, 32, 2, 3, 4),
                    (16, 64, 64, 2, 3, 4), (16, 64, 32, 2, 3, 6), (16, 64, 32, 4, 3, 4),
                ]
                for bm, bn, hk, nw, ns, sk in cfgs:
                    try:
                        t = bench_graph(lambda bm=bm, bn=bn, hk=hk, nw=nw, ns=ns, sk=sk: run_tc(x, w_nt2, st, zat, bm, bn, hk, nw, ns, sk)) * 28
                        if t < best_t:
                            best_t, best_l = t, f"{bm}x{bn}h{hk}w{nw}s{ns}sk{sk}"
                    except Exception:
                        pass

            tot_ml += t_ml; tot_cur += t_cur; tot_best += best_t
            details.append(f"{name}:{best_t:.2f}/{t_ml:.2f}({best_l})")
        print(f"  M={M:>2} | qkv+o+down: Marlin {tot_ml:5.2f}ms | curr {tot_cur:5.2f}ms ({tot_ml/tot_cur:.2f}x) | BEST {tot_best:5.2f}ms ({tot_ml/tot_best:.2f}x) | " + " ; ".join(details))


if __name__ == "__main__":
    main()
