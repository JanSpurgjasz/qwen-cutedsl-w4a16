from functools import lru_cache
import torch
import torch.nn.functional as F
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, Uint8, Constexpr

from cutedsl_ops.w4a16_gemv import (
    GROUP_SIZE,
    quantize_w4a16_group128,
    dequantize_w4a16_group128,
    _compile_w4a16_gemv_variant,
)

PEAK_BW_GBS = 672.0


@cute.kernel
def _w4a16_gemv_mwpr_kernel(
    x: cute.Tensor,       # [K]           bf16
    w_q: cute.Tensor,     # [N, K // 2]   uint8
    scales: cute.Tensor,  # [N, K // 128] bf16
    zeros: cute.Tensor,   # [N, K // 128] bf16
    bias: cute.Tensor,    # [N]           bf16
    out: cute.Tensor,     # [N]           bf16
    has_bias: Constexpr[bool],
    warps_per_row: Constexpr[int],  # 2 lub 4 (przy 4 warpach na blok = 128 wątków)
    vec_packed: Constexpr[int],     # 8 (LDG.64) lub 4 (LDG.32 + koalescowane LDG.128 na x)
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    N = w_q.shape[0]
    vec_x = vec_packed * 2
    chunks_per_group = GROUP_SIZE // vec_x
    num_chunks = w_q.shape[1] // vec_packed

    rows_per_block = 4 // warps_per_row
    threads_per_row = warps_per_row * 32

    warp_id = tidx // 32
    lane_id = tidx % 32
    local_row = warp_id // warps_per_row
    warp_in_row = warp_id % warps_per_row
    tid_in_row = warp_in_row * 32 + lane_id
    row = bidx * rows_per_block + local_row

    smem = utils.SmemAllocator()
    s_acc = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)

    acc = Float32(0.0)
    if row < N:
        w_row = w_q[row, None]
        s_row = scales[row, None]
        z_row = zeros[row, None]

        gw_chunk = tid_in_row
        while gw_chunk < num_chunks:
            g_idx = gw_chunk // chunks_per_group
            p = cute.local_tile(w_row, (vec_packed,), (gw_chunk,)).load()
            x_vec = cute.local_tile(x, (vec_x,), (gw_chunk,)).load().to(Float32)

            xs_0 = Float32(0.0)
            xs_1 = Float32(0.0)
            for i in cutlass.range_constexpr(vec_packed):
                xs_0 = xs_0 + x_vec[2 * i]
                xs_1 = xs_1 + x_vec[2 * i + 1]
            x_sum = xs_0 + xs_1

            g0 = Float32(0.0)
            g1 = Float32(0.0)
            for i in cutlass.range_constexpr(vec_packed):
                b = Int32(p[i])
                g0 = g0 + x_vec[2 * i] * Float32(b & 15)
                g1 = g1 + x_vec[2 * i + 1] * Float32((b >> 4) & 15)

            acc = (
                acc
                + (g0 + g1) * Float32(s_row[g_idx])
                + x_sum * Float32(z_row[g_idx])
            )
            gw_chunk = gw_chunk + threads_per_row

        for offset in cutlass.range_constexpr(5):
            shift = 16 >> offset
            acc = acc + cute.arch.shuffle_sync_bfly(acc, shift)

    if lane_id == 0:
        s_acc[warp_id] = acc
    cute.arch.sync_threads()

    if lane_id == 0:
        if warp_in_row == 0:
            if row < N:
                total = Float32(0.0)
                for w in cutlass.range_constexpr(warps_per_row):
                    total = total + s_acc[local_row * warps_per_row + w]
                if cutlass.const_expr(has_bias):
                    total = total + Float32(bias[row])
                out[row] = BFloat16(total)


@cute.jit
def _launch_w4a16_gemv_mwpr(
    x: cute.Tensor, w_q: cute.Tensor, scales: cute.Tensor, zeros: cute.Tensor,
    bias: cute.Tensor, out: cute.Tensor, stream,
    has_bias: Constexpr[bool],
    warps_per_row: Constexpr[int],
    vec_packed: Constexpr[int],
):
    rows_per_block = 4 // warps_per_row
    grid_x = (w_q.shape[0] + rows_per_block - 1) // rows_per_block
    _w4a16_gemv_mwpr_kernel(
        x, w_q, scales, zeros, bias, out, has_bias, warps_per_row, vec_packed
    ).launch(
        grid=(grid_x, 1, 1), block=(128, 1, 1), smem=64, stream=stream
    )


@lru_cache(maxsize=16)
def compile_mwpr(has_bias: bool, warps_per_row: int, vec_packed: int):
    n = cute.sym_int()
    k = cute.sym_int(divisibility=GROUP_SIZE)
    k_half = cute.sym_int(divisibility=GROUP_SIZE // 2)
    k_groups = cute.sym_int()
    f_x = cute.runtime.make_fake_compact_tensor(BFloat16, (k,), assumed_align=16)
    f_w = cute.runtime.make_fake_compact_tensor(Uint8, (n, k_half), stride_order=(1, 0), assumed_align=16)
    f_s = cute.runtime.make_fake_compact_tensor(BFloat16, (n, k_groups), stride_order=(1, 0), assumed_align=2)
    f_z = cute.runtime.make_fake_compact_tensor(BFloat16, (n, k_groups), stride_order=(1, 0), assumed_align=2)
    f_b = cute.runtime.make_fake_compact_tensor(BFloat16, (n,), assumed_align=16)
    f_o = cute.runtime.make_fake_compact_tensor(BFloat16, (n,), assumed_align=16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        _launch_w4a16_gemv_mwpr, f_x, f_w, f_s, f_z, f_b, f_o, stream,
        has_bias, warps_per_row, vec_packed, options="--enable-tvm-ffi",
    )


torch.manual_seed(0)

# 1. Weryfikacja numeryczna
print("=== 1. Weryfikacja numeryczna (BF16 ULP) ===")
for name, N, K, use_bias in [("qkv", 2048, 1536, True), ("o_proj", 1536, 1536, False), ("down", 1536, 8960, False)]:
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    b = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.02 if use_bias else None
    wq, sc, zr = quantize_w4a16_group128(w)
    x = torch.randn(K, device="cuda", dtype=torch.bfloat16)
    ref = F.linear(x.unsqueeze(0), dequantize_w4a16_group128(wq, sc, zr), b).squeeze(0)
    for wpr in (2, 4):
        for vp in (8, 4):
            fn = compile_mwpr(use_bias, wpr, vp)
            out = torch.empty(N, device="cuda", dtype=torch.bfloat16)
            fn(x, wq, sc, zr, b if use_bias else out, out)
            max_diff = (out.float() - ref.float()).abs().max().item()
            assert torch.allclose(out, ref, atol=4e-2, rtol=2e-2), f"FAIL {wpr}wpr v{vp} on {name}: max_diff={max_diff}"
print("OK — wszystkie warianty MWPR przechodzą torch.allclose.\n")

# 2. Alokacja 113 odrębnych warstw Cold-L2 (~820 MB)
layer_specs = [
    ("qkv",     2048,  1536, True),
    ("o_proj",  1536,  1536, False),
    ("gate_up", 17920, 1536, False),
    ("down",    1536,  8960, False),
]
all_layers = []
by_type = {k: [] for k in ("qkv", "o_proj", "gate_up", "down", "lm_head")}

def make_layer(name, N, K, use_bias):
    wq = torch.randint(0, 256, (N, K // 2), device="cuda", dtype=torch.uint8)
    sc = torch.randn(N, K // 128, device="cuda", dtype=torch.bfloat16) * 0.01
    zr = torch.randn(N, K // 128, device="cuda", dtype=torch.bfloat16) * 0.01
    b = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.01 if use_bias else None
    x = torch.randn(K, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(N, device="cuda", dtype=torch.bfloat16)
    nbytes = wq.numel() + (sc.numel() + zr.numel()) * 2 + x.numel() * 2 + out.numel() * 2
    item = (name, N, K, use_bias, x, wq, sc, zr, b, out, nbytes)
    all_layers.append(item)
    by_type[name].append(item)

for _ in range(28):
    for spec in layer_specs:
        make_layer(*spec)
make_layer("lm_head", 151936, 1536, False)

def get_fn(policy, N, K, use_bias):
    if N > 4096:
        return _compile_w4a16_gemv_variant(use_bias, 4, 2, 8, False)
    if policy == "1r2w_v8":
        return _compile_w4a16_gemv_variant(use_bias, 2, 1, 8, False)
    if policy == "2wpr_v8":
        return compile_mwpr(use_bias, 2, 8)
    if policy == "2wpr_v4":
        return compile_mwpr(use_bias, 2, 4)
    if policy == "4wpr_v8":
        return compile_mwpr(use_bias, 4, 8)
    if policy == "4wpr_v4":
        return compile_mwpr(use_bias, 4, 4)
    if policy == "hybrid_k_v8":
        return compile_mwpr(use_bias, 4 if K >= 4096 else 2, 8)
    if policy == "hybrid_k_mix":
        return compile_mwpr(use_bias, 4, 8) if K >= 4096 else compile_mwpr(use_bias, 2, 4)

def bench_graph(items, policy, iters=60):
    calls = []
    for name, N, K, use_bias, x, wq, sc, zr, b, out, nbytes in items:
        fn = get_fn(policy, N, K, use_bias)
        calls.append((fn, x, wq, sc, zr, b if use_bias else out, out))
    for fn, x, wq, sc, zr, b, out in calls:
        fn(x, wq, sc, zr, b, out)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for fn, x, wq, sc, zr, b, out in calls:
            fn(x, wq, sc, zr, b, out)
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
    bw = (sum(it[-1] for it in items) / 1e9) / (ms / 1e3)
    return ms, bw

policies = [
    ("Krok 1 (1r2w vec8)",      "1r2w_v8"),
    ("MWPR 2wpr vec8",          "2wpr_v8"),
    ("MWPR 2wpr vec4",          "2wpr_v4"),
    ("MWPR 4wpr vec8",          "4wpr_v8"),
    ("MWPR 4wpr vec4",          "4wpr_v4"),
    ("Hybrid K (2w/4w vec8)",   "hybrid_k_v8"),
    ("Hybrid K (2w-v4 / 4w-v8)","hybrid_k_mix"),
]

print(f"{'Wariant':<26} | {'qkv':>6} | {'o_proj':>6} | {'down':>6} | {'ALL (ms)':>8} | {'ALL GB/s (%SOL)':>16}")
print("-" * 86)
for label, pol in policies:
    _, bw_qkv = bench_graph(by_type["qkv"], pol)
    _, bw_o   = bench_graph(by_type["o_proj"], pol)
    _, bw_dn  = bench_graph(by_type["down"], pol)
    ms_all, bw_all = bench_graph(all_layers, pol)
    sol = 100.0 * bw_all / PEAK_BW_GBS
    print(f"{label:<26} | {bw_qkv:>6.1f} | {bw_o:>6.1f} | {bw_dn:>6.1f} | {ms_all:>8.3f} | {bw_all:>7.1f} ({sol:>4.1f}%)")
