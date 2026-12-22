import torch
import torch.nn.functional as F
from cutedsl_ops.w4a16_gemv import (
    quantize_w4a16_group128,
    dequantize_w4a16_group128,
    _compile_w4a16_gemv_variant,
)

PEAK_BW_GBS = 672.0
torch.manual_seed(0)

# 1. Test poprawności dla wszystkich wariantów i kształtów
variants = [
    ("Baseline (2r4w, vec8)",       dict(small=(4, 2, 8, False), large=(4, 2, 8, False))),
    ("Krok 1   (1r2w+2r4w, vec8)",  dict(small=(2, 1, 8, False), large=(4, 2, 8, False))),
    ("Krok 1+2 (+unroll2, vec8)",   dict(small=(2, 1, 8, True),  large=(4, 2, 8, False))),
    ("Krok 1+3 (vec4 coal., no-u)", dict(small=(2, 1, 4, False), large=(4, 2, 4, False))),
    ("Krok 1+2+3 (vec4 + unroll2)", dict(small=(2, 1, 4, True),  large=(4, 2, 4, False))),
    ("Mix (s:v4+u2, l:2r4w+v8)",    dict(small=(2, 1, 4, True),  large=(4, 2, 8, False))),
]

print("=== 1. Weryfikacja numeryczna (BF16 ULP) ===")
for name, N, K, use_bias in [("qkv", 2048, 1536, True), ("down", 1536, 8960, False), ("gate_up", 17920, 1536, False)]:
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    b = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.02 if use_bias else None
    wq, sc, zr = quantize_w4a16_group128(w)
    x = torch.randn(K, device="cuda", dtype=torch.bfloat16)
    ref = F.linear(x.unsqueeze(0), dequantize_w4a16_group128(wq, sc, zr), b).squeeze(0)
    for vname, cfg in variants:
        wpb, rpw, vp, u2 = cfg["small"] if N <= 4096 else cfg["large"]
        fn = _compile_w4a16_gemv_variant(use_bias, wpb, rpw, vp, u2)
        out = torch.empty(N, device="cuda", dtype=torch.bfloat16)
        fn(x, wq, sc, zr, b if use_bias else out, out)
        max_diff = (out.float() - ref.float()).abs().max().item()
        assert torch.allclose(out, ref, atol=4e-2, rtol=2e-2), f"FAIL {vname} on {name}: max_diff={max_diff}"
print("OK — wszystkie warianty i kształty przechodzą torch.allclose.\n")

# 2. Alokacja pełnego modelu Qwen2.5-1.5B (28 warstw + lm_head = 113 macierzy ~820 MB >> 48 MB L2)
print("=== 2. Alokacja 113 odrębnych warstw Cold-L2 (~820 MB) ===")
layer_specs = [
    ("qkv",     2048,  1536, True),
    ("o_proj",  1536,  1536, False),
    ("gate_up", 17920, 1536, False),
    ("down",    1536,  8960, False),
]

all_layers = []
by_type = {"qkv": [], "o_proj": [], "gate_up": [], "down": [], "lm_head": []}

def make_layer(name, N, K, use_bias):
    wq = torch.randint(0, 256, (N, K // 2), device="cuda", dtype=torch.uint8)
    sc = torch.randn(N, K // 128, device="cuda", dtype=torch.bfloat16) * 0.01
    zr = torch.randn(N, K // 128, device="cuda", dtype=torch.bfloat16) * 0.01
    b = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.01 if use_bias else None
    x = torch.randn(K, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(N, device="cuda", dtype=torch.bfloat16)
    nbytes = wq.numel() + (sc.numel() + zr.numel()) * 2 + x.numel() * 2 + out.numel() * 2
    item = (name, N, use_bias, x, wq, sc, zr, b, out, nbytes)
    all_layers.append(item)
    by_type[name].append(item)

for _ in range(28):
    for spec in layer_specs:
        make_layer(*spec)
make_layer("lm_head", 151936, 1536, False)

total_mb = sum(x[-1] for x in all_layers) / 1e6
print(f"Zaalokowano {len(all_layers)} warstw ({total_mb:.1f} MB).\n")

def bench_graph(items, cfg, iters=60):
    calls = []
    for name, N, use_bias, x, wq, sc, zr, b, out, nbytes in items:
        wpb, rpw, vp, u2 = cfg["small"] if N <= 4096 else cfg["large"]
        fn = _compile_w4a16_gemv_variant(use_bias, wpb, rpw, vp, u2)
        calls.append((fn, x, wq, sc, zr, b if use_bias else out, out))

    # Warmup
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

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        g.replay()
    ev1.record()
    torch.cuda.synchronize()

    ms = ev0.elapsed_time(ev1) / iters
    total_bytes = sum(it[-1] for it in items)
    bw = (total_bytes / 1e9) / (ms / 1e3)
    return ms, bw

print(f"{'Wariant':<30} | {'down (GB/s)':>11} | {'gate_up':>9} | {'lm_head':>9} | {'ALL 113 (ms)':>12} | {'ALL GB/s (%SOL)':>16}")
print("-" * 102)
for vname, cfg in variants:
    _, bw_down = bench_graph(by_type["down"], cfg)
    _, bw_gu = bench_graph(by_type["gate_up"], cfg)
    _, bw_lm = bench_graph(by_type["lm_head"], cfg)
    ms_all, bw_all = bench_graph(all_layers, cfg)
    sol = 100.0 * bw_all / PEAK_BW_GBS
    print(f"{vname:<30} | {bw_down:>11.1f} | {bw_gu:>9.1f} | {bw_lm:>9.1f} | {ms_all:>12.3f} | {bw_all:>7.1f} ({sol:>4.1f}%)")
