import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "xtick.color": "#c9d1d9",
    "ytick.color": "#c9d1d9",
    "text.color": "#e6edf3",
    "grid.color": "#21262d",
    "grid.linestyle": "--",
    "font.size": 10,
})


def _to_map(section, key_names):
    out = {}
    if isinstance(section, list):
        for item in section:
            k = str(next(item[kn] for kn in key_names if kn in item))
            v = next(item[vn] for vn in ("tok_s", "prefill_tok_s", "decode_tok_s", "throughput_tok_s") if vn in item)
            out[k] = float(v)
    elif isinstance(section, dict):
        for k, v in section.items():
            kk = str(k).replace("B=", "")
            if isinstance(v, dict):
                val = next(
                    (v[vn] for vn in ("tok_s", "decode_tok_s", "prefill_tok_s", "throughput_tok_s") if vn in v),
                    next(val for k2, val in v.items() if isinstance(val, (int, float)) and "tok_s" in k2.lower()),
                )
                out[kk] = float(val)
            else:
                out[kk] = float(v)
    return out


# ==============================================================================
# WYKRES 1: SM 8.9 Roofline Plot (RTX 4070 Ti Super) z dokładnych pomiarów NCU
# ==============================================================================
def make_roofline():
    fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=300)

    # Sprzętowe sufity RTX 4070 Ti Super (66 SMs, 2.61 GHz boost, 16 GB GDDR6X)
    bw_theo = 672.0      # GB/s theoretical GDDR6X
    bw_meas = 621.2      # GB/s measured DRAM copy SoL
    tc_fp32_acc = 88.2   # TFLOPS GeForce Ada 50% FP32-accum TC ceiling (@ 2.61 GHz)
    tc_fp16_acc = 176.4  # TFLOPS GeForce Ada FP16-accum TC ceiling (@ 2.61 GHz)

    ai_grid = np.logspace(0, 4, 600)
    roof_fp16_meas = np.minimum(ai_grid * bw_meas / 1000.0, tc_fp16_acc)
    roof_fp16_theo = np.minimum(ai_grid * bw_theo / 1000.0, tc_fp16_acc)
    roof_fp32_meas = np.minimum(ai_grid * bw_meas / 1000.0, tc_fp32_acc)

    ax.loglog(ai_grid, roof_fp16_theo, color="#58a6ff", ls=":", lw=1.4, alpha=0.65,
              label="Theoretical GDDR6X (672 GB/s) → FP16-accum TC (176.4 TFLOPS)")
    ax.loglog(ai_grid, roof_fp16_meas, color="#58a6ff", lw=2.3,
              label="Measured Copy SoL (621.2 GB/s) → FP16-accum TC Roof")
    ax.loglog(ai_grid, roof_fp32_meas, color="#f85149", ls="--", lw=2.0,
              label="GeForce Ada FP32-accum TC Limit (~88.2 TFLOPS @ 2.61 GHz)")

    # Strefa przebicia limitu FP32-accum Ada (88.2 -> 176.4 TFLOPS)
    ridge_fp32 = tc_fp32_acc / (bw_meas / 1000.0)
    mask_zone = ai_grid >= ridge_fp32
    ax.fill_between(
        ai_grid[mask_zone],
        roof_fp32_meas[mask_zone],
        roof_fp16_meas[mask_zone],
        color="#3fb950", alpha=0.09,
        label="Unlocked by NT2 (FP16 inner accum within K=128 + FP32 outer)",
    )

    # Dokładne punkty z audytu NCU (scratch/audit_all_kernels_ncu.py)
    def calc_point(M, N, K, us, fused_out=False):
        flops = 2.0 * M * N * K
        w_bytes = (K / 2.0) * N + 2.0 * (K / 128.0) * N * 2.0
        out_n = N / 2.0 if fused_out else N
        tot_bytes = w_bytes + 2.0 * M * K + 2.0 * M * out_n
        ai = flops / tot_bytes
        tflops = flops / (us * 1e-6) / 1e12
        return ai, tflops

    # Trajektoria down_proj (N=3584, K=18944) od M=1 do M=2048
    down_pts = [
        (1,    59.81, "M=1\n(603 GB/s)"),
        (8,    62.27, "M=8"),
        (16,   63.94, "M=16"),
        (32,   78.08, "M=32"),
        (64,  107.81, "M=64"),
        (2048, 2376.86, "M=2048 down\n(117.0 TF)"),
    ]
    dx, dy = [], []
    for M, us, _ in down_pts:
        ai, tf = calc_point(M, 3584, 18944, us, fused_out=False)
        dx.append(ai); dy.append(tf)
    ax.loglog(dx, dy, "-o", color="#3fb950", lw=2.2, ms=7.5, zorder=5,
              label="CuTeDSL-AWQ `down_proj` (NCU cold DRAM, M=1→2048)")

    # Punkty Fused SwiGLU gate_up (N=37888, K=3584) + M=2048 qkv/o
    gu_pts = [
        (32,   144.67, True,  "M=32 fsw"),
        (64,   211.30, True,  "M=64 fsw"),
        (2048, 4554.62, True, "M=2048 Fused SwiGLU\n(122.1 TF)"),
    ]
    gx, gy = [], []
    for M, us, fo, _ in gu_pts:
        ai, tf = calc_point(M, 37888, 3584, us, fused_out=fo)
        gx.append(ai); gy.append(tf)
    ax.loglog(gx, gy, "-s", color="#a371f7", lw=2.0, ms=7.5, zorder=6,
              label="CuTeDSL-AWQ `gate_up` Fused SwiGLU (M=32→2048)")

    # qkv & o @ M=2048
    qkv_ai, qkv_tf = calc_point(2048, 4608, 3584, 594.66)
    o_ai, o_tf = calc_point(2048, 3584, 3584, 466.24)
    ax.scatter([qkv_ai, o_ai], [qkv_tf, o_tf], marker="D", s=62, color="#f2cc60", zorder=6,
               label="CuTeDSL-AWQ `qkv` / `o` @ M=2048 (113.8 / 112.8 TF)")

    # Etykiety kluczowych punktów (czytelne offsety bez nachodzenia)
    ax.annotate("M=1 down (CuTe v2)\n603 GB/s (97% copy SoL)",
                xy=(dx[0], dy[0]), xytext=(1.55, 6.2),
                arrowprops=dict(arrowstyle="->", color="#7ee787", lw=1.3),
                fontsize=8.6, color="#7ee787", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#0d1117", edgecolor="#3fb950", alpha=0.9))
    ax.annotate("M=8", (dx[1], dy[1]), textcoords="offset points", xytext=(7, -14), fontsize=8.2, color="#7ee787")
    ax.annotate("M=16", (dx[2], dy[2]), textcoords="offset points", xytext=(7, -13), fontsize=8.2, color="#7ee787")
    ax.annotate("M=32", (dx[3], dy[3]), textcoords="offset points", xytext=(8, -10), fontsize=8.2, color="#7ee787")
    ax.annotate("M=64\n(64×128 sk=4)", (dx[4], dy[4]), textcoords="offset points", xytext=(10, -14), fontsize=8.2, color="#7ee787")

    ax.annotate("M=2048 Fused SwiGLU\n122.1 TFLOPS (+38% > Ada FP32 limit)",
                xy=(gx[-1], gy[-1]), xytext=(480, 215),
                arrowprops=dict(arrowstyle="->", color="#d2a8ff", lw=1.4),
                fontsize=8.6, color="#d2a8ff", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#0d1117", edgecolor="#a371f7", alpha=0.9))
    ax.annotate("down: 117.0 TF", xy=(dx[-1], dy[-1]), xytext=(2400, 62),
                arrowprops=dict(arrowstyle="->", color="#7ee787", lw=1.2),
                fontsize=8.3, color="#7ee787", fontweight="bold")
    ax.annotate("qkv / o:\n113.8 / 112.8 TF", xy=(qkv_ai, qkv_tf), xytext=(380, 52),
                arrowprops=dict(arrowstyle="->", color="#f2cc60", lw=1.2),
                fontsize=8.2, color="#f2cc60", fontweight="bold")

    ax.set_xlim(1.2, 8000)
    ax.set_ylim(1.2, 340)
    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte, log scale)", fontweight="bold")
    ax.set_ylabel("Achieved Performance (TFLOPS, log scale)", fontweight="bold")
    ax.set_title(
        "SM 8.9 Roofline Analysis (RTX 4070 Ti Super): Memory-Bound Decode → Unlocked FP16-Accum Prefill",
        fontsize=12.2, fontweight="bold", pad=12,
    )
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.3, facecolor="#0d1117", edgecolor="#30363d")

    plt.tight_layout()
    plt.savefig("assets/roofline_sm89.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# WYKRES 2: Decode Batch Scaling (B = 1, 8, 16, 32, 64)
# ==============================================================================
def make_decode_scaling():
    e2e_ml = json.load(open("results/e2e_7b_marlin.json"))
    e2e_cu = json.load(open("results/e2e_7b_cutedsl_fused.json"))
    pt = json.load(open("results/pytorch_fp16_7b.json"))

    dc_m = _to_map(e2e_ml["decode"], ("batch", "B"))
    dc_c = _to_map(e2e_cu["decode"], ("batch", "B"))
    pt_b1 = pt["decode_b1"]["ctx64_gen128_tok_s"]

    batches = ["1", "8", "16", "32", "64"]
    ml_vals = [dc_m[b] for b in batches]
    cu_vals = [dc_c[b] for b in batches]
    pt_vals = [pt_b1, 0.0, 0.0, 0.0, 0.0]
    ratios = [c / m for c, m in zip(cu_vals, ml_vals)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.45, 1.0]})

    x = np.arange(len(batches))
    w = 0.27
    ax1.bar(x - w, pt_vals, w, color="#d29922", label="Pure PyTorch FP16 (OOM @ B ≥ 4)")
    ax1.bar(x, ml_vals, w, color="#f85149", label="vLLM AWQ-Marlin (W4A16)")
    ax1.bar(x + w, cu_vals, w, color="#3fb950", label="vLLM CuTeDSL-AWQ (NT2 + 1k Split-K)")

    for i in range(len(batches)):
        if i > 0:
            ax1.text(x[i] - w, 90, "OOM", ha="center", va="bottom", fontsize=7.8,
                     color="#f2cc60", fontweight="bold", rotation=90)
        ax1.text(x[i] + w, cu_vals[i] + 85, f"{cu_vals[i]:,.0f}", ha="center", va="bottom",
                 fontsize=8.4, color="#7ee787", fontweight="bold")
        ax1.text(x[i], ml_vals[i] + 85, f"{ml_vals[i]:,.0f}", ha="center", va="bottom",
                 fontsize=7.8, color="#ffa198")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"B = {b}" for b in batches], fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Pure Decode Throughput (tok/s)  ↑", fontweight="bold")
    ax1.set_ylim(0, max(cu_vals) * 1.18)
    ax1.set_title("A. Pure Decode Throughput Across Batch Sizes (ctx=64, gen=128)", fontweight="bold", pad=10)
    ax1.grid(True, axis="y", alpha=0.55)
    ax1.legend(loc="upper left", fontsize=8.6, facecolor="#0d1117", edgecolor="#30363d")

    # Prawy panel: Speedup vs AWQ-Marlin
    cols = ["#58a6ff" if r < 1.0 else "#3fb950" for r in ratios]
    bars = ax2.bar(x, ratios, width=0.52, color=cols, edgecolor="#30363d")
    ax2.axhline(1.0, color="#f85149", ls="--", lw=1.6, label="AWQ-Marlin Parity (1.00×)")
    for b_bar, r in zip(bars, ratios):
        ax2.text(b_bar.get_x() + b_bar.get_width() / 2, r + 0.015, f"{r:.2f}×",
                 ha="center", va="bottom", fontsize=9.5, fontweight="bold",
                 color="#7ee787" if r >= 1.0 else "#79c0ff")

    ax2.annotate(
        f"+{cu_vals[-1]-ml_vals[-1]:.0f} tok/s\n(down 1.22×, o 1.22×,\nqkv 1.15×, fsw 1.09×)",
        xy=(4, ratios[-1]), xytext=(1.75, 1.13),
        arrowprops=dict(arrowstyle="->", color="#3fb950", lw=1.4),
        fontsize=8.3, color="#7ee787", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#0d1117", edgecolor="#3fb950", alpha=0.9),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"B = {b}" for b in batches], fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Speedup vs vLLM AWQ-Marlin (×)", fontweight="bold")
    ax2.set_ylim(0.75, 1.24)
    ax2.set_title("B. Relative Decode Speedup vs AWQ-Marlin", fontweight="bold", pad=10)
    ax2.grid(True, axis="y", alpha=0.55)
    ax2.legend(loc="lower right", fontsize=8.6, facecolor="#0d1117", edgecolor="#30363d")

    fig.suptitle(
        "Qwen2.5-7B-Instruct Decode Scaling on RTX 4070 Ti Super (vLLM V1, FP16, gpu_memory_utilization=0.78)",
        fontsize=12.4, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("assets/decode_batch_scaling_7b.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# WYKRES 3: 16 GB VRAM & KV-Cache Budget Breakdown (Stacked Bar)
# ==============================================================================
def make_vram_kv_budget():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.4, 1.0]})

    # Dokładne pomiary z logów vLLM (gpu_memory_utilization=0.78, cap 12.47 GiB na 16 GB GPU)
    # oraz Pure PyTorch FP16 (14.23 GiB wagi)
    labels = ["Pure PyTorch\nFP16 (no vLLM)", "vLLM AWQ-Marlin\n(util=0.78)", "vLLM CuTeDSL-AWQ\n(Fused SwiGLU, 0.78)"]
    weights = np.array([14.23, 5.54, 5.60])
    peak_act = np.array([0.95, 1.04, 0.57])
    cudagraph = np.array([0.00, 0.49, 0.41])
    kv_cache = np.array([0.00, 5.25, 5.80])

    x = np.arange(len(labels))
    w = 0.50

    ax1.bar(x, weights, w, color="#388bfd", label="Weights + runtime overhead")
    ax1.bar(x, peak_act, w, bottom=weights, color="#f85149", label="Peak transient activation VRAM")
    ax1.bar(x, cudagraph, w, bottom=weights + peak_act, color="#d29922", label="CUDA Graph pool")
    ax1.bar(x, kv_cache, w, bottom=weights + peak_act + cudagraph, color="#3fb950", label="Available KV Cache pool")

    ax1.axhline(16.0, color="#8b949e", ls=":", lw=1.4, label="Physical GPU VRAM (16.0 GiB)")

    # Etykiety na segmentach
    ax1.text(0, 7.1, "14.23 GiB\nweights\n(OOM @ B=4)", ha="center", va="center", fontsize=8.8, fontweight="bold")
    ax1.text(1, 2.75, "5.54 GiB", ha="center", va="center", fontsize=8.6, fontweight="bold")
    ax1.text(1, 5.54 + 0.52, "1.04 GiB", ha="center", va="center", fontsize=8.2, fontweight="bold")
    ax1.text(1, 5.54 + 1.04 + 0.49 + 2.62, "5.25 GiB KV\n(98,304 tok)", ha="center", va="center", fontsize=8.8, fontweight="bold")

    ax1.text(2, 2.8, "5.60 GiB", ha="center", va="center", fontsize=8.6, fontweight="bold")
    ax1.text(2, 5.60 + 0.285, "0.57", ha="center", va="center", fontsize=8.0, fontweight="bold")
    ax1.text(2, 5.60 + 0.57 + 0.41 + 2.90, "5.80 GiB KV\n(108,544 tok)\n+10.4% KV!", ha="center", va="center",
             fontsize=8.8, fontweight="bold", color="#0d1117")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.3, fontweight="bold")
    ax1.set_ylabel("GPU Memory Allocation (GiB)", fontweight="bold")
    ax1.set_ylim(0, 17.5)
    ax1.set_title("A. VRAM Footprint Breakdown on 16 GB RTX 4070 Ti Super", fontweight="bold", pad=10)
    ax1.grid(True, axis="y", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.1, facecolor="#0d1117", edgecolor="#30363d")

    # Prawy panel: Bezpośrednie porównanie zysków Fused SwiGLU (Peak Activation + CUDA Graph + KV Capacity)
    metrics = ["Peak Activation\nVRAM (GiB) ↓", "CUDA Graph\nPool (GiB) ↓", "KV Cache Capacity\n(k tokens, 0.78) ↑", "KV Cache Capacity\n(k tokens, 0.85) ↑"]
    # Normalizujemy tylko podpisami? Nie — robimy czytelny wykres % zmiany vs AWQ-Marlin!
    deltas_pct = [
        (0.57 - 1.04) / 1.04 * 100.0,         # -45.2%
        (0.41 - 0.49) / 0.49 * 100.0,         # -16.3%
        (108544 - 98304) / 98304 * 100.0,     # +10.4%
        (130048 - 119808) / 119808 * 100.0,   # +8.5%
    ]
    raw_notes = [
        "1.04 → 0.57 GiB",
        "0.49 → 0.41 GiB",
        "98.3k → 108.5k tok",
        "119.8k → 130.0k tok",
    ]
    y_pos = np.arange(len(metrics))
    bar_cols = ["#3fb950", "#3fb950", "#58a6ff", "#58a6ff"]
    bars2 = ax2.barh(y_pos, deltas_pct, height=0.52, color=bar_cols, edgecolor="#30363d")
    ax2.axvline(0, color="#c9d1d9", lw=1.2)
    for idx, (bar, val, note) in enumerate(zip(bars2, deltas_pct, raw_notes)):
        if val < 0:
            ax2.text(val - 1.5, bar.get_y() + bar.get_height() / 2, f"{val:+.1f}%\n({note})",
                     va="center", ha="right", fontsize=8.4, fontweight="bold", color="#7ee787")
        else:
            ax2.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:+.1f}%\n({note})",
                     va="center", ha="left", fontsize=8.4, fontweight="bold", color="#79c0ff")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(metrics, fontsize=8.9, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(-78, 42)
    ax2.set_xlabel("Relative Change vs vLLM AWQ-Marlin (%)", fontweight="bold")
    ax2.set_title("B. Memory Impact of Fused W4A16 SwiGLU (FP16 Activations)", fontweight="bold", pad=10)
    ax2.grid(True, axis="x", alpha=0.5)

    fig.suptitle(
        "Why Fused W4A16 SwiGLU Matters on 16 GB GPUs: -45% Peak Activations → +10.4% More KV Cache",
        fontsize=12.4, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("assets/vram_kv_budget_7b.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_roofline()
    make_decode_scaling()
    make_vram_kv_budget()
    print("OK: wygenerowano assets/roofline_sm89.png, assets/decode_batch_scaling_7b.png, assets/vram_kv_budget_7b.png")
