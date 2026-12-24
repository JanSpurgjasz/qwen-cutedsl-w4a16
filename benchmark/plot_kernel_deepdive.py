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

fig = plt.figure(figsize=(15.5, 5.8), dpi=300)
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 1.25], wspace=0.28)

# ------------------------------------------------------------------
# Panel A: ncu Hardware Profiling — down_proj (3584 x 18944, M=1)
# ------------------------------------------------------------------
ax1 = fig.add_subplot(gs[0])
labels_a = ["CuTe v1\n(sk=8, 32B)", "AWQ-Marlin\n(vLLM C++)", "CuTe v2\n(sk=7, 128B)"]
times_us = [67.78, 62.30, 59.55]
dram_pct = [82.94, 88.62, 92.71]
colors_a = ["#8b949e", "#f85149", "#3fb950"]

x = np.arange(len(labels_a))
bars = ax1.bar(x, times_us, width=0.52, color=colors_a, edgecolor="#30363d", linewidth=1.0)
ax1.set_ylabel("ncu Kernel Duration (µs)  ↓  Lower is Better", fontweight="bold")
ax1.set_ylim(0, 82)
ax1.set_xticks(x)
ax1.set_xticklabels(labels_a, fontsize=9.5)
ax1.grid(True, axis="y", alpha=0.6)
ax1.set_title("A. ncu Profiling: down_proj (M=1)", fontweight="bold", pad=10)

for i, (b, t, d) in enumerate(zip(bars, times_us, dram_pct)):
    ax1.text(b.get_x() + b.get_width() / 2, t + 1.5, f"{t:.2f} µs\n({d:.1f}% DRAM)",
             ha="center", va="bottom", fontsize=9, fontweight="bold",
             color="#7ee787" if i == 2 else "#e6edf3")

ax1.annotate(
    "1.14× vs v1\n1.05× vs Marlin\n(92.7% peak DRAM)",
    xy=(2, 59.55), xytext=(0.45, 73.5),
    arrowprops=dict(arrowstyle="->", color="#3fb950", lw=1.6),
    fontsize=8.6, color="#7ee787", fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#0d1117", edgecolor="#3fb950", alpha=0.92),
)

# ------------------------------------------------------------------
# Panel B: ncu Micro-Architectural Improvements (CuTe v1 -> CuTe v2)
# ------------------------------------------------------------------
ax2 = fig.add_subplot(gs[1])
metrics = [
    "Registers / Thread\n(53 → 38)",
    "L1 Sectors / Req\n(3.92 → 2.06)",
    "Long Scoreboard\n(20.55 → 15.60)",
    "DRAM Write Waste\n(436 KB → 0 B)",
]
v1_norm = [100.0, 100.0, 100.0, 100.0]
v2_norm = [38 / 53 * 100, 2.06 / 3.92 * 100, 15.60 / 20.55 * 100, 0.5]
y = np.arange(len(metrics))
h = 0.34

ax2.barh(y - h / 2, v1_norm, h, color="#8b949e", label="CuTe v1 (baseline)")
ax2.barh(y + h / 2, v2_norm, h, color="#3fb950", label="CuTe v2 (128B + deferred s/z)")

deltas = ["-28%", "-47%", "-24%", "-100%"]
for i, (val, d) in enumerate(zip(v2_norm, deltas)):
    ax2.text(max(val, 4) + 2.5, y[i] + h / 2, d, va="center", ha="left",
             color="#7ee787", fontweight="bold", fontsize=9)

ax2.set_yticks(y)
ax2.set_yticklabels(metrics, fontsize=9)
ax2.invert_yaxis()
ax2.set_xlim(0, 122)
ax2.set_xlabel("Relative to CuTe v1 (%)  ↓  Lower is Better", fontweight="bold")
ax2.set_title("B. What Changed Inside the Kernel", fontweight="bold", pad=10)
ax2.grid(True, axis="x", alpha=0.6)
ax2.legend(loc="lower right", fontsize=8.5, facecolor="#0d1117", edgecolor="#30363d")

# ------------------------------------------------------------------
# Panel C: 28-Layer Cold-DRAM CUDA Graph Budget (Qwen2.5-7B, M=1)
# ------------------------------------------------------------------
ax3 = fig.add_subplot(gs[2])
layers = ["gate_up\n(37888×3584)", "down\n(3584×18944)", "qkv\n(4608×3584)", "o_proj\n(3584×3584)", "TOTAL\n28 Layers"]
ml_ms = [3.36, 1.70, 0.49, 0.41, 5.95]
new_ms = [3.19, 1.73, 0.48, 0.39, 5.79]
x3 = np.arange(len(layers))
w3 = 0.36

b_ml = ax3.bar(x3 - w3 / 2, ml_ms, w3, color="#f85149", label="AWQ-Marlin")
b_nw = ax3.bar(x3 + w3 / 2, new_ms, w3, color="#3fb950", label="CuTeDSL-AWQ v2")

for i in range(len(layers)):
    sp = ml_ms[i] / new_ms[i]
    col = "#7ee787" if sp >= 1.0 else "#ffa198"
    ax3.text(x3[i] + w3 / 2, new_ms[i] + 0.12, f"{new_ms[i]:.2f}ms\n({sp:.2f}×)",
             ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=col)

ax3.set_xticks(x3)
ax3.set_xticklabels(layers, fontsize=8.8)
ax3.set_ylabel("28-Layer Cold-DRAM Time (ms)  ↓  Lower is Better", fontweight="bold")
ax3.set_ylim(0, 7.1)
ax3.set_title("C. Full 28-Layer M=1 Budget (CUDA Graph)", fontweight="bold", pad=10)
ax3.grid(True, axis="y", alpha=0.6)
ax3.legend(loc="upper left", fontsize=8.8, facecolor="#0d1117", edgecolor="#30363d")

fig.suptitle(
    "SM 8.9 Kernel Optimization Deep-Dive: 128B Warp Coalescing + 4-Row Batching + Deferred Scale/Zero Loads",
    fontsize=13, fontweight="bold", y=0.98,
)
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("assets/kernel_opt_deepdive.png", dpi=300)
plt.close(fig)
print("Zapisano assets/kernel_opt_deepdive.png")
