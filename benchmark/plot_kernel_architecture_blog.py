import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BG = "#0d1117"
CARD = "#161b22"
BORDER = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
GREEN = "#3fb950"
GREEN_BG = "#12261e"
BLUE = "#58a6ff"
BLUE_BG = "#121d2f"
ORANGE = "#d29922"
ORANGE_BG = "#2b2111"
PURPLE = "#bc8cff"
PURPLE_BG = "#211930"
RED = "#f85149"
RED_BG = "#2c1619"

fig, ax = plt.subplots(figsize=(16, 9.8), dpi=300)
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 100)
ax.set_ylim(0, 62)
ax.axis("off")

def box(x, y, w, h, fc=CARD, ec=BORDER, lw=1.2, r=0.8):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.2,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(p)
    return p

def arrow(x1, y1, x2, y2, col=BLUE, lw=1.8):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6,head_width=3.5",
                        color=col, linewidth=lw, mutation_scale=1.0)
    ax.add_patch(a)

# Tytuł główny
ax.text(50, 60.2, "Inside CuTe DSL v2 W4A16 Decode Kernel (SM 8.9 Ada Lovelace — 92.7% Peak DRAM)",
        ha="center", va="center", color=TEXT, fontsize=15.5, fontweight="bold")
ax.text(50, 58.2, "down_proj (3584 × 18944, M=1): 67.78 µs → 59.55 µs (beats AWQ-Marlin 62.30 µs)  |  38 regs/thread  |  2.06 L1 sectors/req  |  0 B write waste",
        ha="center", va="center", color=GREEN, fontsize=10, fontweight="bold")

# =====================================================================
# SEKCJA 1 (góra): Układ pamięci W_nt2 + 128 B Warp Coalescing
# =====================================================================
box(2, 41.2, 96, 15.2, fc=CARD, ec=BLUE, lw=1.4, r=1.0)
ax.text(3.5, 55.1, "1. GDDR6X Memory Layout (W_nt2) & 128-Byte Full Cache-Line Warp Coalescing",
        color=BLUE, fontsize=11.5, fontweight="bold", va="center")

# 1a. Anatomia pojedynczego int32 (4 bajty = 8 wag)
box(3.5, 42.5, 34, 11.2, fc=BG, ec=BORDER, lw=1.0, r=0.6)
ax.text(20.5, 52.5, "1× int32 (4 Bytes) = 4 cols × 2 K-rows = 8 INT4 weights",
        ha="center", color=TEXT, fontsize=9.2, fontweight="bold")

byte_labels = ["Byte 0\ncol 0", "Byte 1\ncol 1", "Byte 2\ncol 2", "Byte 3\ncol 3"]
for bi in range(4):
    bx = 4.8 + bi * 7.9
    box(bx, 47.6, 3.5, 3.6, fc=BLUE_BG, ec=BLUE, lw=0.9, r=0.3)
    ax.text(bx + 1.75, 49.4, "lo\nk", ha="center", va="center", color=BLUE, fontsize=7.8, fontweight="bold")
    box(bx + 3.7, 47.6, 3.5, 3.6, fc=PURPLE_BG, ec=PURPLE, lw=0.9, r=0.3)
    ax.text(bx + 5.45, 49.4, "hi\nk+64", ha="center", va="center", color=PURPLE, fontsize=7.5, fontweight="bold")
    ax.text(bx + 3.6, 46.5, byte_labels[bi], ha="center", va="top", color=MUTED, fontsize=7.5)

ax.text(20.5, 43.3, "Zero transpose at runtime — 1 load feeds both k and k+64 in group K=128",
        ha="center", color=MUTED, fontsize=8.0, style="italic")

# 1b. Porównanie v1 vs v2 (mapowanie 32 wątków warpa na linię cache)
box(39.5, 42.5, 56.8, 11.2, fc=BG, ec=BORDER, lw=1.0, r=0.6)
ax.text(67.9, 52.5, "Warp Memory Access Pattern (32 Threads per Warp)",
        ha="center", color=TEXT, fontsize=9.5, fontweight="bold")

# v1 (czerwony — pofragmentowany)
box(41.0, 48.2, 53.8, 3.2, fc=RED_BG, ec=RED, lw=0.9, r=0.4)
ax.text(42.0, 49.8, "v1 (3.92 sec/req):", color=RED, fontsize=8.5, fontweight="bold", va="center")
for seg in range(4):
    sx = 56.0 + seg * 9.5
    box(sx, 48.6, 7.6, 2.4, fc="#3b1d20", ec=RED, lw=0.8, r=0.25)
    ax.text(sx + 3.8, 49.8, f"8T: row+{seg*16}\n(32B)", ha="center", va="center", color="#ffa198", fontsize=6.9)

# v2 (zielony — 1 ciągła linia 128 B)
box(41.0, 43.5, 53.8, 3.8, fc=GREEN_BG, ec=GREEN, lw=1.2, r=0.4)
ax.text(42.0, 45.4, "v2 (2.06 sec/req):", color=GREEN, fontsize=8.5, fontweight="bold", va="center")
box(56.0, 44.0, 37.6, 2.8, fc="#193b26", ec=GREEN, lw=1.1, r=0.3)
ax.text(74.8, 45.4, "Threads 0..31 → 32 × 4B = 128 B CONTIGUOUS (1 exact L1/L2 cache line, 0 shfl!)",
        ha="center", va="center", color="#7ee787", fontsize=8.1, fontweight="bold")

# Strzałki w dół do sekcji 2 i 3
arrow(28, 41.0, 28, 38.6, col=ORANGE, lw=2.0)
arrow(72, 41.0, 72, 38.6, col=PURPLE, lw=2.0)

# =====================================================================
# SEKCJA 2 (środek lewo): 4-Row Load Batching + Algebraic Factoring
# =====================================================================
box(2, 19.6, 51, 18.8, fc=CARD, ec=ORANGE, lw=1.4, r=1.0)
ax.text(3.5, 37.0, "2. Inner Loop: 4-Row Load Batching & Deferred Scale/Zero",
        color=ORANGE, fontsize=11.3, fontweight="bold", va="center")

# 4 równoległe odczyty u0..u3
box(3.5, 30.8, 48, 4.9, fc=ORANGE_BG, ec=ORANGE, lw=1.0, r=0.5)
ax.text(27.5, 34.7, "Issue 4 Independent Global Loads Back-to-Back (Hide GDDR6X Latency)",
        ha="center", color="#f2cc60", fontsize=8.8, fontweight="bold")
for i in range(4):
    ux = 5.0 + i * 11.4
    box(ux, 31.3, 10.2, 2.6, fc=BG, ec=ORANGE, lw=0.9, r=0.3)
    ax.text(ux + 5.1, 32.6, f"u{i} = W[r+{i}]\nxl{i}, xh{i} (L1)", ha="center", va="center", color=TEXT, fontsize=7.6)

arrow(27.5, 30.6, 27.5, 29.0, col=ORANGE, lw=1.6)

# Rejestry w pętli (38 regs/thread)
box(3.5, 24.4, 48, 4.4, fc=BG, ec=BORDER, lw=1.0, r=0.5)
ax.text(27.5, 27.6, "Accumulate Raw Integer-Weighted Sums in 5 FP32 Registers (64 rows)",
        ha="center", color=TEXT, fontsize=8.8, fontweight="bold")
ax.text(27.5, 25.5, "g0..g3 += xl * lo(u) + xh * hi(u)     |     xs += xl + xh     (NO scales/zeros in loop!)",
        ha="center", color=BLUE, fontsize=8.5, family="monospace")

arrow(27.5, 24.2, 27.5, 22.8, col=GREEN, lw=1.6)

# Opóźnione scales/zeros PO pętli
box(3.5, 20.3, 48, 2.5, fc=GREEN_BG, ec=GREEN, lw=1.1, r=0.4)
ax.text(27.5, 21.55, "AFTER loop: load s, za (1×/group) → a_j += g_j * s_j + xs * (za_j + 16*s_j)   [53 → 38 regs!]",
        ha="center", va="center", color="#7ee787", fontsize=8.2, fontweight="bold")

# =====================================================================
# SEKCJA 3 (środek prawo): Wave-Aligned Split-K + SMEM Reduction
# =====================================================================
box(55, 19.6, 43, 18.8, fc=CARD, ec=PURPLE, lw=1.4, r=1.0)
ax.text(56.5, 37.0, "3. Grid Geometry (sk=7) & 8-Warp SMEM Reduction",
        color=PURPLE, fontsize=11.3, fontweight="bold", va="center")

# Wave alignment na 66 SM-ach
box(56.5, 30.8, 40, 4.9, fc=PURPLE_BG, ec=PURPLE, lw=1.0, r=0.5)
ax.text(76.5, 34.6, "RTX 4070 Ti Super: 66 SMs × 2.97 Waves (99.0% Full)",
        ha="center", color="#d2a8ff", fontsize=8.9, fontweight="bold")
ax.text(76.5, 32.2, "grid = (28 N-blocks, 7 K-splits) = 196 CTAs\nEven K-group split: 28 groups / 7 = 4 groups/CTA (no idle splits)",
        ha="center", va="center", color=TEXT, fontsize=8.0)

arrow(76.5, 30.6, 76.5, 29.0, col=PURPLE, lw=1.6)

# 8 warpów -> SMEM [8, 128] -> Warp 0
box(56.5, 20.3, 40, 8.5, fc=BG, ec=BORDER, lw=1.0, r=0.5)
ax.text(76.5, 27.6, "Inside Each CTA: 256 Threads (8 Warps × 128 N-cols)",
        ha="center", color=TEXT, fontsize=8.8, fontweight="bold")
for w in range(8):
    wx = 57.6 + w * 4.75
    box(wx, 24.4, 4.3, 2.2, fc=BLUE_BG, ec=BLUE, lw=0.7, r=0.25)
    ax.text(wx + 2.15, 25.5, f"W{w}\ng+{w}", ha="center", va="center", color=BLUE, fontsize=6.7, fontweight="bold")
ax.text(76.5, 23.2, "↓  s_acc[8, 128] in SMEM (4 KB) → __syncthreads()  ↓",
        ha="center", color=MUTED, fontsize=7.9)
box(58.0, 20.7, 37.0, 1.8, fc=GREEN_BG, ec=GREEN, lw=0.9, r=0.3)
ax.text(76.5, 21.6, "Warp 0 sums 8 warps → writes partials[bidy, 0, col0..col3]",
        ha="center", va="center", color="#7ee787", fontsize=8.0, fontweight="bold")

# Strzałki do dolnego paska podsumowania
arrow(27.5, 19.4, 27.5, 16.5, col=GREEN, lw=1.8)
arrow(76.5, 19.4, 76.5, 16.5, col=GREEN, lw=1.8)

# =====================================================================
# SEKCJA 4 (dół): Hardware Telemetry Impact (ncu before vs after)
# =====================================================================
box(2, 2.0, 96, 14.2, fc=CARD, ec=GREEN, lw=1.5, r=1.0)
ax.text(3.5, 14.8, "4. Verified Hardware Impact (NVIDIA Nsight Compute on RTX 4070 Ti Super — 621.2 GB/s Real DRAM SoL)",
        color=GREEN, fontsize=11.3, fontweight="bold", va="center")

cards = [
    ("DRAM Bandwidth", "82.9% → 92.7%", "59.55 µs vs Marlin 62.30 µs", GREEN),
    ("L1 Coalescing", "3.92 → 2.06", "sectors / global load (-47%)", BLUE),
    ("Register Pressure", "53 → 38 regs", "vs 110 in Marlin (-65%)", ORANGE),
    ("Memory Stalls", "20.55 → 15.60", "long_scoreboard (-24%)", PURPLE),
    ("28-Layer Budget", "6.02 → 5.79 ms", "beats Marlin 5.95 ms (1.03×)", GREEN),
]
for idx, (title, big, sub, col) in enumerate(cards):
    cx = 3.4 + idx * 18.8
    box(cx, 3.6, 17.6, 9.6, fc=BG, ec=col, lw=1.1, r=0.6)
    ax.text(cx + 8.8, 11.5, title, ha="center", color=MUTED, fontsize=8.8, fontweight="bold")
    ax.text(cx + 8.8, 8.2, big, ha="center", color=col, fontsize=12.5, fontweight="bold")
    ax.text(cx + 8.8, 5.1, sub, ha="center", color=TEXT, fontsize=7.9)

plt.tight_layout(pad=0.3)
plt.savefig("assets/kernel_architecture_blog.png", dpi=300, facecolor=BG)
plt.close(fig)
print("Zapisano blogowy diagram krzemowy: assets/kernel_architecture_blog.png")
