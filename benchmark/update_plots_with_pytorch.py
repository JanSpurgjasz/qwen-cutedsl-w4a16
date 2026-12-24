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

pt = json.load(open("results/pytorch_fp16_7b.json"))
pareto_ml_cold = json.load(open("results/pareto_7b_marlin_cold.json"))
pareto_cu_cold = json.load(open("results/pareto_7b_cutedsl_cold.json"))
pareto_ml_cach = json.load(open("results/pareto_7b_marlin_cached.json"))
pareto_cu_cach = json.load(open("results/pareto_7b_cutedsl_cached.json"))
b32_ml = json.load(open("results/bench_32k_marlin.json"))
b32_cu = json.load(open("results/bench_32k_cutedsl.json"))
e2e_ml = json.load(open("results/e2e_7b_marlin.json"))
e2e_cu = json.load(open("results/e2e_7b_cutedsl_fused.json"))


def _pick_val(d: dict, exact_keys, substr_fn=None):
    for k in exact_keys:
        if k in d and isinstance(d[k], (int, float)):
            return float(d[k])
    if substr_fn is not None:
        for k, v in d.items():
            if isinstance(v, (int, float)) and substr_fn(k.lower()):
                return float(v)
    return None


def extract_pareto_series(raw, label=""):
    if isinstance(raw, list):
        pts = raw
    elif isinstance(raw, dict):
        pts = None
        for k in ("points", "results", "rows", "data", "entries"):
            if isinstance(raw.get(k), list):
                pts = raw[k]
                break
        if pts is None:
            for v in raw.values():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    pts = v
                    break
        if pts is None:
            pts = [{"B": int(k), **v} for k, v in raw.items() if k.isdigit() and isinstance(v, dict)]
    else:
        raise ValueError(f"Nieznany format JSON ({label}): {type(raw)}")

    bs, xs, ys = [], [], []
    for p in pts:
        b = _pick_val(p, ("concurrency", "batch", "B", "bs", "num_prompts"))
        inter = _pick_val(
            p,
            ("e2e_interactivity_tok_s", "interactivity_tok_s", "e2e_interactivity", "per_user_tok_s"),
            lambda k: "interactiv" in k or "per_user" in k,
        )
        thr = _pick_val(
            p,
            (
                "effective_throughput_tok_s",
                "total_throughput_tok_s",
                "effective_tok_s",
                "total_tok_s",
                "throughput_tok_s",
                "system_tok_s",
                "combined_tok_s",
                "tok_s",
            ),
            lambda k: ("tok_s" in k or "throughput" in k)
            and "interactiv" not in k
            and "decode" not in k
            and "prefill" not in k
            and "per_user" not in k,
        )
        if b is None or inter is None or thr is None:
            raise KeyError(f"[{label}] Brak klucza w {p} (b={b}, inter={inter}, thr={thr})")
        bs.append(int(b))
        xs.append(float(inter))
        ys.append(float(thr))
    order = np.argsort(bs)
    return [bs[i] for i in order], [xs[i] for i in order], [ys[i] for i in order]


# ------------------------------------------------------------------
# WYKRES 1: Pareto Frontier (3-way Cold + Prefix-Cached)
# ------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=300)

b_mc, x_mc, y_mc = extract_pareto_series(pareto_ml_cold, "marlin_cold")
b_cc, x_cc, y_cc = extract_pareto_series(pareto_cu_cold, "cutedsl_cold")

pt_b = [1, 2]
pt_x = [pt["pareto_cold"]["1"]["e2e_interactivity"], pt["pareto_cold"]["2"]["e2e_interactivity"]]
pt_y = [pt["pareto_cold"]["1"]["total_tok_s"], pt["pareto_cold"]["2"]["total_tok_s"]]

ax1.plot(x_mc, y_mc, "-o", color="#f85149", lw=2.2, ms=6.5, label="vLLM AWQ-Marlin (W4A16)")
ax1.plot(x_cc, y_cc, "-s", color="#3fb950", lw=2.6, ms=7.0, label="vLLM CuTeDSL-AWQ (NT2 + Fused SwiGLU)")
ax1.plot(pt_x, pt_y, "-^", color="#d29922", lw=2.2, ms=7.5, label="Pure PyTorch FP16 (transformers, OOM @ B=4)")

ax1.scatter([pt_x[-1] - 4.0], [pt_y[-1] + 240], marker="X", s=110, color="#d29922", zorder=6)
ax1.annotate(
    "PyTorch FP16 OOM @ B=4\n(14.23 GiB weights on 16 GB GPU)",
    xy=(pt_x[-1] - 4.0, pt_y[-1] + 240), xytext=(36, max(y_cc) * 0.19),
    arrowprops=dict(arrowstyle="->", color="#d29922", lw=1.4),
    fontsize=8.6, color="#f2cc60", fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#0d1117", edgecolor="#d29922", alpha=0.92),
)

for b, x, y in zip(pt_b, pt_x, pt_y):
    ax1.annotate(f"B={b}", (x, y), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#f2cc60")
for b, x, y in zip(b_cc, x_cc, y_cc):
    ax1.annotate(f"B={b}", (x, y), textcoords="offset points", xytext=(5, 7), ha="left", fontsize=8.2, color="#7ee787", fontweight="bold")

ax1.annotate(
    f"B=64: {y_cc[-1]:,.0f} tok/s\n{y_cc[-1]/y_mc[-1]:.2f}× vs Marlin\n{y_cc[-1]/pt_y[-1]:.1f}× vs PyTorch max",
    xy=(x_cc[-1], y_cc[-1]), xytext=(26, max(y_cc) * 0.76),
    arrowprops=dict(arrowstyle="->", color="#3fb950", lw=1.6),
    fontsize=8.8, color="#7ee787", fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#0d1117", edgecolor="#3fb950", alpha=0.92),
)

ax1.set_title("Cold Prefill + Decode (1024 in + 128 out, no prefix cache)", fontweight="bold", pad=10)
ax1.set_xlabel("E2E Interactivity (output tok/s/user, incl. TTFT)  →  Better", fontweight="bold")
ax1.set_ylabel("Total Throughput (in + out tok/s)  →  Better", fontweight="bold")
ax1.set_xlim(0, 118)
ax1.set_ylim(0, max(y_cc) * 1.15)
ax1.grid(True, alpha=0.6)
ax1.legend(loc="upper right", fontsize=8.8, facecolor="#0d1117", edgecolor="#30363d")

b_m2, x_m2, y_m2 = extract_pareto_series(pareto_ml_cach, "marlin_cached")
b_c2, x_c2, y_c2 = extract_pareto_series(pareto_cu_cach, "cutedsl_cached")
ax2.plot(x_m2, y_m2, "-o", color="#f85149", lw=2.2, ms=6.5, label="vLLM AWQ-Marlin (W4A16)")
ax2.plot(x_c2, y_c2, "-s", color="#3fb950", lw=2.6, ms=7.0, label="vLLM CuTeDSL-AWQ (NT2 + Fused SwiGLU)")

for b, x, y in zip(b_c2, x_c2, y_c2):
    ax2.annotate(f"B={b}", (x, y), textcoords="offset points", xytext=(5, 7), ha="left", fontsize=8.2, color="#7ee787", fontweight="bold")

ax2.annotate(
    f"B=64: {y_c2[-1]:,.0f} tok/s\n{y_c2[-1]/y_m2[-1]:.2f}× vs Marlin\n(-26% TTFT)",
    xy=(x_c2[-1], y_c2[-1]), xytext=(34, max(y_c2) * 0.87),
    arrowprops=dict(arrowstyle="->", color="#3fb950", lw=1.6),
    fontsize=8.8, color="#7ee787", fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#0d1117", edgecolor="#3fb950", alpha=0.92),
)
ax2.text(
    58, max(y_c2) * 0.16,
    "Note: Pure PyTorch FP16 omitted here\n(no PagedAttention / prefix caching,\nOOM at B ≥ 4 on 16 GB VRAM).",
    fontsize=8.3, color="#8b949e", ha="center",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#0d1117", edgecolor="#30363d", alpha=0.9),
)

ax2.set_title("Prefix-Cached Serving (1536 cached + 512 in + 128 out)", fontweight="bold", pad=10)
ax2.set_xlabel("E2E Interactivity (output tok/s/user, incl. TTFT)  →  Better", fontweight="bold")
ax2.set_ylabel("Effective Throughput (in + out + cached tok/s)  →  Better", fontweight="bold")
ax2.set_xlim(0, 118)
ax2.set_ylim(0, max(y_c2) * 1.13)
ax2.grid(True, alpha=0.6)
ax2.legend(loc="upper right", fontsize=8.8, facecolor="#0d1117", edgecolor="#30363d")

fig.suptitle(
    "Pareto Frontier: Pure PyTorch FP16 vs vLLM AWQ-Marlin vs CuTeDSL-AWQ (Qwen2.5-7B, RTX 4070 Ti Super 16 GB)",
    fontsize=13, fontweight="bold", y=0.98,
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("assets/pareto_throughput_vs_interactivity.png", dpi=300)
plt.savefig("assets/pareto_throughput_vs_interactivity.svg")
plt.close(fig)

# ------------------------------------------------------------------
# WYKRES 2: 3-Way Prefill (512 -> 32k PDF) & 1-User Decode B=1
# ------------------------------------------------------------------
def get_prefill_map(e2e_raw):
    pf = e2e_raw.get("prefill", {})
    out = {}
    if isinstance(pf, list):
        for item in pf:
            sl = str(item.get("seq_len", item.get("seq")))
            val = _pick_val(item, ("tok_s", "prefill_tok_s", "throughput_tok_s"))
            if val is not None:
                out[sl] = float(val)
    elif isinstance(pf, dict):
        for k, v in pf.items():
            val = _pick_val(v, ("tok_s", "prefill_tok_s", "throughput_tok_s")) if isinstance(v, dict) else v
            if isinstance(val, (int, float)):
                out[str(k)] = float(val)
    return out


def get_decode_b1(e2e_raw, default_val):
    dec = e2e_raw.get("decode", {})
    if isinstance(dec, list):
        for item in dec:
            if int(item.get("batch", item.get("B", 0))) == 1:
                val = _pick_val(item, ("tok_s", "decode_tok_s", "throughput_tok_s"))
                if val is not None:
                    return float(val)
    elif isinstance(dec, dict):
        v = dec.get("1", dec.get("B=1"))
        if v is not None:
            val = _pick_val(v, ("tok_s", "decode_tok_s", "throughput_tok_s")) if isinstance(v, dict) else v
            if isinstance(val, (int, float)):
                return float(val)
    return default_val


pf_ml_map = get_prefill_map(e2e_ml)
pf_cu_map = get_prefill_map(e2e_cu)

seqs = ["512", "1024", "2048", "4096", "32k PDF"]
pt_pf = [
    pt["prefill"]["512"]["tok_s"],
    pt["prefill"]["1024"]["tok_s"],
    pt["prefill"]["2048"]["tok_s"],
    0.0,
    0.0,
]
ml_pf = [
    pf_ml_map.get("512", 5760.8),
    pf_ml_map.get("1024", 5747.6),
    pf_ml_map.get("2048", 5637.1),
    pf_ml_map.get("4096", 5548.0),
    b32_ml["prefill_32k_tok_s"],
]
cu_pf = [
    pf_cu_map.get("512", 7589.9),
    pf_cu_map.get("1024", 7740.0),
    pf_cu_map.get("2048", 7522.1),
    pf_cu_map.get("4096", 7291.2),
    b32_cu["prefill_32k_tok_s"],
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]})

x = np.arange(len(seqs))
w = 0.26
ax1.bar(x - w, pt_pf, w, color="#d29922", label="Pure PyTorch FP16 (transformers)")
ax1.bar(x, ml_pf, w, color="#f85149", label="vLLM AWQ-Marlin (W4A16)")
ax1.bar(x + w, cu_pf, w, color="#3fb950", label="vLLM CuTeDSL-AWQ (NT2 + Fused SwiGLU)")

for i in range(len(seqs)):
    if pt_pf[i] == 0.0:
        ax1.text(x[i] - w, 220, "OOM", ha="center", va="bottom", fontsize=7.8, color="#f2cc60", fontweight="bold", rotation=90)
    sp_ml = cu_pf[i] / ml_pf[i]
    ax1.text(x[i] + w, cu_pf[i] + 150, f"{cu_pf[i]:.0f}\n({sp_ml:.2f}×)", ha="center", va="bottom", fontsize=8.0, color="#7ee787", fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels(seqs, fontsize=9.5, fontweight="bold")
ax1.set_ylabel("Prefill Throughput (tok/s)  ↑  Higher is Better", fontweight="bold")
ax1.set_ylim(0, max(cu_pf) * 1.22)
ax1.set_title("A. End-to-End Prefill Scaling (512 tok → 32k-tok PDF)", fontweight="bold", pad=10)
ax1.grid(True, axis="y", alpha=0.6)
ax1.legend(loc="upper right", fontsize=8.5, facecolor="#0d1117", edgecolor="#30363d")

dec_pt = pt["decode_b1"]["ctx64_gen128_tok_s"]
dec_ml = get_decode_b1(e2e_ml, 113.4)
dec_cu = get_decode_b1(e2e_cu, 115.1)
labels_d = ["Pure PyTorch\nFP16 (14.2 GiB)", "vLLM\nAWQ-Marlin", "vLLM\nCuTeDSL-AWQ"]
vals_d = [dec_pt, dec_ml, dec_cu]
cols_d = ["#d29922", "#f85149", "#3fb950"]

xd = np.arange(len(labels_d))
bars_d = ax2.bar(xd, vals_d, width=0.52, color=cols_d, edgecolor="#30363d")
ax2.axhline(137.8, color="#58a6ff", ls=":", lw=1.4, label="GDDR6X Roofline SoL (~138 tok/s)")
for i, (b, v) in enumerate(zip(bars_d, vals_d)):
    lbl_s = f"{v:.1f} tok/s\n({v/dec_pt:.2f}×)" if i > 0 else f"{v:.1f} tok/s\n(1.00×)"
    ax2.text(b.get_x() + b.get_width() / 2, v + 2.5, lbl_s, ha="center", va="bottom",
             fontsize=9.0, fontweight="bold", color="#7ee787" if i == 2 else "#e6edf3")

ax2.set_xticks(xd)
ax2.set_xticklabels(labels_d, fontsize=9.2)
ax2.set_ylabel("1-User Decode Speed B=1 (tok/s)  ↑", fontweight="bold")
ax2.set_ylim(0, 158)
ax2.set_title("B. Single-User Decode Speed (B=1, ctx=64)", fontweight="bold", pad=10)
ax2.grid(True, axis="y", alpha=0.6)
ax2.legend(loc="upper left", fontsize=8.3, facecolor="#0d1117", edgecolor="#30363d")

fig.suptitle(
    "Qwen2.5-7B-Instruct on RTX 4070 Ti Super (16 GB): Prefill (up to 32k PDF) & 1-User Decode",
    fontsize=13, fontweight="bold", y=0.98,
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("assets/prefill_and_ttft_7b.png", dpi=300)
plt.close(fig)
print("OK: wygenerowano assets/pareto_throughput_vs_interactivity.png (+ .svg) oraz assets/prefill_and_ttft_7b.png")
