import json
import os
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("assets", exist_ok=True)
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "font.size": 10,
})


def load_scale(path):
    d = json.load(open(path))
    m = d["measurements"]
    return [x["batch"] for x in m], [x["total_tok_s"] for x in m], [x["per_stream_tok_s"] for x in m]


# 1. Wykres 1.5B: Throughput + Pareto (Per-stream vs Total)
b_bf, tot_bf, per_bf = load_scale("results/scale_bf16_auto.json")
b_ml, tot_ml, per_ml = load_scale("results/scale_awq_marlin_auto.json")
b_cu, tot_cu, per_cu = load_scale("results/scale_cutedsl_awq_fp16_auto.json")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
x_pos = np.arange(len(b_cu))
ax1.plot(x_pos, tot_cu, "o-", lw=2.3, color="#1f77b4", label="CuTeDSL + Triton NT2 AWQ (FP16)")
ax1.plot(x_pos, tot_ml, "s--", lw=2.0, color="#ff7f0e", label="vLLM AWQ-Marlin (FP16)")
ax1.plot(x_pos, tot_bf, "^:", lw=1.8, color="#7f7f7f", label="BF16 Baseline")
ax1.set_xticks(x_pos, [str(b) for b in b_cu])
ax1.set_xlabel("Batch size")
ax1.set_ylabel("Total throughput (tok/s)")
ax1.set_title("Qwen2.5-1.5B-Instruct | Decode Throughput (kv=auto)")
ax1.legend(frameon=True)

ax2.plot(per_cu, tot_cu, "o-", lw=2.3, color="#1f77b4", label="CuTeDSL + Triton NT2 AWQ (FP16)")
ax2.plot(per_ml, tot_ml, "s--", lw=2.0, color="#ff7f0e", label="vLLM AWQ-Marlin (FP16)")
ax2.plot(per_bf, tot_bf, "^:", lw=1.8, color="#7f7f7f", label="BF16 Baseline")
for b, p, t in zip(b_cu, per_cu, tot_cu):
    if b in (1, 16, 64, 256, 512):
        dx, dy = (-24, 6) if b == 1 else ((-32, -13) if b == 64 else (5, 4))
        ax2.annotate(f"B={b}", (p, t), textcoords="offset points", xytext=(dx, dy), fontsize=8, color="#1f77b4")
ax2.set_xlabel("Per-stream latency speed (tok/s/req)  →  better")
ax2.set_ylabel("System throughput (tok/s)  →  better")
ax2.set_title("Qwen2.5-1.5B | Pareto Frontier (RTX 4070 Ti Super)")
ax2.legend(frameon=True)
fig.tight_layout()
fig.savefig("assets/benchmark_1_5b.png")
plt.close(fig)

# 2. Wykres 7B: Decode Throughput + Speedup ratio vs Marlin
b7_ml, tot7_ml, _ = load_scale("results/scale7b_awq_marlin_auto.json")
b7_cu, tot7_cu, _ = load_scale("results/scale7b_cutedsl_awq_fp16_auto.json")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
x7 = np.arange(len(b7_cu))
ax1.plot(x7, tot7_cu, "o-", lw=2.3, color="#1f77b4", label="CuTeDSL + Triton NT2 AWQ (FP16)")
ax1.plot(x7, tot7_ml, "s--", lw=2.0, color="#ff7f0e", label="vLLM AWQ-Marlin (FP16)")
ax1.set_xticks(x7, [str(b) for b in b7_cu])
ax1.set_xlabel("Batch size")
ax1.set_ylabel("Total throughput (tok/s)")
ax1.set_title("Qwen2.5-7B-Instruct-AWQ | Decode Throughput (kv=auto)")
ax1.legend(frameon=True)

common_b = [1, 4, 8, 16, 32, 64, 128, 256]
m15_cu, m15_ml = dict(zip(b_cu, tot_cu)), dict(zip(b_ml, tot_ml))
m7_cu, m7_ml = dict(zip(b7_cu, tot7_cu)), dict(zip(b7_ml, tot7_ml))
r15 = [m15_cu[b] / m15_ml[b] for b in common_b]
r7 = [m7_cu[b] / m7_ml[b] for b in common_b]
xc = np.arange(len(common_b))
w = 0.36
br15 = ax2.bar(xc - w / 2, r15, w, label="Qwen2.5-1.5B", color="#1f77b4")
br7 = ax2.bar(xc + w / 2, r7, w, label="Qwen2.5-7B", color="#2ca02c")
for r in (*br15, *br7):
    h = r.get_height()
    ax2.text(r.get_x() + r.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", fontsize=6.5)
ax2.axhline(1.0, color="#d62728", ls="--", lw=1.3, label="AWQ-Marlin parity (1.0x)")
ax2.set_xticks(xc, [str(b) for b in common_b])
ax2.set_xlabel("Batch size")
ax2.set_ylabel("Speedup vs AWQ-Marlin (×)")
ax2.set_title("Relative Decode Throughput vs Official AWQ-Marlin")
ax2.set_ylim(0, 1.40)
ax2.legend(frameon=True)
fig.tight_layout()
fig.savefig("assets/benchmark_7b_and_ratio.png")
plt.close(fig)

# 3. NOWY Wykres 7B: TTFT / Prefill + End-to-End (prefix_cache=OFF, kv=auto)
tt_ml = json.load(open("results/e2e_ttft_7b_awq_marlin.json"))
tt_cu = json.load(open("results/e2e_ttft_7b_cutedsl_awq.json"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=160)
t_labels = [f"{x['prompt_len']}×{x['batch']}" for x in tt_cu["ttft"]]
t_cu_tps = [x["prefill_tok_s"] for x in tt_cu["ttft"]]
t_ml_tps = [x["prefill_tok_s"] for x in tt_ml["ttft"]]
xt = np.arange(len(t_labels))
w = 0.36
b1 = ax1.bar(xt - w / 2, t_cu_tps, w, color="#1f77b4", label="CuTeDSL + Triton NT2 AWQ (FP16)")
b2 = ax1.bar(xt + w / 2, t_ml_tps, w, color="#ff7f0e", label="vLLM AWQ-Marlin (FP16)")
for rect, cu_v, ml_v in zip(b1, t_cu_tps, t_ml_tps):
    ax1.text(rect.get_x() + rect.get_width() / 2, cu_v + 140, f"{cu_v/ml_v:.2f}×", ha="center", fontsize=8, fontweight="bold", color="#1f77b4")
ax1.set_xticks(xt, t_labels)
ax1.set_xlabel("Prompt len × Batch (prefix_cache=OFF)")
ax1.set_ylabel("Prefill throughput (tok/s) ↑")
ax1.set_title("Qwen2.5-7B | TTFT Prefill Speed (SM 8.9 2× FP16 TC)")
ax1.set_ylim(0, max(t_cu_tps) * 1.18)
ax1.legend(frameon=True)

e_labels = [f"{x['prompt_len']}→{x['out_len']}\nB={x['batch']}" for x in tt_cu["e2e"]]
e_cu_tps = [x["total_tok_s"] for x in tt_cu["e2e"]]
e_ml_tps = [x["total_tok_s"] for x in tt_ml["e2e"]]
xe = np.arange(len(e_labels))
b3 = ax2.bar(xe - w / 2, e_cu_tps, w, color="#1f77b4", label="CuTeDSL + Triton NT2 AWQ (FP16)")
b4 = ax2.bar(xe + w / 2, e_ml_tps, w, color="#ff7f0e", label="vLLM AWQ-Marlin (FP16)")
for rect, cu_v, ml_v in zip(b3, e_cu_tps, e_ml_tps):
    ax2.text(rect.get_x() + rect.get_width() / 2, max(cu_v, ml_v) + 120, f"{cu_v/ml_v:.2f}×", ha="center", fontsize=8, fontweight="bold", color="#1f77b4" if cu_v >= ml_v else "#666")
ax2.set_xticks(xe, e_labels)
ax2.set_xlabel("Prompt → Output tokens & Batch")
ax2.set_ylabel("End-to-End Total Throughput (in+out tok/s) ↑")
ax2.set_title("Qwen2.5-7B | End-to-End Serving (prefix_cache=OFF)")
ax2.set_ylim(0, max(max(e_cu_tps), max(e_ml_tps)) * 1.18)
ax2.legend(frameon=True)
fig.tight_layout()
fig.savefig("assets/benchmark_ttft_e2e_7b.png")
plt.close(fig)

# 4. Wykres jakości i ablacji (1.5B + 7B lm-eval)
e_bf15 = json.load(open("results/eval_bf16_1.5b.json"))["results"]
e_rtn15 = json.load(open("results/eval_cutedsl_rtn_1.5b.json"))["results"]
e_cu15 = json.load(open("results/eval_cutedsl_awq_fp16_1.5b_kv-auto_wikitext_gsm8k.json"))["results"]
e_ml15 = json.load(open("results/eval_marlin_awq_1.5b.json"))["results"]
e_fp8 = json.load(open("results/eval_cutedsl_awq_fp16_1.5b_kv-fp8_wikitext_gsm8k.json"))["results"]
e_cu7 = json.load(open("results/eval_cutedsl_awq_fp16_7b_kv-auto_wikitext_gsm8k_arc_challenge.json"))["results"]
e_ml7 = json.load(open("results/eval_marlin_awq_7b_kv-auto_wikitext_gsm8k_arc_challenge.json"))["results"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
labels = ["1.5B\nBF16", "1.5B\nRTN", "1.5B\nNT2\nAWQ", "1.5B\nMarlin\nAWQ", "1.5B\nFP8 KV*", "7B\nNT2\nAWQ", "7B\nMarlin\nAWQ"]
gsm_vals = [
    e_bf15["gsm8k"]["exact_match,strict-match"] * 100,
    e_rtn15["gsm8k"]["exact_match,strict-match"] * 100,
    e_cu15["gsm8k"]["exact_match,strict-match"] * 100,
    e_ml15["gsm8k"]["exact_match,strict-match"] * 100,
    e_fp8["gsm8k"]["exact_match,strict-match"] * 100,
    e_cu7["gsm8k"]["exact_match,strict-match"] * 100,
    e_ml7["gsm8k"]["exact_match,strict-match"] * 100,
]
colors = ["#7f7f7f", "#d62728", "#1f77b4", "#ff7f0e", "#9467bd", "#1f77b4", "#ff7f0e"]
bars = ax1.bar(labels, gsm_vals, color=colors, edgecolor="#333", lw=0.6)
for b, v in zip(bars, gsm_vals):
    ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8.5)
ax1.set_ylabel("GSM8K 5-shot Strict Match (%) ↑")
ax1.set_title("Quality Parity & Quantization Ablation (*uncalibrated FP8 KV)")
ax1.set_ylim(0, 88)

ppl_labels = ["1.5B BF16", "1.5B RTN", "1.5B NT2 AWQ", "1.5B Marlin AWQ", "7B NT2 AWQ", "7B Marlin AWQ"]
ppl_vals = [
    e_bf15["wikitext"]["word_perplexity,none"],
    e_rtn15["wikitext"]["word_perplexity,none"],
    e_cu15["wikitext"]["word_perplexity,none"],
    e_ml15["wikitext"]["word_perplexity,none"],
    e_cu7["wikitext"]["word_perplexity,none"],
    e_ml7["wikitext"]["word_perplexity,none"],
]
p_colors = ["#7f7f7f", "#d62728", "#1f77b4", "#ff7f0e", "#1f77b4", "#ff7f0e"]
bars2 = ax2.barh(ppl_labels, ppl_vals, color=p_colors, edgecolor="#333", lw=0.6)
for b, v in zip(bars2, ppl_vals):
    ax2.text(v + 0.25, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=8.5)
ax2.set_xlabel("WikiText-2 Word Perplexity ↓ (lower is better)")
ax2.set_title("Perplexity Parity (FP8 KV uncalibrated = 73.36, off-scale)")
ax2.set_xlim(0, 19)
ax2.invert_yaxis()
fig.tight_layout()
fig.savefig("assets/quality_ablation.png")
plt.close(fig)
print("Wygenerowano 4 wykresy: benchmark_1_5b.png, benchmark_7b_and_ratio.png, benchmark_ttft_e2e_7b.png, quality_ablation.png")
