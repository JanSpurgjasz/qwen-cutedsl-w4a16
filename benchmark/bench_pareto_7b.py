import argparse
import json
import os
import statistics
import subprocess
import sys
import time


MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
CONCURRENCIES = [1, 2, 4, 8, 16, 32, 64]

# Scenariusz A (Cold): 1024 input + 128 output, prefix_caching=False
COLD_INPUT_LEN = 1024
COLD_OUT_LEN = 128

# Scenariusz B (Cached RAG/System): 1536 cached + 512 uncached input + 128 output, prefix_caching=True
CACHED_PREFIX_LEN = 1536
CACHED_UNIQUE_LEN = 512
CACHED_OUT_LEN = 128


def make_cold_prompts(batch: int, seq_len: int, seed: int):
    return [
        {"prompt_token_ids": [200 + ((seed * 97 + r * 37 + i) % 12000) for i in range(seq_len)]}
        for r in range(batch)
    ]


def make_cached_prompts(batch: int, shared_prefix: list[int], unique_len: int, seed: int):
    return [
        {
            "prompt_token_ids": shared_prefix
            + [15000 + ((seed * 89 + r * 41 + i) % 12000) for i in range(unique_len)]
        }
        for r in range(batch)
    ]


def run_scenario(mode: str, scenario: str, out_json: str) -> None:
    from vllm import LLM, SamplingParams

    quant = None if mode == "marlin" else "cutedsl_awq"
    use_cache = scenario == "cached"
    llm = LLM(
        model=MODEL,
        dtype="float16",
        quantization=quant,
        max_model_len=4096,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=use_cache,
        enforce_eager=False,
    )

    out_len = CACHED_OUT_LEN if use_cache else COLD_OUT_LEN
    sp_ttft = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    sp_full = SamplingParams(temperature=0.0, max_tokens=out_len, ignore_eos=True)

    shared_prefix = [500 + (i % 8000) for i in range(CACHED_PREFIX_LEN)]

    # Warmup silnika
    if use_cache:
        llm.generate([{"prompt_token_ids": shared_prefix + [9001, 9002]}], sp_ttft, use_tqdm=False)
        llm.generate(make_cached_prompts(1, shared_prefix, CACHED_UNIQUE_LEN, 0), sp_full, use_tqdm=False)
    else:
        llm.generate(make_cold_prompts(1, COLD_INPUT_LEN, 0), sp_full, use_tqdm=False)

    points = []
    for B in CONCURRENCIES:
        rounds = 3 if B <= 16 else 2

        # Warmup danego batcha (dla cached: upewnia się też, że prefix siedzi w KV cache)
        if use_cache:
            llm.generate([{"prompt_token_ids": shared_prefix + [9100 + B]}], sp_ttft, use_tqdm=False)
            llm.generate(make_cached_prompts(B, shared_prefix, CACHED_UNIQUE_LEN, 10 + B), sp_full, use_tqdm=False)
        else:
            llm.generate(make_cold_prompts(B, COLD_INPUT_LEN, 10 + B), sp_full, use_tqdm=False)

        ttft_times = []
        e2e_times = []
        for r in range(rounds):
            if use_cache:
                # Zapewnij gorący prefix przed pomiarem
                llm.generate([{"prompt_token_ids": shared_prefix + [9500 + r]}], sp_ttft, use_tqdm=False)
                p_ttft = make_cached_prompts(B, shared_prefix, CACHED_UNIQUE_LEN, 100 + B * 10 + r)
                p_full = make_cached_prompts(B, shared_prefix, CACHED_UNIQUE_LEN, 500 + B * 10 + r)
            else:
                p_ttft = make_cold_prompts(B, COLD_INPUT_LEN, 100 + B * 10 + r)
                p_full = make_cold_prompts(B, COLD_INPUT_LEN, 500 + B * 10 + r)

            t0 = time.perf_counter()
            llm.generate(p_ttft, sp_ttft, use_tqdm=False)
            ttft_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            llm.generate(p_full, sp_full, use_tqdm=False)
            e2e_times.append(time.perf_counter() - t0)

        ttft_s = statistics.median(ttft_times)
        e2e_s = statistics.median(e2e_times)
        dec_s = max(e2e_s - ttft_s, 1e-6)

        cached_tok = CACHED_PREFIX_LEN if use_cache else 0
        input_tok = CACHED_UNIQUE_LEN if use_cache else COLD_INPUT_LEN
        total_tok_all = B * (cached_tok + input_tok + out_len)
        total_tok_uncached = B * (input_tok + out_len)
        total_out = B * out_len

        points.append({
            "concurrency": B,
            "cached_tok_per_req": cached_tok,
            "input_tok_per_req": input_tok,
            "output_tok_per_req": out_len,
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "e2e_ms": round(e2e_s * 1000.0, 2),
            "tpot_ms": round((dec_s * 1000.0) / max(out_len - 1, 1), 2),
            "e2e_interactivity_tok_s": round(out_len / e2e_s, 2),
            "decode_interactivity_tok_s": round((out_len - 1) / dec_s, 2),
            "total_throughput_tok_s": round(total_tok_all / e2e_s, 1),
            "uncached_throughput_tok_s": round(total_tok_uncached / e2e_s, 1),
            "output_throughput_tok_s": round(total_out / e2e_s, 1),
        })

    with open(out_json, "w") as f:
        json.dump({"mode": mode, "scenario": scenario, "points": points}, f, indent=2)


def plot_charts(all_data: dict) -> None:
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
        "font.size": 10.5,
    })

    # ------------------------------------------------------------------
    # Wykres 1: Pareto — Total Throughput (input+output+cached) vs E2E Interactivity
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0), dpi=300)
    panels = [
        (
            axes[0],
            "cold",
            "Cold Prefill + Decode (1024 in + 128 out, no cache)",
            "Total Throughput: input + output (tok/s)",
        ),
        (
            axes[1],
            "cached",
            "Prefix-Cached Serving (1536 cached + 512 in + 128 out)",
            "Effective Throughput: input + output + cached (tok/s)",
        ),
    ]

    for ax, sc_key, title, ylabel in panels:
        m_pts = all_data["marlin"][sc_key]["points"]
        c_pts = all_data["cutedsl"][sc_key]["points"]

        mx = [p["e2e_interactivity_tok_s"] for p in m_pts]
        my = [p["total_throughput_tok_s"] for p in m_pts]
        cx = [p["e2e_interactivity_tok_s"] for p in c_pts]
        cy = [p["total_throughput_tok_s"] for p in c_pts]

        ax.plot(mx, my, "-o", color="#f85149", linewidth=2.3, markersize=7, label="AWQ-Marlin (vLLM default)")
        ax.plot(cx, cy, "-s", color="#3fb950", linewidth=2.6, markersize=7.5, label="CuTeDSL-AWQ (NT2 + Fused SwiGLU)")

        for p in c_pts:
            b = p["concurrency"]
            ax.annotate(
                f"B={b}",
                (p["e2e_interactivity_tok_s"], p["total_throughput_tok_s"]),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=8.5,
                color="#7ee787",
                fontweight="bold",
            )
        for p in m_pts:
            b = p["concurrency"]
            if b in (1, 8, 64):
                ax.annotate(
                    f"B={b}",
                    (p["e2e_interactivity_tok_s"], p["total_throughput_tok_s"]),
                    textcoords="offset points",
                    xytext=(-16, -13),
                    fontsize=8,
                    color="#ffa198",
                )

        # Wyróżnienie maksymalnego przyspieszenia na końcu krzywej (B=64)
        gain_tp = cy[-1] / my[-1]
        gain_it = cx[-1] / mx[-1]
        ax.text(
            0.03, 0.94,
            f"Peak B=64: {cy[-1]:,.0f} vs {my[-1]:,.0f} tok/s ({gain_tp:.2f}x)\n"
            f"E2E Interactivity @ B=64: {cx[-1]:.1f} vs {mx[-1]:.1f} tok/s/user ({gain_it:.2f}x)",
            transform=ax.transAxes,
            va="top", ha="left", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#0d1117", edgecolor="#3fb950", alpha=0.92),
        )

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("E2E Interactivity (output tok/s per user = out_len / E2E latency)  →  Better", fontsize=9.8)
        ax.set_ylabel(ylabel + "  →  Better", fontsize=9.8)
        ax.grid(True, alpha=0.7)
        ax.legend(loc="lower right", frameon=True, facecolor="#0d1117", edgecolor="#30363d")

    fig.suptitle(
        "Pareto Frontier: Qwen2.5-7B-Instruct-AWQ on RTX 4070 Ti Super (vLLM V1, FP16, CUDA Graphs)",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("assets/pareto_throughput_vs_interactivity.png", dpi=300)
    plt.savefig("assets/pareto_throughput_vs_interactivity.svg")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Wykres 2: Prefill Throughput + TTFT Comparison (E2E 7B)
    # ------------------------------------------------------------------
    e2e_m_path = "results/e2e_7b_marlin.json"
    e2e_c_path = "results/e2e_7b_cutedsl_fused.json"
    if os.path.exists(e2e_m_path) and os.path.exists(e2e_c_path):
        e2e_m = json.load(open(e2e_m_path))
        e2e_c = json.load(open(e2e_c_path))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=300)

        lens = ["512", "1024", "2048", "4096"]
        m_pf = [e2e_m["prefill"][k]["tok_s"] for k in lens]
        c_pf = [e2e_c["prefill"][k]["tok_s"] for k in lens]
        x = np.arange(len(lens))
        w = 0.36
        b1 = ax1.bar(x - w / 2, m_pf, w, color="#f85149", label="AWQ-Marlin")
        b2 = ax1.bar(x + w / 2, c_pf, w, color="#3fb950", label="CuTeDSL-AWQ (NT2 + Fused SwiGLU)")
        for i in range(len(lens)):
            ax1.text(x[i] + w / 2, c_pf[i] + 150, f"{c_pf[i]/m_pf[i]:.2f}×", ha="center", va="bottom",
                     color="#7ee787", fontweight="bold", fontsize=9.5)
        ax1.set_xticks(x)
        ax1.set_xticklabels([f"{l} tok" for l in lens])
        ax1.set_ylabel("Prefill Throughput (tok/s)")
        ax1.set_title("End-to-End vLLM 7B Prefill Throughput", fontweight="bold")
        ax1.set_ylim(0, max(c_pf) * 1.18)
        ax1.grid(True, axis="y", alpha=0.6)
        ax1.legend(facecolor="#0d1117", edgecolor="#30363d")

        # Panel 2: TTFT (Cold 1024 tok) vs Concurrency B=1..64
        m_pts = all_data["marlin"]["cold"]["points"]
        c_pts = all_data["cutedsl"]["cold"]["points"]
        bs = [str(p["concurrency"]) for p in m_pts]
        m_ttft = [p["ttft_ms"] for p in m_pts]
        c_ttft = [p["ttft_ms"] for p in c_pts]
        x2 = np.arange(len(bs))
        ax2.plot(x2, m_ttft, "-o", color="#f85149", linewidth=2.2, label="AWQ-Marlin TTFT")
        ax2.plot(x2, c_ttft, "-s", color="#3fb950", linewidth=2.5, label="CuTeDSL-AWQ TTFT")
        for i in (0, 3, 5, 6):
            ax2.annotate(
                f"-{(1 - c_ttft[i]/m_ttft[i])*100:.0f}%",
                (x2[i], c_ttft[i]),
                textcoords="offset points", xytext=(0, -15), ha="center",
                color="#7ee787", fontweight="bold", fontsize=8.8,
            )
        ax2.set_xticks(x2)
        ax2.set_xticklabels([f"B={b}" for b in bs])
        ax2.set_ylabel("Time to First Token — TTFT (ms)  ↓  Lower is Better")
        ax2.set_title("TTFT vs Concurrency (1024-tok Cold Prompt)", fontweight="bold")
        ax2.grid(True, alpha=0.6)
        ax2.legend(facecolor="#0d1117", edgecolor="#30363d")

        fig.suptitle(
            "Qwen2.5-7B-Instruct-AWQ: Prefill Throughput & TTFT Latency Reduction",
            fontsize=13, fontweight="bold", y=0.98,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig("assets/prefill_and_ttft_7b.png", dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-mode", choices=["marlin", "cutedsl"], default=None)
    parser.add_argument("--worker-scenario", choices=["cold", "cached"], default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.worker_mode:
        run_scenario(args.worker_mode, args.worker_scenario, args.out)
        return

    all_data = {"marlin": {}, "cutedsl": {}}
    if args.plot_only and os.path.exists("results/pareto_7b.json"):
        all_data = json.load(open("results/pareto_7b.json"))
    else:
        for mode in ("marlin", "cutedsl"):
            for sc in ("cold", "cached"):
                out_p = f"results/pareto_7b_{mode}_{sc}.json"
                env = os.environ.copy()
                if mode == "cutedsl":
                    env["CUTEDSL_FUSE_SWIGLU"] = "1"
                print(f"\n>>> Pareto 7B: mode={mode}, scenario={sc} ...", flush=True)
                subprocess.run(
                    [sys.executable, __file__, "--worker-mode", mode, "--worker-scenario", sc, "--out", out_p],
                    env=env,
                    check=True,
                )
                all_data[mode][sc] = json.load(open(out_p))
        with open("results/pareto_7b.json", "w") as f:
            json.dump(all_data, f, indent=2)

    plot_charts(all_data)

    for sc, label in [
        ("cold", "COLD PREFILL+DECODE (1024 in + 128 out, prefix_cache=OFF)"),
        ("cached", "PREFIX-CACHED SERVING (1536 cached + 512 in + 128 out, prefix_cache=ON)"),
    ]:
        print("\n" + "=" * 108)
        print(f"  PARETO 7B — {label}")
        print("=" * 108)
        print(f"{'B':>3} | {'Marlin Total':>13} | {'CuTe Total':>13} | {'TP Gain':>7} | {'Marlin E2E':>12} | {'CuTe E2E':>12} | {'Int Gain':>8} | {'TTFT (ML->CuTe)':>17}")
        print("-" * 108)
        for mp, cp in zip(all_data["marlin"][sc]["points"], all_data["cutedsl"][sc]["points"]):
            print(
                f"{mp['concurrency']:>3} | "
                f"{mp['total_throughput_tok_s']:>11.1f}/s | "
                f"{cp['total_throughput_tok_s']:>11.1f}/s | "
                f"{cp['total_throughput_tok_s']/mp['total_throughput_tok_s']:>6.2f}x | "
                f"{mp['e2e_interactivity_tok_s']:>9.1f} u/s | "
                f"{cp['e2e_interactivity_tok_s']:>9.1f} u/s | "
                f"{cp['e2e_interactivity_tok_s']/mp['e2e_interactivity_tok_s']:>7.2f}x | "
                f"{mp['ttft_ms']:>6.0f} -> {cp['ttft_ms']:>6.0f}ms"
            )
    print("\nZapisano wykresy: assets/pareto_throughput_vs_interactivity.png (+ .svg) oraz assets/prefill_and_ttft_7b.png")


if __name__ == "__main__":
    main()
