import argparse
import json
import os
import statistics
import subprocess
import sys
import time

MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
PDF_PROMPT_LEN = 32000   # ~32k tok (zostawia miejsce na 256 tok odpowiedzi w 32768 ctx)
GEN_TOKENS = 128


def make_pdf_tokens(seq_len: int, seed: int) -> list[int]:
    # Powtarzalna, ale niejednorodna sekwencja udająca wielostronicowy PDF (bez cache hitów między rundami)
    return [300 + ((seed * 131 + i * 17 + (i // 256) * 53) % 25000) for i in range(seq_len)]


def run_worker(mode: str, out_json: str) -> None:
    import torch
    from vllm import LLM, SamplingParams

    quant = None if mode == "marlin" else "cutedsl_awq"
    llm = LLM(
        model=MODEL,
        dtype="float16",
        quantization=quant,
        max_model_len=32768,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        enforce_eager=False,
    )

    sp_pf = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    sp_dec = SamplingParams(temperature=0.0, max_tokens=GEN_TOKENS, ignore_eos=True)

    # Warmup
    llm.generate([{"prompt_token_ids": make_pdf_tokens(512, 0)}], sp_pf, use_tqdm=False)
    llm.generate([{"prompt_token_ids": make_pdf_tokens(64, 1)}], sp_dec, use_tqdm=False)

    # A. Prefill 32k (1 user, PDF ~32 000 tok)
    llm.generate([{"prompt_token_ids": make_pdf_tokens(PDF_PROMPT_LEN, 2)}], sp_pf, use_tqdm=False)
    pf32_times = []
    for r in range(3):
        t0 = time.perf_counter()
        llm.generate([{"prompt_token_ids": make_pdf_tokens(PDF_PROMPT_LEN, 10 + r)}], sp_pf, use_tqdm=False)
        pf32_times.append(time.perf_counter() - t0)
    pf32_s = statistics.median(pf32_times)

    # B. 1-user Decode przy krótkim kontekście (64 tok -> 128 out)
    t_pf64 = []
    for r in range(3):
        t0 = time.perf_counter()
        llm.generate([{"prompt_token_ids": make_pdf_tokens(64, 20 + r)}], sp_pf, use_tqdm=False)
        t_pf64.append(time.perf_counter() - t0)
    pf64_s = statistics.median(t_pf64)

    t_tot64 = []
    for r in range(5):
        t0 = time.perf_counter()
        llm.generate([{"prompt_token_ids": make_pdf_tokens(64, 30 + r)}], sp_dec, use_tqdm=False)
        t_tot64.append(time.perf_counter() - t0)
    tot64_s = statistics.median(t_tot64)
    dec64_s = max(tot64_s - pf64_s, 1e-6)

    # C. 1-user Decode PO 32k PDF-ie (32 000 tok -> 128 out)
    t_tot32k = []
    for r in range(2):
        t0 = time.perf_counter()
        llm.generate([{"prompt_token_ids": make_pdf_tokens(PDF_PROMPT_LEN, 50 + r)}], sp_dec, use_tqdm=False)
        t_tot32k.append(time.perf_counter() - t0)
    tot32k_s = statistics.median(t_tot32k)
    dec32k_s = max(tot32k_s - pf32_s, 1e-6)

    res = {
        "mode": mode,
        "prefill_32k_tokens": PDF_PROMPT_LEN,
        "prefill_32k_ms": round(pf32_s * 1000.0, 1),
        "prefill_32k_tok_s": round(PDF_PROMPT_LEN / pf32_s, 1),
        "decode_b1_ctx64_tok_s": round((GEN_TOKENS - 1) / dec64_s, 2),
        "decode_b1_ctx64_ms_per_tok": round((dec64_s * 1000.0) / (GEN_TOKENS - 1), 3),
        "decode_b1_ctx32k_tok_s": round((GEN_TOKENS - 1) / dec32k_s, 2),
        "decode_b1_ctx32k_ms_per_tok": round((dec32k_s * 1000.0) / (GEN_TOKENS - 1), 3),
        "e2e_32k_plus_128_s": round(tot32k_s, 2),
    }
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)


def profile_decode_step(mode: str) -> None:
    """Profiluje czysty krok B=1 na 1 warstwie + pełny 28-warstwowy model (CUDA Events + torch.profiler)."""
    import torch
    from vllm import LLM, SamplingParams

    quant = None if mode == "marlin" else "cutedsl_awq"
    trace_dir = f"results/vllm_trace_{mode}"
    os.makedirs(trace_dir, exist_ok=True)
    os.environ["VLLM_TORCH_PROFILER_DIR"] = trace_dir

    llm = LLM(
        model=MODEL,
        dtype="float16",
        quantization=quant,
        max_model_len=4096,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        enforce_eager=False,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=20, ignore_eos=True)
    llm.generate([{"prompt_token_ids": make_pdf_tokens(64, 1)}], sp, use_tqdm=False)

    llm.start_profile()
    llm.generate([{"prompt_token_ids": make_pdf_tokens(64, 99)}], sp, use_tqdm=False)
    llm.stop_profile()
    print(f"[{mode}] Zapisano trace vLLM do {trace_dir}/")


def summarize_trace(trace_dir: str, label: str) -> None:
    import glob, gzip
    files = sorted(glob.glob(f"{trace_dir}/*.json*"))
    if not files:
        print(f"[{label}] Brak plików trace w {trace_dir}")
        return
    path = files[-1]
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        data = json.load(f)
    events = data.get("traceEvents", [])
    by_name = {}
    for ev in events:
        if ev.get("ph") == "X" and ev.get("cat") in ("kernel", "gpu_memcpy"):
            name = ev.get("name", "unknown")
            dur = ev.get("dur", 0.0)
            cnt, tot = by_name.get(name, (0, 0.0))
            by_name[name] = (cnt + 1, tot + dur)
    ranked = sorted(by_name.items(), key=lambda kv: kv[1][1], reverse=True)
    total_us = sum(v[1] for _, v in ranked) or 1.0
    print(f"\n=== TOP 15 KERNELI GPU (vLLM profiler — {label}, suma={total_us/1000:.2f} ms) ===")
    print(f"{'%':>5} | {'Sum ms':>8} | {'Calls':>6} | {'Avg us':>8} | Kernel")
    print("-" * 105)
    for name, (cnt, tot) in ranked[:15]:
        short = name if len(name) <= 68 else name[:65] + "..."
        print(f"{100*tot/total_us:5.1f} | {tot/1000:8.2f} | {cnt:6d} | {tot/cnt:8.1f} | {short}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["marlin", "cutedsl"], default=None)
    parser.add_argument("--profile", choices=["marlin", "cutedsl"], default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.worker:
        run_worker(args.worker, args.out)
        return
    if args.profile:
        profile_decode_step(args.profile)
        return

    os.makedirs("results", exist_ok=True)
    data = {}
    for mode in ("marlin", "cutedsl"):
        out_p = f"results/bench_32k_{mode}.json"
        env = os.environ.copy()
        if mode == "cutedsl":
            env["CUTEDSL_FUSE_SWIGLU"] = "1"
        print(f"\n>>> Benchmark 32k PDF + 1-user Decode: {mode} ...", flush=True)
        subprocess.run([sys.executable, __file__, "--worker", mode, "--out", out_p], env=env, check=True)
        data[mode] = json.load(open(out_p))

    m, c = data["marlin"], data["cutedsl"]
    print("\n" + "=" * 86)
    print("  QWEN2.5-7B-AWQ: PREFILL 32K (PDF) + 1-USER DECODE (RTX 4070 Ti Super)")
    print("=" * 86)
    print(f"{'Metryka':<34} | {'AWQ-Marlin':>14} | {'CuTeDSL-AWQ':>14} | {'Speedup':>10}")
    print("-" * 86)
    print(f"{'Prefill 32k tok (tok/s)':<34} | {m['prefill_32k_tok_s']:>12.1f}/s | {c['prefill_32k_tok_s']:>12.1f}/s | {c['prefill_32k_tok_s']/m['prefill_32k_tok_s']:>9.2f}x")
    print(f"{'Prefill 32k TTFT (s)':<34} | {m['prefill_32k_ms']/1000:>13.2f}s | {c['prefill_32k_ms']/1000:>13.2f}s | {m['prefill_32k_ms']/c['prefill_32k_ms']:>9.2f}x")
    print(f"{'Decode B=1 @ ctx=64 (tok/s)':<34} | {m['decode_b1_ctx64_tok_s']:>12.2f}/s | {c['decode_b1_ctx64_tok_s']:>12.2f}/s | {c['decode_b1_ctx64_tok_s']/m['decode_b1_ctx64_tok_s']:>9.2f}x")
    print(f"{'Decode B=1 @ ctx=32k (tok/s)':<34} | {m['decode_b1_ctx32k_tok_s']:>12.2f}/s | {c['decode_b1_ctx32k_tok_s']:>12.2f}/s | {c['decode_b1_ctx32k_tok_s']/m['decode_b1_ctx32k_tok_s']:>9.2f}x")
    print(f"{'E2E 32k PDF + 128 out (s)':<34} | {m['e2e_32k_plus_128_s']:>13.2f}s | {c['e2e_32k_plus_128_s']:>13.2f}s | {m['e2e_32k_plus_128_s']/c['e2e_32k_plus_128_s']:>9.2f}x")

    # Profiling vLLM obu backendów na B=1 (20 tokenów)
    for mode in ("marlin", "cutedsl"):
        env = os.environ.copy()
        if mode == "cutedsl":
            env["CUTEDSL_FUSE_SWIGLU"] = "1"
        print(f"\n>>> vLLM Torch Profiler (B=1 decode): {mode} ...", flush=True)
        subprocess.run([sys.executable, __file__, "--profile", mode], env=env, check=True)
        summarize_trace(f"results/vllm_trace_{mode}", mode)


if __name__ == "__main__":
    main()
