import argparse
import json
import os
import statistics
import subprocess
import sys
import time


MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
PREFILL_LENS = [512, 1024, 2048, 4096]
DECODE_BATCHES = [1, 8, 16, 32, 64]
DECODE_PROMPT_LEN = 64
DECODE_STEPS = 128


def run_worker(mode: str, out_json: str) -> None:
    from vllm import LLM, SamplingParams

    quant = None if mode == "marlin" else "cutedsl_awq"
    llm = LLM(
        model=MODEL,
        dtype="float16",
        quantization=quant,
        max_model_len=4352,
        gpu_memory_utilization=0.78,
        enable_prefix_caching=False,
        enforce_eager=False,
    )

    # Pomocnicza generacja deterministycznych tokenów bez narzutu tokenizera
    def make_prompts(n_req: int, seq_len: int, seed_offset: int):
        return [
            {"prompt_token_ids": [100 + ((seed_offset + r * 31 + i) % 10000) for i in range(seq_len)]}
            for r in range(n_req)
        ]

    sp_prefill = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    sp_decode = SamplingParams(temperature=0.0, max_tokens=DECODE_STEPS, ignore_eos=True)

    # Warmup
    llm.generate(make_prompts(1, 512, 0), sp_prefill, use_tqdm=False)
    llm.generate(make_prompts(1, DECODE_PROMPT_LEN, 1), sp_decode, use_tqdm=False)

    prefill_res = {}
    for L in PREFILL_LENS:
        # 2 równoległe zapytania dla krótkich sekwencji dają stabilniejszy pomiar
        n_req = 4 if L <= 1024 else 2
        total_tok = n_req * L
        # Warmup kształtu
        llm.generate(make_prompts(n_req, L, 10), sp_prefill, use_tqdm=False)
        times = []
        for r in range(5):
            prompts = make_prompts(n_req, L, 100 + r * 17)
            t0 = time.perf_counter()
            llm.generate(prompts, sp_prefill, use_tqdm=False)
            times.append(time.perf_counter() - t0)
        med_s = statistics.median(times)
        prefill_res[str(L)] = {
            "total_tokens": total_tok,
            "latency_ms": round(med_s * 1000.0, 2),
            "tok_s": round(total_tok / med_s, 1),
        }

    # Krótki cooldown termiczny po ciężkim prefillu (identyczny dla obu backendów)
    time.sleep(5.0)

    decode_res = {}
    for B in DECODE_BATCHES:
        steps = 256 if B == 1 else DECODE_STEPS
        n_runs = 5 if B == 1 else 3
        sp_dec = SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True)

        llm.generate(make_prompts(B, DECODE_PROMPT_LEN, 500), sp_dec, use_tqdm=False)
        # Czas samego prefillu (max_tokens=1) żeby odseparować czysty decode
        t_pf = []
        for r in range(n_runs):
            t0 = time.perf_counter()
            llm.generate(make_prompts(B, DECODE_PROMPT_LEN, 600 + r * 13), sp_prefill, use_tqdm=False)
            t_pf.append(time.perf_counter() - t0)
        pf_s = statistics.median(t_pf)

        t_tot = []
        for r in range(n_runs):
            t0 = time.perf_counter()
            llm.generate(make_prompts(B, DECODE_PROMPT_LEN, 700 + r * 19), sp_dec, use_tqdm=False)
            t_tot.append(time.perf_counter() - t0)
        tot_s = statistics.median(t_tot)
        dec_s = max(tot_s - pf_s, 1e-6)
        gen_toks = B * (steps - 1)
        decode_res[str(B)] = {
            "total_ms": round(tot_s * 1000.0, 2),
            "decode_ms": round(dec_s * 1000.0, 2),
            "decode_tok_s": round(gen_toks / dec_s, 1),
            "per_req_tok_s": round((steps - 1) / dec_s, 1),
        }

    with open(out_json, "w") as f:
        json.dump({"mode": mode, "prefill": prefill_res, "decode": decode_res}, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["marlin", "cutedsl_base", "cutedsl_fused"], default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.worker:
        run_worker(args.worker, args.out)
        return

    os.makedirs("results", exist_ok=True)
    modes = [
        ("marlin",        {}),
        ("cutedsl_fused", {"CUTEDSL_FUSE_SWIGLU": "1"}),
    ]
    data = {}
    for mode, extra_env in modes:
        out_path = f"results/e2e_7b_{mode}.json"
        env = os.environ.copy()
        env.update(extra_env)
        print(f"\n>>> Uruchamiam vLLM E2E 7B: {mode} ...", flush=True)
        subprocess.run(
            [sys.executable, __file__, "--worker", mode, "--out", out_path],
            env=env,
            check=True,
        )
        with open(out_path) as f:
            data[mode] = json.load(f)

    print("\n" + "=" * 92)
    print("  END-TO-END vLLM 7B PREFILL (tok/s, enable_prefix_caching=False)")
    print("=" * 92)
    print(f"{'SeqLen (TotTok)':<16} | {'Marlin':>12} | {'CuTeDSL-AWQ':>12} | {'Speedup':>10}")
    print("-" * 62)
    for L in PREFILL_LENS:
        k = str(L)
        m = data["marlin"]["prefill"][k]
        f = data["cutedsl_fused"]["prefill"][k]
        print(f"{L:>4} ({m['total_tokens']:>4} tok)  | {m['tok_s']:>10.1f}/s | {f['tok_s']:>10.1f}/s | {f['tok_s']/m['tok_s']:>9.2f}x")

    print("\n" + "=" * 92)
    print(f"  END-TO-END vLLM 7B DECODE (pure decode tok/s, prompt={DECODE_PROMPT_LEN}, gen={DECODE_STEPS})")
    print("=" * 92)
    print(f"{'Batch B':<16} | {'Marlin':>12} | {'CuTeDSL-AWQ':>12} | {'Speedup':>10}")
    print("-" * 62)
    for B in DECODE_BATCHES:
        k = str(B)
        m = data["marlin"]["decode"][k]
        f = data["cutedsl_fused"]["decode"][k]
        print(f"B={B:<14} | {m['decode_tok_s']:>10.1f}/s | {f['decode_tok_s']:>10.1f}/s | {f['decode_tok_s']/m['decode_tok_s']:>9.2f}x")


if __name__ == "__main__":
    main()
