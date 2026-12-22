import argparse
import json
import statistics
import time
import torch
from vllm import LLM, SamplingParams

import vllm_plugin.cutedsl_w4a16  # rejestracja backendu cutedsl_awq


def make_unique_prompts(tokenizer, num_prompts: int, prompt_len: int) -> list[list[int]]:
    """Tworzy unikalne prompty o dokładnej długości prompt_len tokenów (zero prefix-cache hitów)."""
    base_ids = tokenizer.encode(
        "Explain the GPU memory hierarchy, Tensor Core MMA instructions, warp scheduling, "
        "L2 cache locality, and quantized matrix multiplication optimization in detail. " * 200,
        add_special_tokens=False,
    )
    prompts = []
    for i in range(num_prompts):
        prefix = tokenizer.encode(f"Request #{i:04d} topic analysis: ", add_special_tokens=False)
        shift = (i * 17) % 128
        toks = (prefix + base_ids[shift:])[:prompt_len]
        prompts.append(toks)
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["cutedsl_awq", "awq_marlin"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--tag", default="7b")
    args = ap.parse_args()

    llm = LLM(
        model=args.model,
        quantization=args.backend,
        dtype="float16",
        kv_cache_dtype="auto",
        max_model_len=4096,
        max_num_batched_tokens=8192,
        max_num_seqs=128,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,   # Krytyczne dla uczciwego pomiaru TTFT / Prefill!
        disable_log_stats=True,
    )
    tok = llm.get_tokenizer()

    # Warmup wszystkich ścieżek
    warm_p = [{"prompt_token_ids": p} for p in make_unique_prompts(tok, 4, 256)]
    llm.generate(warm_p, SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True), use_tqdm=False)

    results = {"backend": args.backend, "model": args.model, "ttft": [], "e2e": []}

    print(f"\n=== 1. TTFT & PREFILL ({args.model} | backend={args.backend} | kv=auto | prefix_cache=OFF) ===")
    print(" Prompt | Batch |  TTFT (ms) | Prefill tok/s")
    print("-" * 48)
    sp_ttft = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    for plen, batch in [(512, 1), (1024, 1), (2048, 1), (3072, 1), (512, 8), (1024, 4), (2048, 4)]:
        prompts = [{"prompt_token_ids": p} for p in make_unique_prompts(tok, batch, plen)]
        # 1 warmup + 3 pomiary (mediana)
        llm.generate(prompts, sp_ttft, use_tqdm=False)
        times = []
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            llm.generate(prompts, sp_ttft, use_tqdm=False)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        med = statistics.median(times)
        prefill_tps = (plen * batch) / med
        print(f"{plen:>7} | {batch:>5} | {med*1000:>10.1f} | {prefill_tps:>13.1f}")
        results["ttft"].append({"prompt_len": plen, "batch": batch, "ttft_ms": med * 1000.0, "prefill_tok_s": prefill_tps})

    print(f"\n=== 2. END-TO-END ({args.model} | backend={args.backend} | kv=auto | prefix_cache=OFF) ===")
    print(" Prompt -> Out | Batch | E2E (s) | Total tok/s (in+out) | Out tok/s")
    print("-" * 72)
    for plen, olen, batch in [
        (1024, 128, 1),
        (2048, 128, 1),
        (512,  128, 16),
        (1024, 128, 16),
        (512,  128, 64),
    ]:
        prompts = [{"prompt_token_ids": p} for p in make_unique_prompts(tok, batch, plen)]
        sp = SamplingParams(temperature=0.0, max_tokens=olen, ignore_eos=True)
        llm.generate(prompts, sp, use_tqdm=False)
        times = []
        for _ in range(2):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            llm.generate(prompts, sp, use_tqdm=False)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        med = min(times)
        tot_tps = batch * (plen + olen) / med
        out_tps = batch * olen / med
        print(f" {plen:>4} -> {olen:<4}  | {batch:>5} | {med:>7.3f} | {tot_tps:>20.1f} | {out_tps:>9.1f}")
        results["e2e"].append({
            "prompt_len": plen, "out_len": olen, "batch": batch,
            "e2e_s": med, "total_tok_s": tot_tps, "out_tok_s": out_tps,
        })

    out_path = f"results/e2e_ttft_{args.tag}_{args.backend}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nZapisano: {out_path}")


if __name__ == "__main__":
    main()
