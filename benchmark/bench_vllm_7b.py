import argparse
import json
import time
import torch
from vllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["cutedsl_awq_fp16", "awq_marlin"], required=True)
    parser.add_argument("--out-tokens", type=int, default=256)
    parser.add_argument("--batches", type=str, default="1,4,8,16,32,64,128,256")
    args = parser.parse_args()

    batch_sizes = [int(x) for x in args.batches.split(",")]
    quant = "cutedsl_awq" if args.backend == "cutedsl_awq_fp16" else None

    llm = LLM(
        model="Qwen/Qwen2.5-7B-Instruct-AWQ",
        quantization=quant,
        dtype="float16",
        kv_cache_dtype="auto",
        max_model_len=512,
        max_num_seqs=max(batch_sizes),
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.90,
        enforce_eager=False,
    )

    sp_warm = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    sp_bench = SamplingParams(temperature=0.0, max_tokens=args.out_tokens, ignore_eos=True)

    results = {
        "backend": args.backend,
        "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
        "dtype": "float16",
        "kv_cache_dtype": "auto",
        "out_tokens": args.out_tokens,
        "gpu": torch.cuda.get_device_name(0),
        "measurements": [],
    }

    print(f"\n=== 7B BENCHMARK 1:1 | backend={args.backend} | kv=auto ===")
    print(f"{'Batch':>6} | {'Czas (s)':>8} | {'Total tok/s':>12} | {'Per-stream tok/s':>16} | {'Step (ms)':>9}")
    print("-" * 64)

    for bs in batch_sizes:
        prompts = [f"Explain GPU memory coalescing and warp occupancy on Ada Lovelace. Ref={i}:" for i in range(bs)]
        _ = llm.generate(prompts, sp_warm, use_tqdm=False)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sp_bench, use_tqdm=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        gen_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        tot_tps = gen_tokens / dt
        results["measurements"].append({
            "batch": bs,
            "time_s": round(dt, 4),
            "total_tok_s": round(tot_tps, 2),
            "per_stream_tok_s": round(tot_tps / bs, 2),
            "step_ms": round((dt / args.out_tokens) * 1e3, 3),
        })
        print(f"{bs:>6} | {dt:>8.3f} | {tot_tps:>12.1f} | {tot_tps/bs:>16.1f} | {(dt/args.out_tokens)*1e3:>9.2f}")

    out_path = f"results/scale7b_{args.backend}_auto.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nZapisano: {out_path}")


if __name__ == "__main__":
    main()
