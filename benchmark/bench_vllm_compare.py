import argparse
import json
import time
import torch
from vllm import LLM, SamplingParams


CONFIGS = {
    "cutedsl": ("Qwen/Qwen2.5-1.5B-Instruct", "cutedsl_w4a16", "bfloat16"),
    "cutedsl_awq_bf16": ("Qwen/Qwen2.5-1.5B-Instruct-AWQ", "cutedsl_awq", "bfloat16"),
    "cutedsl_awq_fp16": ("Qwen/Qwen2.5-1.5B-Instruct-AWQ", "cutedsl_awq", "float16"),
    "bf16": ("Qwen/Qwen2.5-1.5B-Instruct", None, "bfloat16"),
    "awq_marlin": ("Qwen/Qwen2.5-1.5B-Instruct-AWQ", None, "float16"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=list(CONFIGS.keys()), required=True)
    parser.add_argument("--out-tokens", type=int, default=256)
    parser.add_argument("--kv-dtype", choices=["fp8", "auto"], default="fp8")
    parser.add_argument("--batches", type=str, default="1,4,8,16,32,64,128,256,384,512")
    args = parser.parse_args()

    batch_sizes = [int(x) for x in args.batches.split(",")]
    model_id, quant, dtype = CONFIGS[args.backend]

    llm = LLM(
        model=model_id,
        quantization=quant,
        dtype=dtype,
        kv_cache_dtype=args.kv_dtype,
        max_model_len=512,
        max_num_seqs=max(batch_sizes),
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.88,
        enforce_eager=False,
    )

    sp_warm = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    sp_bench = SamplingParams(temperature=0.0, max_tokens=args.out_tokens, ignore_eos=True)

    results = {
        "backend": args.backend,
        "model": model_id,
        "dtype": dtype,
        "kv_cache_dtype": args.kv_dtype,
        "out_tokens": args.out_tokens,
        "gpu": torch.cuda.get_device_name(0),
        "measurements": [],
    }

    print(f"\n=== BENCHMARK 1:1 | backend={args.backend} | dtype={dtype} | kv={args.kv_dtype} ===")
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
        per_tps = tot_tps / bs
        step_ms = (dt / args.out_tokens) * 1e3

        results["measurements"].append({
            "batch": bs,
            "time_s": round(dt, 4),
            "total_tok_s": round(tot_tps, 2),
            "per_stream_tok_s": round(per_tps, 2),
            "step_ms": round(step_ms, 3),
        })
        print(f"{bs:>6} | {dt:>8.3f} | {tot_tps:>12.1f} | {per_tps:>16.1f} | {step_ms:>9.2f}")

    out_path = f"results/scale_{args.backend}_{args.kv_dtype}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nZapisano wyniki do: {out_path}")


if __name__ == "__main__":
    main()
