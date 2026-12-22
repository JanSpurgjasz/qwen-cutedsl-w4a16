import argparse
import json
import time
import torch
from vllm import LLM, SamplingParams


GENERAL_PROMPT = (
    "Write a detailed technical explanation of how FlashAttention reduces HBM reads "
    "using SRAM tiling and online softmax, including step-by-step equations."
)

CODE_SNIPPET = """import time
import torch

def run_benchmark(fn, iters=100, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    avg_ms = start.elapsed_time(end) / iters
    print(f"Average latency: {avg_ms:.3f} ms")
    return avg_ms"""

FENCE = "`" * 3
CODE_EDIT_PROMPT = (
    "Refactor the following Python CUDA benchmark script to add JSON logging "
    "and type hints, keeping all logic identical:\n\n"
    f"{FENCE}python\n{CODE_SNIPPET}\n{FENCE}\n\n"
    "Provide the complete refactored code below:\n"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "draft", "ngram"], required=True)
    parser.add_argument("--num-spec", type=int, default=5)
    parser.add_argument("--out-tokens", type=int, default=256)
    args = parser.parse_args()

    spec_cfg = None
    if args.mode == "draft":
        spec_cfg = {
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "num_speculative_tokens": args.num_spec,
        }
    elif args.mode == "ngram":
        spec_cfg = {
            "method": "ngram",
            "num_speculative_tokens": args.num_spec,
            "prompt_lookup_max": 4,
        }

    llm = LLM(
        model="Qwen/Qwen2.5-1.5B-Instruct",
        quantization="cutedsl_w4a16",
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        max_model_len=1024,
        gpu_memory_utilization=0.85,
        speculative_config=spec_cfg,
        enforce_eager=False,
    )
    tok = llm.get_tokenizer()

    def fmt(p):
        return tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )

    prompts = {
        "general": fmt(GENERAL_PROMPT),
        "code_edit": fmt(CODE_EDIT_PROMPT),
    }

    sp_warm = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    sp_bench = SamplingParams(temperature=0.0, max_tokens=args.out_tokens, ignore_eos=True)

    out_data = {"mode": args.mode, "num_spec": args.num_spec if spec_cfg else 0, "tasks": {}}
    print(f"\n=== Speculative Decoding B=1 | mode={args.mode} ===")
    for name, prompt in prompts.items():
        _ = llm.generate([prompt], sp_warm, use_tqdm=False)
        torch.cuda.synchronize()

        times = []
        last_text = ""
        n_tok = 0
        for _ in range(3):
            t0 = time.perf_counter()
            res = llm.generate([prompt], sp_bench, use_tqdm=False)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            n_tok = len(res[0].outputs[0].token_ids)
            last_text = res[0].outputs[0].text

        best_dt = min(times)
        tps = n_tok / best_dt
        out_data["tasks"][name] = {
            "tokens": n_tok,
            "time_s": round(best_dt, 4),
            "tok_s": round(tps, 1),
            "preview": last_text[:120].replace("\n", " "),
        }
        preview = last_text[:70].replace("\n", " ")
        print(f"  [{name:<9}] {n_tok} tok w {best_dt:.3f}s -> {tps:>7.1f} tok/s | {preview}")

    out_path = f"results/specdec_{args.mode}.json"
    with open(out_path, "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"Zapisano: {out_path}")


if __name__ == "__main__":
    main()
