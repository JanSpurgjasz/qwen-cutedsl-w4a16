import argparse
import time
import torch
from vllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp8-kv", action="store_true", help="Użyj kv_cache_dtype=fp8")
    args = parser.parse_args()

    MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
    BATCH_SIZES = [1, 8, 16, 32, 64, 128, 192, 256]
    OUT_TOKENS = 128

    llm = LLM(
        model=MODEL,
        quantization="cutedsl_w4a16",
        dtype="bfloat16",
        kv_cache_dtype="fp8" if args.fp8_kv else "auto",
        max_model_len=1024,
        gpu_memory_utilization=0.85,
        enforce_eager=False,
    )
    tok = llm.get_tokenizer()

    def make_prompts(bs):
        res = []
        for i in range(bs):
            msg = [
                {"role": "system", "content": "You are a concise GPU systems engineer."},
                {"role": "user", "content": f"In example #{i}, explain GPU memory coalescing on Ada Lovelace."},
            ]
            res.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        return res

    sp_warm = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    sp_bench = SamplingParams(temperature=0.0, max_tokens=OUT_TOKENS, ignore_eos=True)

    tag = "FP8 KV" if args.fp8_kv else "BF16 KV"
    print(f"\n=== vLLM cutedsl_w4a16 ({tag}) ===")
    print(f"{'Batch':>6} | {'Czas (s)':>8} | {'Total tok/s':>12} | {'Per-stream tok/s':>16}")
    print("-" * 52)

    sample_text = ""
    for bs in BATCH_SIZES:
        prompts = make_prompts(bs)
        _ = llm.generate(prompts, sp_warm, use_tqdm=False)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sp_bench, use_tqdm=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        gen_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        tot_tps = gen_tokens / dt
        print(f"{bs:>6} | {dt:>8.3f} | {tot_tps:>12.1f} | {tot_tps / bs:>16.1f}")
        if bs == 1:
            sample_text = outputs[0].outputs[0].text[:240].replace("\n", " ")

    print("\nPróbka tekstu (Batch=1):", sample_text)


if __name__ == "__main__":
    main()
