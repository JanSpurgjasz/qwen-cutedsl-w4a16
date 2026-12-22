import argparse
import time
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["cutedsl", "awq_marlin"], default="cutedsl")
    args = p.parse_args()

    if args.backend == "cutedsl":
        model_id, quant, dtype = "Qwen/Qwen2.5-1.5B-Instruct", "cutedsl_w4a16", "bfloat16"
    else:
        model_id, quant, dtype = "Qwen/Qwen2.5-1.5B-Instruct-AWQ", "awq_marlin", "half"

    tok = AutoTokenizer.from_pretrained(model_id)
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Wyjaśnij w kilku punktach, dlaczego fuzja kerneli przyspiesza dekodowanie LLM."}],
        tokenize=False,
        add_generation_prompt=True,
    )

    llm = LLM(
        model=model_id,
        quantization=quant,
        dtype=dtype,
        max_model_len=1024,
        gpu_memory_utilization=0.85,
    )
    warm_params = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    params = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True)

    print(f"\n=== FINAL BENCHMARK: vLLM [{args.backend}] ===")
    for B in (1, 4, 8, 16, 32, 64):
        prompts = [prompt] * B
        _ = llm.generate(prompts, warm_params, use_tqdm=False)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, params, use_tqdm=False)
        dt = time.perf_counter() - t0
        total_tok = sum(len(o.outputs[0].token_ids) for o in outs)
        print(
            f"  [Batch={B:2d}] {total_tok:5d} tok w {dt:.3f}s -> "
            f"{total_tok / dt:7.1f} tok/s łącznie ({(total_tok / B) / dt:5.1f} tok/s/strumień)"
        )

if __name__ == "__main__":
    main()
