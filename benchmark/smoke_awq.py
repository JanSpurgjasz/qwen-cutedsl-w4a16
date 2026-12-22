import sys
from vllm import LLM, SamplingParams


def main():
    mode = sys.argv[1]
    quant = None if mode == "marlin" else mode
    dtype = sys.argv[2]

    llm = LLM(
        model="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
        quantization=quant,
        dtype=dtype,
        kv_cache_dtype="auto",
        max_model_len=512,
        gpu_memory_utilization=0.80,
        enforce_eager=True,
    )
    tok = llm.get_tokenizer()
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": "Solve step by step: If a train travels 120 km in 1.5 hours, what is its average speed in m/s?"}],
            tokenize=False, add_generation_prompt=True,
        ),
        tok.apply_chat_template(
            [{"role": "user", "content": "Write a detailed technical explanation of how FlashAttention reduces HBM reads using SRAM tiling and online softmax."}],
            tokenize=False, add_generation_prompt=True,
        ),
    ]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=120), use_tqdm=False)
    print(f"\n=== {mode} ({dtype}) | Zadanie matematyczne ===\n{outs[0].outputs[0].text}")
    print(f"\n=== {mode} ({dtype}) | FlashAttention ===\n{outs[1].outputs[0].text}")


if __name__ == "__main__":
    main()
