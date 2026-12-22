import time
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Wyjaśnij w kilku punktach, dlaczego fuzja kerneli przyspiesza dekodowanie LLM."}],
        tokenize=False,
        add_generation_prompt=True,
    )

    llm = LLM(
        model=MODEL_ID,
        quantization="cutedsl_w4a16",
        dtype="bfloat16",
        max_model_len=1024,
        gpu_memory_utilization=0.85,
    )
    params = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True)

    # Rozgrzewka
    _ = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=8), use_tqdm=False)

    for B in (1, 4, 8, 16, 32):
        t0 = time.perf_counter()
        outs = llm.generate([prompt] * B, params, use_tqdm=False)
        dt = time.perf_counter() - t0
        total_tok = sum(len(o.outputs[0].token_ids) for o in outs)
        print(
            f"[vLLM + CuTeDSL W4A16 | Batch={B}] {total_tok} tok w {dt:.3f}s -> "
            f"{total_tok / dt:.1f} tok/s łącznie ({(total_tok / B) / dt:.1f} tok/s/strumień)"
        )
    print("\n--- Fragment odpowiedzi ---\n", outs[0].outputs[0].text[:300])

if __name__ == "__main__":
    main()
