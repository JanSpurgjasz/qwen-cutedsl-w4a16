import time
from vllm import LLM, SamplingParams

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
PROMPT = "Wyjaśnij w kilku punktach, dlaczego fuzja kerneli przyspiesza dekodowanie LLM:"
RAG_PROMPT = (
    "Przepisz poniższą funkcję dodając type hinty i docstringi, nie zmieniając logiki:\n"
    "def compute_metrics(values, weights, scale):\n"
    "    total = 0.0\n"
    "    for v, w in zip(values, weights):\n"
    "        total += (v * w) * scale\n"
    "    return total / max(len(values), 1)\n\n"
    "Przepisana funkcja:\n"
)


def bench_standard():
    llm = LLM(
        model=MODEL_ID,
        quantization="awq_marlin",
        dtype="half",
        max_model_len=1024,
        gpu_memory_utilization=0.85,
    )
    params = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True)

    # Rozgrzewka
    _ = llm.generate([PROMPT], SamplingParams(
        temperature=0.0, max_tokens=8), use_tqdm=False)

    for B in (1, 4, 8):
        prompts = [PROMPT] * B
        t0 = time.perf_counter()
        outs = llm.generate(prompts, params, use_tqdm=False)
        dt = time.perf_counter() - t0
        total_tok = sum(len(o.outputs[0].token_ids) for o in outs)
        print(
            f"[vLLM AWQ Marlin | Batch={B}] {total_tok} tok w {dt:.3f}s -> "
            f"{total_tok / dt:.1f} tok/s łącznie ({(total_tok / B) / dt:.1f} tok/s/strumień)"
        )
    print("\n--- Fragment odpowiedzi (vLLM AWQ) ---\n",
          outs[0].outputs[0].text[:260])


def bench_speculative():
    llm = LLM(
        model=MODEL_ID,
        quantization="awq_marlin",
        dtype="half",
        max_model_len=1024,
        gpu_memory_utilization=0.85,
        speculative_config={
            "method": "ngram",
            "num_speculative_tokens": 4,
            "prompt_lookup_max": 4,
        },
    )
    params = SamplingParams(temperature=0.0, max_tokens=200)
    _ = llm.generate([RAG_PROMPT], SamplingParams(
        temperature=0.0, max_tokens=8), use_tqdm=False)

    t0 = time.perf_counter()
    outs = llm.generate([RAG_PROMPT], params, use_tqdm=False)
    dt = time.perf_counter() - t0
    gen = len(outs[0].outputs[0].token_ids)
    print(
        f"[vLLM N-Gram Spec | Batch=1] {gen} tok w {dt:.3f}s -> {gen / dt:.1f} tok/s")


if __name__ == "__main__":
    bench_standard()
    # Odkomentuj jako osobny przebieg (albo wywołaj po zwolnieniu VRAM), żeby sprawdzić spekulację:
    # bench_speculative()
