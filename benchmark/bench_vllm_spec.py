import argparse
import time
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

PROMPTS = {
    "chat_en": "Explain in 6 concise bullet points why kernel fusion accelerates LLM decoding on modern GPUs.",
    "chat_pl": "Wyjaśnij w 6 zwięzłych punktach, dlaczego fuzja kerneli przyspiesza dekodowanie modeli LLM na GPU.",
    "code_edit": (
        "Add Python type annotations and numpy-style docstrings to the following class without changing logic:\n\n"
        "class RunningStats:\n"
        "    def __init__(self, decay=0.99):\n"
        "        self.decay = decay\n"
        "        self.mean = 0.0\n"
        "        self.var = 0.0\n"
        "        self.count = 0\n"
        "    def update(self, value):\n"
        "        self.count += 1\n"
        "        delta = value - self.mean\n"
        "        self.mean += delta / self.count\n"
        "        self.var += delta * (value - self.mean)\n"
        "    def std(self):\n"
        "        return (self.var / max(self.count - 1, 1)) ** 0.5\n"
    ),
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--backend", choices=["cutedsl", "bf16", "awq_marlin"], default="cutedsl")
    parser.add_argument("--method", choices=["none", "eagle3", "suffix", "ngram"], default="eagle3")
    parser.add_argument("--k", type=int, default=4, help="num_speculative_tokens (k=4 -> M=5 w verify)")
    parser.add_argument("--draft-model", type=str, default="AngelSlim/Qwen3-1.7B_eagle3")
    parser.add_argument("--draft-quant", type=str, default=None, help="np. cutedsl_w4a16")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()

    if args.backend == "cutedsl":
        quant, dtype = "cutedsl_w4a16", "bfloat16"
    elif args.backend == "bf16":
        quant, dtype = None, "bfloat16"
    else:
        quant, dtype = "awq_marlin", "half"

    spec_cfg = None
    if args.method == "eagle3":
        spec_cfg = {
            "method": "eagle3",
            "model": args.draft_model,
            "num_speculative_tokens": args.k,
        }
        if args.draft_quant:
            spec_cfg["quantization"] = args.draft_quant
    elif args.method == "suffix":
        spec_cfg = {"method": "suffix", "num_speculative_tokens": args.k}
    elif args.method == "ngram":
        spec_cfg = {"method": "ngram", "num_speculative_tokens": args.k, "prompt_lookup_max": 4}

    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(
        model=args.model,
        quantization=quant,
        dtype=dtype,
        max_model_len=1024,
        gpu_memory_utilization=0.80,
        speculative_config=spec_cfg,
        enforce_eager=args.eager,
    )

    def fmt(text: str) -> str:
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )

    # Rozgrzewka
    _ = llm.generate([fmt("Write a short Python function that computes factorial.")],
                     SamplingParams(temperature=0.0, max_tokens=32), use_tqdm=False)

    params = SamplingParams(temperature=0.0, max_tokens=256)
    for name, text in PROMPTS.items():
        t0 = time.perf_counter()
        outs = llm.generate([fmt(text)], params, use_tqdm=False)
        dt = time.perf_counter() - t0
        gen = len(outs[0].outputs[0].token_ids)
        dq = f"/{args.draft_quant}" if args.draft_quant else ""
        print(f"[{args.model} | {args.backend} + {args.method}{dq} (k={args.k}) | {name}] {gen} tok w {dt:.3f}s -> {gen / dt:.1f} tok/s")

if __name__ == "__main__":
    main()
