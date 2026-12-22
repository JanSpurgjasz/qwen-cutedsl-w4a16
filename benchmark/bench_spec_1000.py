import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from patchers.qwen25 import patch_qwen25_hybrid
from patchers.suffix_spec_decode import Qwen25SuffixSpecRunner

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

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
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    patch_qwen25_hybrid(model, quant_mode="w4a16", lm_head_quant_mode="w4a16")

    runner = Qwen25SuffixSpecRunner(model, k_draft=4, max_cache_len=1024, min_match=2)

    # Rozgrzewka prefillu (poza pomiarem)
    warm_txt = tok.apply_chat_template(
        [{"role": "user", "content": "Hello"}], tokenize=False, add_generation_prompt=True
    )
    warm_ids = tok(warm_txt, return_tensors="pt").input_ids.cuda()
    _ = runner.generate(warm_ids, max_new_tokens=16, eos_token_id=tok.eos_token_id)

    for name, text in PROMPTS.items():
        formatted = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        in_ids = tok(formatted, return_tensors="pt").input_ids.cuda()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_ids, stats = runner.generate(
            in_ids, max_new_tokens=256, eos_token_id=tok.eos_token_id
        )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gen = stats["generated"]
        print(f"[Standalone Suffix (k=4) | {name}] {gen} tok w {dt:.3f}s -> {gen / dt:.1f} tok/s | {stats}")

        if name == "code_edit":
            preview = tok.decode(out_ids[0, in_ids.shape[1] : in_ids.shape[1] + 120])
            print(f"\n--- Podgląd ({name}) ---\n{preview}\n")


if __name__ == "__main__":
    main()
