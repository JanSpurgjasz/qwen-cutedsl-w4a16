import argparse
import time
import torch
from torch.profiler import profile, ProfilerActivity
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import StaticCache

from patchers.qwen25 import patch_qwen25_hybrid
from patchers.cuda_graph_decode import Qwen25CudaGraphRunner


def run_benchmark(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    use_static_cache: bool,
    label: str,
    run_profiler: bool = False,
):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    max_cache_len = inputs["input_ids"].shape[1] + max_new_tokens + 16

    def _make_cache():
        if not use_static_cache:
            return None
        return StaticCache(
            config=model.config,
            max_batch_size=1,
            max_cache_len=max_cache_len,
            device="cuda",
            dtype=torch.bfloat16,
        )

    # Warmup (kompilacja JIT Tritona, CuTe DSL i ew. CUDA Graphs)
    with torch.inference_mode():
        _ = model.generate(
            **inputs,
            max_new_tokens=8,
            do_sample=False,
            cache=_make_cache(),
        )
    torch.cuda.synchronize()

    # Właściwy pomiar czasu
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            past_key_values=_make_cache(),
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    gen_tokens = out.shape[1] - inputs["input_ids"].shape[1]
    tps = gen_tokens / elapsed
    ms_per_tok = (elapsed / gen_tokens) * 1000.0
    print(f"\n[{label}] {gen_tokens} tok w {elapsed:.3f}s -> {tps:.1f} tok/s ({ms_per_tok:.2f} ms/tok)")

    if run_profiler:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            with torch.inference_mode():
                _ = model.generate(
                    **inputs,
                    max_new_tokens=16,
                    do_sample=False,
                    past_key_values=_make_cache(),
                )
        print(f"\n=== TOP 15 OPERACJI GPU ({label}, wg czasu CUDA) ===")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))

    return tokenizer.decode(out[0], skip_special_tokens=True)


def run_cuda_graph_benchmark(model, tokenizer, prompt: str, max_new_tokens: int, run_profiler: bool):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    max_cache_len = inputs["input_ids"].shape[1] + max_new_tokens + 16
    runner = Qwen25CudaGraphRunner(
        model, max_cache_len=max_cache_len, max_new_tokens=max_new_tokens
    )

    # Warmup całego przejścia (prefill + replay)
    _ = runner.generate(inputs["input_ids"], max_new_tokens=max_new_tokens)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    out = runner.generate(inputs["input_ids"], max_new_tokens=max_new_tokens)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    n_gen = out.shape[1] - inputs["input_ids"].shape[1]
    print(
        f"\n[Hybrid + CUDA Graph (custom loop)] {n_gen} tok w {dt:.3f}s "
        f"-> {n_gen / dt:.1f} tok/s ({dt / n_gen * 1000:.2f} ms/tok)"
    )

    if run_profiler:
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            _ = runner.generate(inputs["input_ids"],
                                max_new_tokens=min(16, max_new_tokens))
            torch.cuda.synchronize()
        print("\n=== TOP 15 OPERACJI GPU (Hybrid + CUDA Graph, wg czasu CUDA) ===")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))

    return tokenizer.decode(out[0], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--no-w8a16", action="store_true",
                        help="Zostaw wagi BF16 (bez CuTe W8A16 GEMV)")
    parser.add_argument("--compile", action="store_true",
                        help="Włącz torch.compile(mode='reduce-overhead')")
    parser.add_argument("--profile", action="store_true",
                        help="Pokaż tabele torch.profiler")
    args = parser.parse_args()

    prompt = "Wyjaśnij w kilku punktach, dlaczego fuzja kerneli przyspiesza dekodowanie modeli LLM:"
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    print(f"Ładowanie modelu: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()

    # 1. Baseline (domyślny PyTorch + DynamicCache)
    base_text = run_benchmark(
        model, tokenizer, prompt, args.tokens,
        use_static_cache=False, label="Baseline (PyTorch + DynamicCache)", run_profiler=args.profile,
    )

    # 2. Patch hybrydowy (Triton + CuTe DSL + StaticCache)
    model = patch_qwen25_hybrid(model, quantize_w8a16=not args.no_w8a16)

    if args.compile:
        # Warmup przed przechwyceniem CUDA Graphs
        _ = run_benchmark(
            model, tokenizer, prompt, 4,
            use_static_cache=True, label="Warmup przed CUDA Graphs", run_profiler=False,
        )
        model.forward = torch.compile(
            model.forward, mode="reduce-overhead", fullgraph=False)

    tag = "Hybrid (Triton + CuTe W8A16)" if not args.no_w8a16 else "Hybrid (Triton + BF16)"
    if args.compile:
        tag += " + CUDA Graphs"

    hybrid_text = run_benchmark(
        model, tokenizer, prompt, args.tokens,
        use_static_cache=True, label=tag, run_profiler=args.profile,
    )

    print("\n--- Fragment odpowiedzi (Baseline) ---\n", base_text[:300])
    print("\n--- Fragment odpowiedzi (Hybrid) ---\n", hybrid_text[:300])
    cg_text = run_cuda_graph_benchmark(
        model, tokenizer, prompt, args.tokens, args.profile)
    print("\n--- Fragment odpowiedzi (Hybrid + CUDA Graph) ---\n",
          cg_text[:300])


if __name__ == "__main__":
    main()
