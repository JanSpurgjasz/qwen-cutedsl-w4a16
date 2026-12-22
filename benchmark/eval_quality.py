import argparse
import time
import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import StaticCache

from patchers.qwen25 import patch_qwen25_hybrid
from patchers.cuda_graph_decode import Qwen25CudaGraphRunner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--no-w8a16", action="store_true")
    parser.add_argument("--lm-eval", action="store_true",
                        help="Odpal dodatkowo WikiText-2 PPL")
    args = parser.parse_args()

    prompt = "Wyjaśnij w kilku punktach, dlaczego fuzja kerneli przyspiesza dekodowanie modeli LLM:"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    print(f"Ładowanie modelu: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda"
    ).eval()

    # 1. Logity referencyjne (BF16)
    with torch.no_grad():
        logits_ref = model(**inputs).logits.float().cpu()

    # 2. Podmiana na Twoje kernele (Hybrid)
    model = patch_qwen25_hybrid(model, quantize_w8a16=not args.no_w8a16)

    # 3. Logity po patchu
    with torch.no_grad():
        logits_hyb = model(**inputs).logits.float().cpu()

    cos_sim = F.cosine_similarity(
        logits_ref.flatten(), logits_hyb.flatten(), dim=0).item()
    max_diff = (logits_ref - logits_hyb).abs().max().item()
    mean_diff = (logits_ref - logits_hyb).abs().mean().item()
    top1_match = (logits_ref.argmax(-1) ==
                  logits_hyb.argmax(-1)).float().mean().item()

    print("\n=== QUALITY (Logits vs BF16 Baseline) ===")
    print(f"Cosine similarity : {cos_sim:.6f}")
    print(f"Max abs diff      : {max_diff:.4f}")
    print(f"Mean abs diff     : {mean_diff:.4f}")
    print(f"Top-1 token match : {top1_match * 100:.1f}%")

    # 4. Opcjonalnie: WikiText-2 PPL (wymaga: pip install lm-eval)
    if args.lm_eval:
        import lm_eval
        from lm_eval.models.huggingface import HFLM

        print("\nUruchamiam lm-eval (wikitext)...")
        lm_obj = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=1)
        results = lm_eval.simple_evaluate(
            model=lm_obj, tasks=["wikitext"], limit=100)
        print("WikiText-2 PPL:", results["results"]["wikitext"])


if __name__ == "__main__":
    main()
