import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from patchers.qwen25 import patch_qwen25_hybrid
from patchers.cuda_graph_decode import Qwen25BatchedCudaGraphRunner, Qwen25SpeculativeRunner

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="cuda").eval()
patch_qwen25_hybrid(model, quant_mode="w4a16", lm_head_quant_mode="w4a16")

# --- TEST A: Batched Decode (batch=4 i batch=8) ---
prompt = tok(
    "Wyjaśnij w kilku punktach, dlaczego fuzja kerneli przyspiesza dekodowanie LLM:",
    return_tensors="pt",
).input_ids.cuda()

for B in (4, 8):
    batch_in = prompt.repeat(B, 1)
    batched = Qwen25BatchedCudaGraphRunner(
        model, batch_size=B, max_cache_len=512, max_new_tokens=256
    )

    # Jedno rozgrzewkowe wywołanie (kompilacja JIT prefillu poza pomiarem)
    _ = batched.generate(batch_in, max_new_tokens=4)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_b = batched.generate(batch_in, max_new_tokens=256)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(
        f"[Batch={B}] {B * 256} tok w {dt:.3f}s -> "
        f"{(B * 256) / dt:.1f} tok/s łącznie ({256 / dt:.1f} tok/s na strumień)"
    )
    del batched
    torch.cuda.empty_cache()

# --- TEST B: Speculative Decoding (batch=1, Prompt Lookup na edycji kodu / RAG) ---
rag_prompt = (
    "Przepisz poniższą funkcję dodając type hinty i docstringi, nie zmieniając logiki:\n"
    "def compute_metrics(values, weights, scale):\n"
    "    total = 0.0\n"
    "    for v, w in zip(values, weights):\n"
    "        total += (v * w) * scale\n"
    "    return total / max(len(values), 1)\n\n"
    "Przepisana funkcja:\n"
)
rag_in = tok(rag_prompt, return_tensors="pt").input_ids.cuda()
spec = Qwen25SpeculativeRunner(model, k_draft=4, max_cache_len=1024)

torch.cuda.synchronize()
t0 = time.perf_counter()
out_s, stats = spec.generate(
    rag_in, max_new_tokens=200, eos_token_id=tok.eos_token_id)
torch.cuda.synchronize()
dt = time.perf_counter() - t0
print(
    f"[Speculative batch=1] {stats['generated']} tok w {dt:.3f}s -> {stats['generated'] / dt:.1f} tok/s | {stats}")
