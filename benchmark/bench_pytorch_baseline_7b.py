import gc
import glob
import json
import os
import statistics
import time
import torch
import safetensors.torch as st_io
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer, Qwen2ForCausalLM

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct-AWQ"
AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]


def dequant_awq_to_fp16_nk(qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dekwantyzuje wagi AWQ do macierzy FP16 [N, K] dla torch.nn.Linear."""
    K, n8 = qweight.shape
    N = n8 * 8
    G = scales.shape[0]
    shifts = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28], device=qweight.device, dtype=torch.int32)
    inv_order = [0] * 8
    for slot, idx in enumerate(AWQ_ORDER):
        inv_order[idx] = slot
    inv_idx = torch.tensor(inv_order, device=qweight.device, dtype=torch.long)

    qw = ((qweight.unsqueeze(-1) >> shifts) & 0xF)[..., inv_idx].reshape(G, 128, N)
    qz = ((qzeros.unsqueeze(-1) >> shifts) & 0xF)[..., inv_idx].reshape(G, 1, N)
    w_kn = (qw.to(torch.float16) - qz.to(torch.float16)) * scales.to(torch.float16).unsqueeze(1)
    return w_kn.reshape(K, N).t().contiguous()


def load_pure_pytorch_fp16_model():
    snap = snapshot_download(MODEL_ID, local_files_only=True)
    cfg = AutoConfig.from_pretrained(snap)
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    cfg.torch_dtype = torch.float16
    cfg._attn_implementation = "sdpa"

    # Budujemy szkielet na device='meta' (0 B VRAM), a następnie materializujemy po 1 parametrze na GPU
    with torch.device("meta"):
        model = Qwen2ForCausalLM(cfg)
    model.eval()

    # Mapowanie nazw modułów i indeksowanie shardów
    shards = sorted(glob.glob(os.path.join(snap, "*.safetensors")))
    key_to_shard = {}
    for sh in shards:
        with st_io.safe_open(sh, framework="pt", device="cpu") as f:
            for k in f.keys():
                key_to_shard[k] = sh

    handles = {sh: st_io.safe_open(sh, framework="pt", device="cpu") for sh in shards}

    def set_param(full_name: str, tensor_gpu: torch.Tensor):
        parts = full_name.split(".")
        mod = model
        for part in parts[:-1]:
            mod = getattr(mod, part)
        setattr(mod, parts[-1], torch.nn.Parameter(tensor_gpu, requires_grad=False))

    awq_prefixes = sorted({k[:-len(".qweight")] for k in key_to_shard if k.endswith(".qweight")})
    plain_keys = [
        k for k in key_to_shard
        if not (k.endswith(".qweight") or k.endswith(".qzeros") or k.endswith(".scales"))
    ]

    # Zwykłe tensory (embeddings, layernorm, bias, lm_head)
    for k in plain_keys:
        t = handles[key_to_shard[k]].get_tensor(k).to(device="cuda", dtype=torch.float16)
        set_param(k, t)

    # Warstwy liniowe -> dekwantyzacja na GPU po 1 warstwie (zero piku VRAM!)
    for pref in awq_prefixes:
        qw = handles[key_to_shard[f"{pref}.qweight"]].get_tensor(f"{pref}.qweight").cuda()
        qz = handles[key_to_shard[f"{pref}.qzeros"]].get_tensor(f"{pref}.qzeros").cuda()
        sc = handles[key_to_shard[f"{pref}.scales"]].get_tensor(f"{pref}.scales").cuda()
        w_nk = dequant_awq_to_fp16_nk(qw, qz, sc)
        del qw, qz, sc
        set_param(f"{pref}.weight", w_nk)

    # Bufory (rotary inv_freq) na GPU
    for name, buf in list(model.named_buffers()):
        if buf.device.type == "meta":
            parts = name.split(".")
            mod = model
            for part in parts[:-1]:
                mod = getattr(mod, part)
            # Odtwórz inv_freq dla Qwen2RotaryEmbedding
            if parts[-1] == "inv_freq":
                head_dim = cfg.hidden_size // cfg.num_attention_heads
                base = getattr(cfg, "rope_theta", 1000000.0)
                inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device="cuda") / head_dim))
                mod.register_buffer("inv_freq", inv, persistent=False)

    torch.cuda.empty_cache()
    return model, AutoTokenizer.from_pretrained(snap)


@torch.inference_mode()
def main():
    # Zapobiegamy cichemu spilloverowi na wolny RAM przez WSL2 WDDM: twardy limit 97% fizycznego VRAM
    torch.cuda.set_per_process_memory_fraction(0.97)
    t0 = time.perf_counter()
    model, tok = load_pure_pytorch_fp16_model()
    alloc_gb = torch.cuda.memory_allocated() / 1024**3
    print(f"Załadowano Pure PyTorch FP16 Qwen2.5-7B w {time.perf_counter()-t0:.1f}s | VRAM={alloc_gb:.2f} GiB")

    # Sanity check jakości (upewniamy się, że model generuje poprawny tekst)
    inp = tok("The capital of France is", return_tensors="pt").to("cuda")
    out_ids = model.generate(**inp, max_new_tokens=12, do_sample=False)
    sample = tok.decode(out_ids[0], skip_special_tokens=True)
    print(f"Sanity check: {sample!r}")

    res = {"backend": "pure_pytorch_fp16_sdpa", "weights_vram_gib": round(alloc_gb, 2), "prefill": {}, "decode_b1": {}, "pareto_cold": {}}

    # A. Prefill (B=1, seq=512, 1024, 2048)
    print("\n=== Pure PyTorch FP16 Prefill (B=1, SDPA, eager) ===")
    for seq in (512, 1024, 2048):
        try:
            gc.collect(); torch.cuda.empty_cache()
            ids = torch.randint(300, 10000, (1, seq), device="cuda", dtype=torch.long)
            # Warmup
            _ = model(input_ids=ids, use_cache=True)
            torch.cuda.synchronize()
            ts = []
            for _ in range(3):
                t_s = time.perf_counter()
                out = model(input_ids=ids, use_cache=True)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t_s)
                del out
            med = statistics.median(ts)
            tps = seq / med
            res["prefill"][str(seq)] = {"ttft_ms": round(med * 1000.0, 1), "tok_s": round(tps, 1)}
            print(f"  Prefill {seq:<4} (B=1): {med*1000:7.1f} ms | {tps:7.1f} tok/s")
            del ids
        except torch.cuda.OutOfMemoryError:
            res["prefill"][str(seq)] = {"oom": True}
            print(f"  Prefill {seq:<4} (B=1): OOM")
            gc.collect(); torch.cuda.empty_cache()

    # B. Pure Decode B=1 (prompt=64, gen=128) — pętla krok po kroku z KV cache (bez narzutu sampling/beam)
    print("\n=== Pure PyTorch FP16 Decode B=1 (ctx=64, gen=128) ===")
    gc.collect(); torch.cuda.empty_cache()
    ids64 = torch.randint(300, 10000, (1, 64), device="cuda", dtype=torch.long)
    # Warmup
    _ = model.generate(input_ids=ids64, max_new_tokens=16, min_new_tokens=16, do_sample=False, use_cache=True)
    torch.cuda.synchronize()

    pf_ts, dec_ts = [], []
    for _ in range(3):
        t_s = time.perf_counter()
        out = model(input_ids=ids64, use_cache=True)
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        pkv = out.past_key_values
        torch.cuda.synchronize()
        t_pf = time.perf_counter() - t_s
        pf_ts.append(t_pf)

        t_d0 = time.perf_counter()
        for _step in range(127):
            out = model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            pkv = out.past_key_values
        torch.cuda.synchronize()
        dec_ts.append(time.perf_counter() - t_d0)
        del out, pkv
        gc.collect(); torch.cuda.empty_cache()

    dec_s = statistics.median(dec_ts)
    dec_tps = 127.0 / dec_s
    res["decode_b1"] = {"ctx64_gen128_tok_s": round(dec_tps, 2), "ms_per_tok": round(dec_s * 1000.0 / 127.0, 2)}
    print(f"  Decode B=1 @ ctx=64: {dec_tps:.2f} tok/s ({dec_s*1000/127:.2f} ms/tok)")

    # C. Pareto Cold (1024 in + 128 out) dla B=1, 2, 4, 8 -> aż do OOM!
    print("\n=== Pure PyTorch FP16 Pareto Cold (1024 in + 128 out) ===")
    for B in (1, 2, 4, 8):
        try:
            gc.collect(); torch.cuda.empty_cache()
            ids = torch.randint(300, 10000, (B, 1024), device="cuda", dtype=torch.long)
            t0 = time.perf_counter()
            out = model(input_ids=ids, use_cache=True)
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            pkv = out.past_key_values
            torch.cuda.synchronize()
            ttft = time.perf_counter() - t0

            for _step in range(127):
                out = model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                pkv = out.past_key_values
            torch.cuda.synchronize()
            e2e = time.perf_counter() - t0
            tot_tps = (B * (1024 + 128)) / e2e
            inter = 128.0 / e2e
            peak_gb = torch.cuda.max_memory_allocated() / 1024**3
            res["pareto_cold"][str(B)] = {
                "total_tok_s": round(tot_tps, 1),
                "e2e_interactivity": round(inter, 2),
                "ttft_ms": round(ttft * 1000.0, 1),
                "e2e_s": round(e2e, 2),
                "peak_vram_gib": round(peak_gb, 2),
            }
            print(f"  B={B:<2}: Total={tot_tps:6.1f} tok/s | E2E Inter={inter:5.2f} tok/s/u | TTFT={ttft*1000:6.1f} ms | Peak={peak_gb:.2f} GiB")
            del ids, out, pkv
            gc.collect(); torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            res["pareto_cold"][str(B)] = {"oom": True}
            print(f"  B={B:<2}: OOM (>15.5 GiB VRAM)")
            gc.collect(); torch.cuda.empty_cache()
            break

    os.makedirs("results", exist_ok=True)
    with open("results/pytorch_fp16_7b.json", "w") as f:
        json.dump(res, f, indent=2)
    print("\nZapisano wyniki Pure PyTorch FP16 do results/pytorch_fp16_7b.json")


if __name__ == "__main__":
    main()
