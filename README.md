# qwen-cutedsl-w4a16

Custom **CuTe DSL + Triton + inline PTX** **W4A16** (INT4 weights, **pure FP16 activations — no activation quantization**, `group_size=128`) inference backend and drop-in **vLLM V1 quantization plugin** (`--quantization cutedsl_awq`) targeting **NVIDIA Ada Lovelace (SM 8.9)** — benchmarked on **Qwen2.5-7B-Instruct-AWQ** and **Qwen2.5-1.5B-Instruct-AWQ** (RTX 4070 Ti Super, 16 GB).

Outperforms vLLM's default **AWQ-Marlin** backend by up to **1.34×–1.43× on end-to-end prefill** (**1.21× on 32k-token PDFs**), **1.67× on cold Pareto throughput (`B=64`)**, and **1.18× on prefix-cached serving (`18,842 tok/s`)**, while cutting peak activation VRAM by **46%** (`1.04 GiB → 0.57 GiB`) purely via **Fused W4A16 SwiGLU** (eliminating the `[M, 37888]` intermediate MLP tensor, **not** by quantizing activations) and maintaining **zero accuracy loss** across WikiText, GSM8K, ARC-Challenge, and GPQA-Diamond.

---

## Real-Time 1:1 Streaming Demo (AWQ-Marlin vs CuTeDSL-AWQ)

Recorded live token-by-token from `vLLM V1 AsyncLLMEngine` (`Qwen2.5-7B-Instruct-AWQ`, FP16, CUDA Graphs enabled, ~2,000-token technical prompt, `max_tokens=210`, 1:1 wall-clock speed):

![Real-Time Streaming Demo: AWQ-Marlin vs CuTeDSL-AWQ](assets/demo_streaming.gif)

| Backend (`Qwen2.5-7B-Instruct-AWQ`, 1:1 live run) | TTFT | Total Time | E2E Speed | Peak Activation VRAM |
| :--- | :---: | :---: | :---: | :---: |
| **AWQ-Marlin** (vLLM default) | `654 ms` | `2.51 s` | `83.8 tok/s` | `1.04 GiB` |
| **CuTeDSL-AWQ** (`NT2 + Fused SwiGLU`) | **`488 ms` (`1.34×`)** | **`2.43 s`** | **`86.5 tok/s`** | **`0.57 GiB` (`-46%`, fusion only)** |

---

## Pareto Frontier: Throughput (`input + output + cached`) vs E2E Interactivity

Measured end-to-end in **vLLM V1** (`v0.35.0`, FP16, `torch.compile` + FULL/PIECEWISE CUDA Graphs, FlashAttention-2) across concurrencies `B = 1, 2, 4, 8, 16, 32, 64`:

* **Cold Prefill + Decode (`enable_prefix_caching=False`):** `1024 input + 128 output` tokens per request.
* **Prefix-Cached Serving (`enable_prefix_caching=True`):** `1536 cached + 512 unique input + 128 output` tokens per request.
* **E2E Interactivity:** `output_tokens / E2E_latency` (`tok/s/user`, including TTFT).

![Pareto Frontier: Throughput vs E2E Interactivity](assets/pareto_throughput_vs_interactivity.png)

### Cold Prefill + Decode (`1024 in + 128 out`, no prefix cache)

| Concurrency (`B`) | AWQ-Marlin Total | **CuTeDSL-AWQ Total** | Throughput Gain | Marlin E2E Interactivity | **CuTeDSL E2E Interactivity** | TTFT (`Marlin → CuTeDSL`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `835.6 tok/s` | **`941.5 tok/s`** | **`1.13×`** | `92.8 tok/s/u` | **`104.6 tok/s/u`** | `189 ms → 130 ms` (`-31%`) |
| **2** | `1,504.7 tok/s` | **`1,566.7 tok/s`** | **`1.04×`** | `83.6 tok/s/u` | **`87.0 tok/s/u`** | `360 ms → 256 ms` (`-29%`) |
| **4** | `2,391.4 tok/s` | **`2,489.4 tok/s`** | **`1.04×`** | `66.4 tok/s/u` | **`69.2 tok/s/u`** | `719 ms → 535 ms` (`-26%`) |
| **8** | `2,913.5 tok/s` | **`3,857.6 tok/s`** | **`1.32×`** | `40.5 tok/s/u` | **`53.6 tok/s/u`** | `1,750 ms → 1,049 ms` (`-40%`) |
| **16** | `3,828.8 tok/s` | **`5,156.4 tok/s`** | **`1.35×`** | `26.6 tok/s/u` | **`35.8 tok/s/u`** | `3,497 ms → 2,091 ms` (`-40%`) |
| **32** | `4,415.9 tok/s` | **`6,255.2 tok/s`** | **`1.42×`** | `15.3 tok/s/u` | **`21.7 tok/s/u`** | `6,328 ms → 4,183 ms` (`-34%`) |
| **64** | `3,923.2 tok/s` | **`6,557.5 tok/s`** | **`1.67×`** | `6.8 tok/s/u` | **`11.4 tok/s/u`** | `12,363 ms → 8,389 ms` (`-32%`) |

### Prefix-Cached Serving (`1536 cached + 512 in + 128 out`, prefix cache ON)

| Concurrency (`B`) | AWQ-Marlin Effective | **CuTeDSL-AWQ Effective** | Throughput Gain | Marlin E2E Interactivity | **CuTeDSL E2E Interactivity** | TTFT (`Marlin → CuTeDSL`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `1,779.6 tok/s` | `1,725.0 tok/s` | `0.97×` | `104.7 tok/s/u` | `101.5 tok/s/u` | `97 ms → 76 ms` (`-22%`) |
| **2** | `3,266.0 tok/s` | `3,121.4 tok/s` | `0.96×` | `96.1 tok/s/u` | `91.8 tok/s/u` | `189 ms → 149 ms` (`-21%`) |
| **4** | `5,603.4 tok/s` | `5,572.2 tok/s` | `0.99×` | `82.4 tok/s/u` | `81.9 tok/s/u` | `367 ms → 282 ms` (`-23%`) |
| **8** | `8,747.4 tok/s` | **`9,142.0 tok/s`** | **`1.05×`** | `64.3 tok/s/u` | **`67.2 tok/s/u`** | `736 ms → 550 ms` (`-25%`) |
| **16** | `12,176.1 tok/s` | **`13,399.6 tok/s`** | **`1.10×`** | `44.8 tok/s/u` | **`49.3 tok/s/u`** | `1,473 ms → 1,109 ms` (`-25%`) |
| **32** | `14,748.1 tok/s` | **`17,171.0 tok/s`** | **`1.16×`** | `27.1 tok/s/u` | **`31.6 tok/s/u`** | `2,942 ms → 2,202 ms` (`-25%`) |
| **64** | `15,964.7 tok/s` | **`18,842.0 tok/s`** | **`1.18×`** | `14.7 tok/s/u` | **`17.3 tok/s/u`** | `6,024 ms → 4,432 ms` (`-26%`) |

---

## End-to-End vLLM 7B Prefill (512 → 32k PDF) & Decode

![End-to-End Prefill Throughput and TTFT Reduction](assets/prefill_and_ttft_7b.png)

| Workload (`Qwen2.5-7B-Instruct-AWQ`, vLLM V1, FP16 activations) | AWQ-Marlin | **CuTeDSL-AWQ (`NT2 + Fused SwiGLU`)** | Speedup |
| :--- | :---: | :---: | :---: |
| **Prefill 512** (`2048 tok`) | `5,921.1 tok/s` | **`7,877.2 tok/s`** | **`1.33×`** |
| **Prefill 1024** (`4096 tok`) | `5,961.8 tok/s` | **`7,946.9 tok/s`** | **`1.33×`** |
| **Prefill 2048** (`4096 tok`) | `5,781.5 tok/s` | **`7,744.9 tok/s`** | **`1.34×`** |
| **Prefill 4096** (`8192 tok`) | `5,626.5 tok/s` | **`7,438.6 tok/s`** | **`1.32×`** |
| **Prefill 32k PDF** (`32,000 tok`, single user) | `3,735.6 tok/s` (`8.57 s`) | **`4,510.2 tok/s` (`7.09 s`)** | **`1.21×`** (`-1.48 s` TTFT) |
| **E2E 32k PDF + 128-tok answer** (single user) | `10.97 s` | **`8.64 s`** | **`1.27×`** (`-2.33 s`) |
| **Pure Decode `B = 1`** (`ctx=64, gen=128`) | `119.0 tok/s` | `116.8 tok/s` | `0.98×` |
| **Pure Decode `B = 8 / 16 / 32 / 64`** | `924 / 1798 / 3262 / 4208` | `839 / 1645 / 3077 / 4063` | `0.91×–0.97×` |

> **Why peak activation VRAM drops by 46% without touching precision:** Both backends keep activations in full **FP16** (`W4A16`). In standard vLLM/Marlin, `gate_up_proj` writes a `[M, 37888]` FP16 tensor to VRAM (`155 MB` at `M=2048`) before `silu_and_mul` reads it back. Our `w4a16_nt2_fused_swiglu` computes `SiLU(gate) * up` inside registers and writes `[M, 18944]` directly, freeing **480 MiB** of transient VRAM (`1.04 → 0.57 GiB`) and expanding KV cache headroom at 4096 context from **118,784 → 130,048 tokens** (**+9.5%**).

---

## Kernel Optimization Deep-Dive (`ncu` Profiling on SM 8.9)

Using `vLLM torch.profiler` and **NVIDIA Nsight Compute (`ncu`)** on cold DRAM (measured Speed-of-Light copy ceiling on RTX 4070 Ti Super: **`621.2 GB/s`** vs 672 GB/s theoretical), we identified and eliminated the exact memory bottlenecks in our `M=1` CuTe DSL decode kernels (`down_proj`, `qkv_proj`, `o_proj`):

![SM 8.9 Kernel Optimization Deep-Dive with ncu Telemetry](assets/kernel_opt_deepdive.png)

1. **128-Byte Full Cache-Line Warp Coalescing (`n_lane = tidx % 32`):** Replaced 8-lane strided reads (`3.92` L1 sectors/request) with 32 consecutive lanes reading 4 B each (`128 B` contiguous line → **`2.06` sectors/request**, zero intra-warp `shuffle_sync_bfly`).
2. **4-Row Global Load Batching:** Issuing `u0, u1, u2, u3` loads back-to-back before ALU dequantization overlaps GDDR6X latency, cutting `long_scoreboard` stalls by **24%** (`20.55 → 15.60`).
3. **Deferred Scale & Zero Loads:** Moving `scales_t` / `zeros_adj_t` loads after the inner `K=128` loop drops register pressure from **`53 → 38` registers/thread** (vs `110` in Marlin).
4. **Wave-Aligned Split-K (`sk = 7`):** Aligns `28` `K`-groups cleanly (`28 / 7 = 4` groups/split, `196` blocks = `2.97` waves across 66 SMs), beating AWQ-Marlin in `ncu` on `down_proj` (**`59.55 µs` / `92.71%` DRAM** vs Marlin's `62.30 µs` / `88.62%` DRAM) and winning the full **28-layer Cold-DRAM CUDA Graph budget (`5.79 ms` vs `5.95 ms`, `1.03×`)**.

---

## Kernel-Level & Multi-Model Scaling (Qwen2.5-1.5B & 7B)

### Qwen2.5-7B — Layer Speedup Ratio & End-to-End TTFT Scaling

![Qwen2.5-7B Benchmark and Speedup Ratio](assets/benchmark_7b_and_ratio.png)

![Qwen2.5-7B End-to-End TTFT Scaling](assets/benchmark_ttft_e2e_7b.png)

### Qwen2.5-1.5B — Throughput & Latency Scaling

![Qwen2.5-1.5B Benchmark](assets/benchmark_1_5b.png)

---

## Accuracy & Quality Parity (`lm-eval` + `pytest`)

All kernels are verified against FP32 reference dequantization within **`rtol=1e-3, atol=1e-3`** across `206/206` unit tests (`tests/test_w4a16.py`), including non-divisible `M` (`1, 5, 9, 17, 33, 65, 513`) and non-divisible intermediate dimensions.

![Quality Ablation Across Quantization Backends](assets/quality_ablation.png)

| Model | Benchmark | AWQ-Marlin (vLLM) | **CuTeDSL-AWQ (`NT2 + Fused SwiGLU`)** | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **Qwen2.5-7B-Instruct-AWQ** | **GPQA Diamond** (0-shot, 198 Q) | `31.82%` | **`31.82%`** | `0.00 pp` |
| **Qwen2.5-7B-Instruct-AWQ** | **GSM8K** (flexible / strict, 1319 Q) | `80.44%` / `76.12%` | **`80.52%`** / `75.82%` | `+0.08 pp` / `-0.30 pp` |
| **Qwen2.5-7B-Instruct-AWQ** | **ARC-Challenge** (`acc_norm`, 1172 Q) | `54.27%` | **`54.44%`** | `+0.17 pp` |
| **Qwen2.5-7B-Instruct-AWQ** | **WikiText-2** (`word_ppl`, matched run) | `10.5991` | **`10.5950`** | `-0.0041` (better) |
| **Qwen2.5-7B-Instruct-AWQ** | **WikiText-2** (`max_len=4096`, final Fused SwiGLU) | — | **`10.1272`** | verified PASS |
| **Qwen2.5-1.5B-Instruct-AWQ** | **WikiText-2** (`word_ppl`) | `14.6207` | **`14.6217`** | `+0.0010` |
| **Qwen2.5-1.5B-Instruct-AWQ** | **GSM8K** (flexible / strict) | `49.73%` / `48.82%` | **`49.89%` / `49.05%`** | `+0.16 pp` / `+0.23 pp` |

---

## Architecture & Key Optimizations

1. **Zero-Copy `W_nt2` Layout (`[K // 2, N]` `uint8`):**
   At load time, AutoAWQ `int32` weights are repacked in a single GPU pass into `W_nt2 [K // 2, N]` where each byte packs two `K`-strided 4-bit nibbles (`k` and `k + 64` within each 128-element group). Scales and pre-adjusted zeros (`zeros_adj = -(qzero + 16) * scale`) are stored in FP16 `[G, N]`.
2. **Bit-Exact Inline PTX Register Dequantization (`lop3.b32 + fma.rn.f16x2`):**
   Every 4-bit weight nibble is placed into the FP16 mantissa of `16.0` (`0x4C00`) using a single `lop3.b32` (`0xEA`) and scaled/shifted in one `fma.rn.f16x2` instruction — zero shared-memory roundtrips and bit-exact FP16 parity.
3. **Fused W4A16 SwiGLU (`SiLU(X @ W_gate) * (X @ W_up)`):**
   Wired into vLLM's `GLUFuser` via `torch.library.custom_op` (`qwen_hybrid::w4a16_nt2_fused_swiglu`), compatible with `torch.compile` and CUDA Graphs (`CUTEDSL_FUSE_SWIGLU=0|1`, enabled by default).
4. **Hybrid SM 8.9 Dispatch (`cutedsl_ops/w4a16_nt2.py`):**
   * **`M = 1`:** CuTe DSL v2 Split-K (`sk=7`, 128 B/64 B coalescing, 38 regs/thread) for `qkv / o / down` + Triton 2D-GEMV for wide `gate_up` (`5.79 ms` vs `5.95 ms` Marlin across 28 cold-DRAM layers).
   * **`M = 2..24` (Decode / SpecDec):** L2-resident small tiles (`16×32 sk=1` for `qkv`, `16×64 hk=32 sk=4..6` for `o / down`).
   * **`M >= 25` / Prefill (`M = 64..8192`):** Tensor Core FP16-accumulated (`FP32` across `K=128` groups — bypassing the 50% FP32-accum Tensor Core throttle on GeForce Ada) `64×128` PTX `lop3` GEMM (~117 TFLOPS) + Fused SwiGLU.

---

## Quickstart & Usage

### Install (editable plugin auto-discovered by vLLM)

```bash
git clone git@github.com:JanSpurgjasz/qwen-cutedsl-w4a16.git
cd qwen-cutedsl-w4a16
pip install --no-build-isolation --no-deps -e .
```

### Run with vLLM (Python or CLI)

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2.5-7B-Instruct-AWQ",
    dtype="float16",
    quantization="cutedsl_awq",   # activates NT2 + Fused W4A16 SwiGLU (pure FP16 activations)
    max_model_len=4096,
    gpu_memory_utilization=0.85,
)
out = llm.generate(["Explain how inline PTX lop3 accelerates W4A16 GEMM:"], SamplingParams(max_tokens=200))
print(out[0].outputs[0].text)
```

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --dtype float16 --quantization cutedsl_awq --max-model-len 4096
```

### Reproduce Tests, Benchmarks & Profiling

```bash
# 1. Unit tests (206 cases, rtol=1e-3, atol=1e-3)
PYTHONPATH=. pytest -q tests/test_w4a16.py

# 2. End-to-end vLLM 7B Prefill (512..4096) & Decode (B=1..64)
python benchmark/bench_vllm_e2e_7b.py

# 3. 32k PDF Prefill + 1-user Decode benchmark
python benchmark/bench_32k_and_profile_decode.py

# 4. Pareto Frontier (Throughput input+output+cached vs E2E Interactivity)
python benchmark/bench_pareto_7b.py

# 5. Live 1:1 streaming GIF recorder
python benchmark/record_demo_gif.py

# 6. Accuracy evaluation via lm-eval
python benchmark/run_lm_eval.py --preset cutedsl_awq_fp16_7b --tasks wikitext gsm8k arc_challenge gpqa_diamond_zeroshot
```

---

## Hardware & Software Environment

* **GPU:** NVIDIA GeForce RTX 4070 Ti Super (16 GB GDDR6X, SM 8.9, Ada Lovelace, 621.2 GB/s measured DRAM copy ceiling)
* **Environment:** WSL2 Linux, Python 3.14, PyTorch + Triton + CUTLASS CuTe DSL, vLLM V1 (`v0.35.0`), Nsight Compute (`ncu`)
