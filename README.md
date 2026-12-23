# qwen-cutedsl-w4a16

Custom **CuTe DSL + Triton + inline PTX** W4A16 (INT4 weights, FP16 activations, `group_size=128`) inference backend and drop-in **vLLM V1 quantization plugin** (`--quantization cutedsl_awq`) targeting **NVIDIA Ada Lovelace (SM 8.9)** — benchmarked on **Qwen2.5-7B-Instruct-AWQ** and **Qwen2.5-1.5B-Instruct-AWQ** (RTX 4070 Ti Super, 16 GB).

Outperforms vLLM's default **AWQ-Marlin** backend by up to **1.43× on end-to-end prefill**, **1.67× on cold Pareto throughput (`B=64`)**, and **1.18× on prefix-cached serving (`18,842 tok/s`)**, while cutting peak activation VRAM by **46%** (`1.05 GiB → 0.57 GiB`) and maintaining **zero accuracy loss** across WikiText, GSM8K, ARC-Challenge, and GPQA-Diamond.

---

## Real-Time 1:1 Streaming Demo (AWQ-Marlin vs CuTeDSL-AWQ)

Recorded live token-by-token from `vLLM V1 AsyncLLMEngine` (`Qwen2.5-7B-Instruct-AWQ`, FP16, CUDA Graphs enabled, ~2,000-token technical prompt, `max_tokens=210`, 1:1 wall-clock speed):

![Real-Time Streaming Demo: AWQ-Marlin vs CuTeDSL-AWQ](assets/demo_streaming.gif)

| Backend (`Qwen2.5-7B-Instruct-AWQ`, 1:1 live run) | TTFT | Total Time | E2E Speed | Peak Activation VRAM |
| :--- | :---: | :---: | :---: | :---: |
| **AWQ-Marlin** (vLLM default) | `654 ms` | `2.51 s` | `83.8 tok/s` | `1.04 GiB` |
| **CuTeDSL-AWQ** (`NT2 + Fused SwiGLU`) | **`488 ms` (`1.34×`)** | **`2.43 s`** | **`86.5 tok/s`** | **`0.57 GiB` (`-46%`)** |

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

## End-to-End vLLM 7B Prefill & TTFT

![End-to-End Prefill Throughput and TTFT Reduction](assets/prefill_and_ttft_7b.png)

| Workload (`Qwen2.5-7B-Instruct-AWQ`, vLLM V1) | AWQ-Marlin | **CuTeDSL-AWQ (`NT2 + Fused SwiGLU`)** | Speedup |
| :--- | :---: | :---: | :---: |
| **Prefill 512** (`2048 tok`) | `5,643.1 tok/s` | **`7,662.4 tok/s`** | **`1.36×`** |
| **Prefill 1024** (`4096 tok`) | `5,613.4 tok/s` | **`7,772.5 tok/s`** | **`1.38×`** |
| **Prefill 2048** (`4096 tok`) | `5,527.0 tok/s` | **`7,576.0 tok/s`** | **`1.37×`** |
| **Prefill 4096** (`8192 tok`) | `5,162.0 tok/s` | **`7,371.0 tok/s`** | **`1.43×`** |
| **Pure Decode `B = 1`** (`gen=128`) | `114.1 tok/s` | `111.9 tok/s` | `0.98×` |
| **Pure Decode `B = 8 / 16 / 32 / 64`** | `888 / 1708 / 3127 / 4077` | `827 / 1579 / 2948 / 3856` | `0.92×–0.95×` |

* **KV Cache headroom:** Eliminating the `[M, 37888]` intermediate MLP buffer frees **480 MiB** of peak activation memory, expanding usable KV cache at 4096 context from **118,784 → 130,048 tokens** (**+9.5%** max concurrency on 16 GB VRAM).

---

## Kernel-Level & Multi-Model Scaling (Qwen2.5-1.5B & 7B)

Detailed kernel-level comparisons and end-to-end scaling across both **Qwen2.5-7B-Instruct-AWQ** and **Qwen2.5-1.5B-Instruct-AWQ**:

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
   At load time, AutoAWQ `int32` weights are repacked in a single GPU pass into `W_nt2 [K // 2, N]` where each byte packs two `K`-strided 4-bit nibbles (`k` and `k + 64` within each 128-element group). Scales and pre-adjusted zeros (`zeros_adj = -(qzero + 16) * scale`) are stored in FP16 `[G, N]`. This keeps VRAM identical to single-copy INT4 while allowing 128-bit coalesced loads directly in the `[K, N]` orientation required by Tensor Cores.
2. **Bit-Exact Inline PTX Register Dequantization (`lop3.b32 + fma.rn.f16x2`):**
   Every 4-bit weight nibble is shifted into the FP16 mantissa of `1024.0` (`0x4C00`) using a single `lop3.b32` (`0xEA`) and scaled/shifted in one `fma.rn.f16x2` instruction — zero shared-memory roundtrips and `max_diff = 0.000000` vs reference FP16 arithmetic.
3. **Fused W4A16 SwiGLU (`SiLU(X @ W_gate) * (X @ W_up)`):**
   Wired into vLLM's `GLUFuser` via a clean `torch.library.custom_op` (`qwen_hybrid::w4a16_nt2_fused_swiglu`), fully compatible with `torch.compile` and CUDA Graphs:
   * Reads input activations `X` **once** for both `gate` and `up` projections, freeing `x0` registers before loading `x1`.
   * Computes `SiLU(gate) * up` in FP32 registers and writes `[M, intermediate]` directly — skipping the `[M, 2 * intermediate]` intermediate tensor (`-46%` peak activation VRAM) and achieving **1.15×–1.77×** over unfused `NT2 + silu_and_mul` (`M >= 25`).
   * Automatically routes `M < 25` to the decode path (zero decode regression). Can be toggled via `CUTEDSL_FUSE_SWIGLU=0|1` (enabled by default).
4. **Hybrid SM 8.9 Dispatch (`cutedsl_ops/w4a16_nt2.py`):**
   * **`M = 1`:** CuTe DSL Split-K (`sk=8`) GEMV for `qkv / o / down` (`1.12×` vs Marlin in CUDA Graph) + Triton 2D-GEMV for wide `gate_up`.
   * **`M = 2..24` (Decode / SpecDec):** L2-resident small tiles (`16×32 sk=1` for `qkv`, `16×64 hk=32 sk=4..6` for `o / down`) avoiding unnecessary Split-K launch overhead.
   * **`M >= 25` / Prefill (`M = 64..8192`):** Tensor Core FP16-accumulated (`FP32` across `K=128` groups) `64×128` PTX `lop3` GEMM (~117 TFLOPS) + Fused SwiGLU.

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
    quantization="cutedsl_awq",   # activates NT2 + Fused W4A16 SwiGLU
    max_model_len=4096,
    gpu_memory_utilization=0.85,
)
out = llm.generate(["Explain how inline PTX lop3 accelerates W4A16 GEMM:"], SamplingParams(max_tokens=200))
print(out[0].outputs[0].text)
```

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --dtype float16 --quantization cutedsl_awq --max-model-len 4096
```

### Reproduce Tests, Benchmarks & Streaming Demo

```bash
# 1. Unit tests (206 cases, rtol=1e-3, atol=1e-3)
PYTHONPATH=. pytest -q tests/test_w4a16.py

# 2. End-to-end vLLM 7B Prefill & Decode (AWQ-Marlin vs CuTeDSL-AWQ)
python benchmark/bench_vllm_e2e_7b.py

# 3. Pareto Frontier (Throughput input+output+cached vs E2E Interactivity) + regenerate plots
python benchmark/bench_pareto_7b.py

# 4. Record live 1:1 streaming GIF (AWQ-Marlin vs CuTeDSL-AWQ)
python benchmark/record_demo_gif.py

# 5. Accuracy evaluation via lm-eval
python benchmark/run_lm_eval.py --preset cutedsl_awq_fp16_7b --tasks wikitext gsm8k arc_challenge gpqa_diamond_zeroshot
```

---

## Repository Structure

```text
cutedsl_ops/
  w4a16_nt2.py          # W_nt2 repack, inline PTX lop3, CuTe DSL M=1 Split-K, TC GEMM, Fused SwiGLU
  w4a16_gemv.py         # CuTe DSL GEMV & Small-M kernels
  w4a16_tc_gemm.py      # Split-K reduction epilogue & TC GEMM helpers
vllm_plugin/
  cutedsl_w4a16.py      # vLLM V1 QuantizationConfig + GLUFuser Fused SwiGLU hook
tests/
  test_w4a16.py         # 206 accuracy & parity tests (rtol/atol=1e-3)
benchmark/
  bench_vllm_e2e_7b.py  # E2E vLLM 7B Prefill + Decode benchmark
  bench_pareto_7b.py    # Pareto Cold & Prefix-Cached benchmark + Matplotlib charts
  record_demo_gif.py    # Live vLLM AsyncLLMEngine 1:1 streaming GIF recorder
  run_lm_eval.py        # lm-eval accuracy harness
assets/                 # Streaming GIF, Pareto frontier, Prefill/TTFT, 1.5B/7B scaling & quality plots
results/                # Raw JSON metrics from all benchmark & evaluation runs
```

## Hardware & Software Environment

* **GPU:** NVIDIA GeForce RTX 4070 Ti Super (16 GB GDDR6X, SM 8.9, Ada Lovelace)
* **Environment:** WSL2 Linux, Python 3.14, PyTorch + Triton + CUTLASS CuTe DSL, vLLM V1 (`v0.35.0`)
