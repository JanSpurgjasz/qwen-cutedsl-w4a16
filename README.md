# qwen-cutedsl-w4a16

Custom **CuTe DSL + Triton + inline PTX** **W4A16** (INT4 weights, **pure FP16 activations — no activation quantization**, `group_size=128`) inference backend and drop-in **vLLM V1 quantization plugin** (`--quantization cutedsl_awq`) targeting **NVIDIA Ada Lovelace (SM 8.9)** — benchmarked on **Qwen2.5-7B-Instruct** and **Qwen2.5-1.5B-Instruct** (RTX 4070 Ti Super, 16 GB).

Compared against both **Pure PyTorch FP16 (`transformers`)** and vLLM's default **AWQ-Marlin** backend:
* **4.02× faster 1-user decode** (`28.5 → 114.5 tok/s`, **1.03× vs AWQ-Marlin**), **-62% weight VRAM** (`14.23 → 5.40 GiB`), and **13.7× higher max cold throughput** vs Pure PyTorch FP16 (which hits **OOM at `B = 4`** on 16 GB).
* **1.32×–1.35× faster end-to-end prefill** (**1.21× on 32k-token PDFs**), **1.11× faster batched decode at `B = 64`** (`3,987 → 4,426 tok/s`), **1.67× higher cold Pareto throughput (`B = 64`)**, and **1.18× higher prefix-cached throughput (`18,842 tok/s`)** vs **AWQ-Marlin**.
* **-45% peak activation VRAM** (`1.04 → 0.57 GiB`) and **-16% CUDA Graph memory** (`0.49 → 0.41 GiB`) achieved purely through **Fused W4A16 SwiGLU** (eliminating the `[M, 37888]` intermediate MLP buffer — **zero activation quantization**), expanding KV cache capacity by **+8.5%–10.4%** with **accuracy parity** (within FP16 reduction variance) across WikiText-2, GSM8K, ARC-Challenge, and GPQA-Diamond.

---

## Real-Time 1:1 Streaming Demo (Pure PyTorch FP16 vs AWQ-Marlin vs CuTeDSL-AWQ)

Recorded live token-by-token on `Qwen2.5-7B-Instruct` (RTX 4070 Ti Super 16 GB, ~2,000-token technical prompt, `max_tokens=210`, 1:1 wall-clock speed):

![Real-Time 3-Way Streaming Demo: Pure PyTorch FP16 vs AWQ-Marlin vs CuTeDSL-AWQ](assets/demo_streaming.gif)

| Backend (`Qwen2.5-7B-Instruct`, 1:1 live run) | TTFT | Total Time | E2E Speed | Weight / Peak Act VRAM |
| :--- | :---: | :---: | :---: | :---: |
| **Pure PyTorch FP16** (`transformers`, SDPA) | `1217 ms` | `9.47 s` | `22.2 tok/s` | `14.23 GiB` (OOM @ `B=4`) |
| **AWQ-Marlin** (vLLM V1 default) | `654 ms` | `2.51 s` | `83.8 tok/s` | `5.28 GiB` / `1.04 GiB` act |
| **CuTeDSL-AWQ** (`NT2 + Fused SwiGLU`) | **`488 ms` (`1.34×` vs Marlin)** | **`2.43 s` (`3.90×` vs PyTorch)** | **`86.5 tok/s`** | **`5.40 GiB` / `0.57 GiB` act (`-45%`)** |

---

## Pareto Frontier: Throughput (`input + output + cached`) vs E2E Interactivity

Measured end-to-end in **vLLM V1** (`v0.35.0`, FP16, `torch.compile` + FULL/PIECEWISE CUDA Graphs, FlashAttention-2) alongside **Pure PyTorch FP16 (`transformers`)** across concurrencies `B = 1..64`:

* **Cold Prefill + Decode (`enable_prefix_caching=False`):** `1024 input + 128 output` tokens per request.
* **Prefix-Cached Serving (`enable_prefix_caching=True`):** `1536 cached + 512 unique input + 128 output` tokens per request.
* **E2E Interactivity:** `output_tokens / E2E_latency` (`tok/s/user`, including TTFT).

![Pareto Frontier: Pure PyTorch FP16 vs AWQ-Marlin vs CuTeDSL-AWQ](assets/pareto_throughput_vs_interactivity.png)

### Cold Prefill + Decode (`1024 in + 128 out`, no prefix cache)

| Concurrency (`B`) | Pure PyTorch FP16 | AWQ-Marlin Total | **CuTeDSL-AWQ Total** | vs Marlin / vs PyTorch | **CuTeDSL E2E Interactivity** | TTFT (`Marlin → CuTeDSL`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `271.6 tok/s` (`30.2 tok/s/u`) | `835.6 tok/s` | **`941.5 tok/s`** | **`1.13×` / `3.47×`** | **`104.6 tok/s/u`** | `189 ms → 130 ms` (`-31%`) |
| **2** | `478.9 tok/s` (`26.6 tok/s/u`) | `1,504.7 tok/s` | **`1,566.7 tok/s`** | **`1.04×` / `3.27×`** | **`87.0 tok/s/u`** | `360 ms → 256 ms` (`-29%`) |
| **4** | **OOM (`>15.5 GiB`)** | `2,391.4 tok/s` | **`2,489.4 tok/s`** | **`1.04×`** / OOM | **`69.2 tok/s/u`** | `719 ms → 535 ms` (`-26%`) |
| **8** | **OOM** | `2,913.5 tok/s` | **`3,857.6 tok/s`** | **`1.32×`** / OOM | **`53.6 tok/s/u`** | `1,750 ms → 1,049 ms` (`-40%`) |
| **16** | **OOM** | `3,828.8 tok/s` | **`5,156.4 tok/s`** | **`1.35×`** / OOM | **`35.8 tok/s/u`** | `3,497 ms → 2,091 ms` (`-40%`) |
| **32** | **OOM** | `4,415.9 tok/s` | **`6,255.2 tok/s`** | **`1.42×`** / OOM | **`21.7 tok/s/u`** | `6,328 ms → 4,183 ms` (`-34%`) |
| **64** | **OOM** | `3,923.2 tok/s` | **`6,557.5 tok/s`** | **`1.67×`** / **`13.7×`**† | **`11.4 tok/s/u`** | `12,363 ms → 8,389 ms` (`-32%`) |

*† `13.7×` compared to Pure PyTorch FP16 peak cold throughput before OOM (`478.9 tok/s` at `B = 2`).*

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

## End-to-End Prefill (512 → 32k PDF) & 1-User Decode (`Qwen2.5-7B`)

![End-to-End Prefill Scaling and 1-User Decode](assets/prefill_and_ttft_7b.png)

| Workload (`Qwen2.5-7B-Instruct`, pure FP16 activations) | Pure PyTorch FP16 | vLLM AWQ-Marlin | **vLLM CuTeDSL-AWQ** | Speedup vs Marlin / PyTorch |
| :--- | :---: | :---: | :---: | :---: |
| **Prefill 512** (`2048 tok`) | `4,290.1 tok/s` | `5,664.2 tok/s` | **`7,515.1 tok/s`** | **`1.33×` / `1.75×`** |
| **Prefill 1024** (`4096 tok`) | `4,529.2 tok/s` | `5,754.6 tok/s` | **`7,755.7 tok/s`** | **`1.35×` / `1.71×`** |
| **Prefill 2048** (`4096 tok`) | `4,373.8 tok/s` | `5,591.4 tok/s` | **`7,399.5 tok/s`** | **`1.32×` / `1.69×`** |
| **Prefill 4096** (`8192 tok`) | **OOM** | `5,401.2 tok/s` | **`7,192.1 tok/s`** | **`1.33×`** |
| **Prefill 32k PDF** (`32,000 tok`, 1 user) | **OOM** | `3,735.6 tok/s` (`8.57 s`) | **`4,510.2 tok/s` (`7.09 s`)** | **`1.21×`** (`-1.48 s` TTFT) |
| **E2E 32k PDF + 128-tok answer** (1 user) | **OOM** | `10.97 s` | **`8.64 s`** | **`1.27×`** (`-2.33 s`) |
| **Pure Decode `B = 1`** (`ctx=64, gen=256`) | `28.5 tok/s` | `111.1 tok/s` | **`114.5 tok/s`** | **`1.03×`** / **`4.02×`** |
| **Pure Decode `B = 8 / 16 / 32 / 64`** | **OOM @ B=4** | `858 / 1,670 / 3,257 / 3,987 tok/s` | `840 / 1,641 / 3,074 /` **`4,426 tok/s`** | `0.98× / 0.98× / 0.94× /` **`1.11×`** |

> **Why peak activation VRAM drops by 45% without touching precision:** Both vLLM backends keep activations in full **FP16** (`W4A16`). In standard vLLM/Marlin, `gate_up_proj` writes a `[M, 37888]` FP16 tensor to VRAM (`148 MiB` at `M=2048`, scaling to `592 MiB` at vLLM's `max_num_batched_tokens=8192`) before `silu_and_mul` reads it back. Our `w4a16_nt2_fused_swiglu` computes `SiLU(gate) * up` inside registers and writes `[M, 18944]` directly, freeing **480 MiB** of peak transient VRAM (`1.04 → 0.57 GiB`, including caching-allocator headroom) and trimming CUDA Graph memory (`0.49 → 0.41 GiB`). At `4,352` max context this expands KV cache capacity from **98,304 → 108,544 tokens (+10.4%)** at `gpu_memory_utilization=0.78` (and **119,808 → 130,048 tokens, +8.5%** at `0.85`). *(Note: 32k-PDF rows were measured separately with `max_model_len=32768`; the tok/s drop at 32k reflects $O(L^2)$ FlashAttention-2 compute scaling, while our GEMM savings remain constant at ~0.045 ms/tok.)*

![Decode Batch Scaling (B=1..64) on Qwen2.5-7B](assets/decode_batch_scaling_7b.png)

![VRAM & KV-Cache Budget Breakdown on 16 GB GPU](assets/vram_kv_budget_7b.png)

---

## Inside the Kernel: Silicon Architecture & `ncu` / `nsys` Profiling (SM 8.9)

Using `vLLM torch.profiler`, **NVIDIA Nsight Systems (`nsys`)**, and **NVIDIA Nsight Compute (`ncu`)** on cold DRAM (measured Speed-of-Light copy ceiling on RTX 4070 Ti Super: **`621.2 GB/s`** vs 672 GB/s theoretical), we diagnosed and eliminated the exact memory bottlenecks in our `M=1` CuTe DSL decode kernels across all 4 projection shapes (`gate_up`, `down`, `qkv`, `o`):

![SM 8.9 Roofline Analysis on RTX 4070 Ti Super](assets/roofline_sm89.png)

![Inside CuTe DSL v2 W4A16 Decode Kernel Architecture](assets/kernel_architecture_blog.png)

![SM 8.9 Kernel Optimization Deep-Dive with ncu Telemetry](assets/kernel_opt_deepdive.png)

### Key Micro-Architectural Wins (`ncu` & `nsys`)
1. **128-Byte Full Cache-Line Warp Coalescing (`n_lane = tidx % 32`):** Replaced 8-lane strided reads (`3.92` L1 sectors/req) with 32 consecutive threads reading 4 B each (`128 B` contiguous cache line → **`2.06` sectors/req**, `-47%`, zero intra-warp `shuffle_sync_bfly`).
2. **4-Row Global Load Batching:** Issuing `u0, u1, u2, u3` loads back-to-back before ALU overlaps GDDR6X latency, cutting `long_scoreboard` warp stalls by **24%** (`20.55 → 15.60`).
3. **Deferred Scale & Zero Loads:** Algebraic factoring ($s \sum x_k q_k + (z_{\text{adj}} + 16s)\sum x_k$) keeps scales/zeros out of the inner `K=128` loop, dropping register pressure from **`53 → 38–42` regs/thread** (vs `110` in Marlin) and enabling 8 warps/CTA (`74.2%` occupancy on `gate_up`).
4. **28-Layer Cold-DRAM Dominance (CUDA Graph):**
   * **`gate_up` (28 real layers, `2.02 GB`):** CuTe DSL v2 (`bn=128, nw=8`) hits **`3.294 ms` (`613.9 GB/s` = `98.8%` SoL)** vs AWQ-Marlin **`3.589 ms` (`1.09×` faster)**.
   * **`down_proj` (`ncu`):** **`59.55 µs` (`92.71%` peak DRAM, `0 B` write waste)** vs AWQ-Marlin **`62.30 µs` (`88.62%` DRAM)**.
   * **`nsys` B=1 Timeline:** CUDA Graphs keep GPU busy **`97.7%`** of the decode step (launch bubbles only **`2.3%`**).

---

## Kernel-Level & Multi-Model Scaling (Qwen2.5-1.5B & 7B)

![Qwen2.5-7B Benchmark and Speedup Ratio](assets/benchmark_7b_and_ratio.png)

![Qwen2.5-7B End-to-End TTFT Scaling](assets/benchmark_ttft_e2e_7b.png)

![Qwen2.5-1.5B Benchmark](assets/benchmark_1_5b.png)

---

## Accuracy & Quality Parity (`lm-eval` + `pytest`)

All kernels are verified against FP32 reference dequantization within **`rtol=1e-3, atol=1e-3`** across `206/206` unit tests (`tests/test_w4a16.py`), including non-divisible `M` (`1, 5, 9, 17, 33, 65, 513`) and non-divisible intermediate dimensions.

![Quality Ablation Across Quantization Backends](assets/quality_ablation.png)

| Model | Benchmark | AWQ-Marlin (vLLM) | **CuTeDSL-AWQ (`NT2 + Fused SwiGLU`)** | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **Qwen2.5-7B-Instruct-AWQ** | **GPQA Diamond** (0-shot, 198 Q) | `31.82%` | **`31.82%`** | `0.00 pp` |
| **Qwen2.5-7B-Instruct-AWQ** | **GSM8K** (flexible / strict, 1319 Q) | `80.44%` / `76.12%` | **`80.52%` / `75.82%`** | `+0.08 pp` / `-0.30 pp` |
| **Qwen2.5-7B-Instruct-AWQ** | **ARC-Challenge** (`acc_norm`, 1172 Q) | `54.27%` | **`54.44%`** | `+0.17 pp` |
| **Qwen2.5-7B-Instruct-AWQ** | **WikiText-2** (`word_ppl`, matched run) | `10.5991` | **`10.5950`** | `-0.0041` (better) |
| **Qwen2.5-1.5B-Instruct-AWQ** | **WikiText-2** (`word_ppl`) | `14.6207` | **`14.6217`** | `+0.0010` |
| **Qwen2.5-1.5B-Instruct-AWQ** | **GSM8K** (flexible / strict) | `49.73%` / `48.82%` | **`49.89%` / `49.05%`** | `+0.16 pp` / `+0.23 pp` |

*Note: An additional standalone WikiText-2 check at `max_len=4096` with final Fused SwiGLU enabled yielded PPL `10.1272` (lower than the matched-run PPL `10.5950` above due to the longer evaluation context window).*

---

## Architecture & Hybrid SM 8.9 Dispatch

1. **Zero-Copy `W_nt2` Layout (`[K // 2, N]` `uint8`):** AutoAWQ `int32` weights are repacked once at load time into `W_nt2 [K // 2, N]` (each byte packs rows `k` and `k + 64`). Scales and pre-adjusted zeros (`zeros_adj = -(qzero + 16) * scale`) are stored in FP16 `[G, N]`.
2. **Bit-Exact Inline PTX Register Dequantization (`lop3.b32 + fma.rn.f16x2`):** Unpacks INT4 directly into the FP16 mantissa of `16.0` (`0x4C00`) in 2 register-to-register instructions with zero SMEM roundtrips.
3. **Fused W4A16 SwiGLU (`SiLU(X @ W_gate) * (X @ W_up)`):** Wired into vLLM's `GLUFuser` via `torch.library.custom_op` (`qwen_hybrid::w4a16_nt2_fused_swiglu`), compatible with `torch.compile` and CUDA Graphs (`CUTEDSL_FUSE_SWIGLU=0|1`, enabled by default).
4. **Hybrid SM 8.9 Router (`cutedsl_ops/w4a16_nt2.py`):**
   * **`M = 1`:** CuTe DSL v2 (`bn=128/64`, `nw=4/8`, `sk=1` for `gate_up` @ `613.9 GB/s`, **1-kernel Split-K** with self-resetting GPU semaphore for `qkv/o`, 2-kernel `sk=7` for `down`) + multi-block `_fast_silu_and_mul_kernel` (`3.1×` faster than vLLM's 1-block SiLU at `M=1`).
   * **`M = 2..16` (Low-Batch Decode / SpecDec):** **1-kernel Split-K** Triton Tensor Core tiles (`16×64`, `hk=64`, `w=4`, `sk=7/8` for `down/qkv/o`, eliminating 84 epilogue launches per token).
   * **`M = 17..48`:** `32×64` TC tiles with 1-kernel Split-K for `qkv` (`sk=4`) and `o` (`sk=2`, `1.17×` vs Marlin), 2-kernel `sk=2` for `down`, plus **sequential low-register Fused SwiGLU (`32×64, s=4`)** for `M = 25..47`.
   * **`M = 49..64`:** Cold-DRAM tuned `64×128 sk=4` (`down`, `1.22×`), `32×64 sk=1/2` (`o`/`qkv`, `1.15×–1.22×`), and parallel `64×128` Fused SwiGLU (`1.11×` E2E at `B = 64`).
   * **Prefill (`M = 65..8192`):** Tensor Core FP16-accumulated within `K=128` groups + FP32 outer accumulator (bypassing GeForce Ada's 50% FP32-accum Tensor Core throttle → **`112.8–122.1 TFLOPS`** measured in `ncu`) + parallel `64×128` Fused SwiGLU.

---

## Quickstart & Reproducibility

```bash
git clone https://github.com/JanSpurgjasz/qwen-cutedsl-w4a16.git
cd qwen-cutedsl-w4a16
pip install --no-build-isolation --no-deps -e .

# Unit tests (206 cases, rtol=1e-3, atol=1e-3)
pytest -q tests/test_w4a16.py

# Run vLLM serving with our plugin
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --dtype float16 --quantization cutedsl_awq --max-model-len 4096

# Benchmarks & Demo GIF
python benchmark/bench_vllm_e2e_7b.py
python benchmark/bench_32k_and_profile_decode.py
python benchmark/bench_pytorch_baseline_7b.py
python benchmark/bench_pareto_7b.py
python benchmark/record_demo_gif.py
```

---

## Hardware & Software Environment

* **GPU:** NVIDIA GeForce RTX 4070 Ti Super (16 GB GDDR6X, SM 8.9, Ada Lovelace, 621.2 GB/s measured DRAM copy ceiling)
* **Stack:** WSL2 Linux, Python 3.14, PyTorch 2.14 + Triton + CUTLASS CuTe DSL, vLLM V1 (`v0.35.0`), Nsight Compute (`ncu`), Nsight Systems (`nsys`)
