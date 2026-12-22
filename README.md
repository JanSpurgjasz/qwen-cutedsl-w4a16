# Custom W4A16 (INT4) Kernels & vLLM AWQ Backend for Qwen2.5

End-to-end **CuTe DSL + Zero-Transpose `NT2` Triton (`PTX prmt + lop3.b32 + fma.rn.f16x2`)** W4A16 (`group_size=128`, asymmetric INT4) linear backend integrated as a native vLLM quantization plugin (`cutedsl_awq` and `cutedsl_w4a16`), benchmarked 1:1 against the official vLLM **AWQ-Marlin** backend on **Qwen2.5-1.5B-Instruct** and **Qwen2.5-7B-Instruct-AWQ**.

Tested environment: **NVIDIA RTX 4070 Ti Super (16 GiB VRAM, SM 8.9 / Ada Lovelace)**, **vLLM v0.35.0 (V1 engine)**, **Python 3.14**, **WSL2** *(note: pinned host memory is unavailable under WSL2, adding a small fixed CPU-side overhead on low-batch decode)*.

---

## Key Highlights

- **TTFT & Prefill (`7B`, `prefix_cache=OFF`, `kv=auto`):** outperforms official vLLM `AWQ-Marlin` across all 7 tested prompt/batch configurations — **`1.17×–1.38×` faster** (**`282.1 ms` vs `388.1 ms`** TTFT at `2048 × 1`; **`7,505` vs `5,670 tok/s`** at `512 × 8`) by unlocking SM 8.9 `2×` FP16-accumulated Tensor Cores (`~114 TFLOPS` sustained vs the `~88 TFLOPS` FP32-acc hardware ceiling).
- **Single-Stream Decode (`B = 1`, CuTe DSL `NT2 Split-K`):** beats `AWQ-Marlin` on both models with a **single copy of weights in VRAM** — **`120.6` vs `113.7 tok/s` (`1.06×`)** on `7B` and **`332.4` vs `329.2 tok/s` (`1.01×`, `2.23×` vs BF16)** on `1.5B`.
- **High-Batch Decode (`B = 32..512`, `kv=auto`):** beats `AWQ-Marlin` at every point from `B = 32` upwards — up to **`1.34×`** on `7B` (`B=256`: **`5,630` vs `4,214 tok/s`**; `B=128`: **`5,208` vs `4,413 tok/s`**) and **`1.22×`** on `1.5B` (`B=512`: **`21,807` vs `17,881 tok/s`**).
- **End-to-End Serving (`7B`, `prefix_cache=OFF`):** **`1.83×` faster** under high concurrency (`512 → 128, B=64`: **`7.035 s` / `5,822 tok/s`** vs `12.859 s` / `3,185 tok/s`), **`1.06×`** at `1024 → 128, B=16`, and **`1.34×` faster** across the full 3-task `lm-eval` suite (`468.2 s` vs `625.7 s`).
- **1:1 Quality Parity with `AWQ-Marlin` (`lm-eval`, lossless `kv=auto`, same frozen build):**
  - `7B`: WikiText-2 PPL **`10.595`** vs `10.599`, GSM8K 5-shot **`75.82%` strict / `80.52%` flex** vs `76.12%` / `80.44%`, ARC-Challenge `acc_norm` **`54.44%`** vs `54.27%`.
  - `1.5B`: WikiText-2 PPL **`14.622`** vs `14.62`, GSM8K 5-shot **`49.05%` strict / `49.89%` flex** vs `48.8%` / `49.7%`.
- **Single-copy VRAM footprint:** `5.39 GiB` vs `5.28 GiB` Marlin (`7B`, keeping `6.45–6.67 GiB` free for KV cache); `1.13 GiB` vs `1.09 GiB` Marlin (`1.5B`, **`2.63×` smaller** than `2.97 GiB` BF16).
- **Verification:** **`185/185`** `pytest` checks passing across `CuTe DSL NT2 Split-K` + `Triton NT2-TC` (`FP16`/`BF16`, `M=1..512`, `1.5B`/`7B` shapes), `25×` activation outliers, and fused AWQ bit-unpacking.

---

## Architecture & Optimization Path

The production `cutedsl_awq` backend (`cutedsl_ops/w4a16_nt2.py`) uses a **single-copy, Zero-Transpose `NT2` layout**: weights are repacked directly from AutoAWQ `[K, N // 8] int32` into **`W_nt2 [K // 2, N] uint8`** (`lo` nibble = `k[0..63]`, `hi` nibble = `k[64..127]` within each `group_size=128` block) with `[G, N]` FP16 metadata (`scales_t`, `zeros_adj_t = -(qz + 16) * s`).

This eliminates every `tl.trans()` from both model loading and the Tensor Core inner loop, preserves 100% coalesced loads along `N`, and removes the `Dequant + cuBLAS` prefill fallback completely.

| Regime | Kernel Path (`cutedsl_ops/w4a16_nt2.py`) | Key Design Choices |
| :--- | :--- | :--- |
| **Model load** | **Fused Triton `NT2` Repacker** | Unpacks AutoAWQ `[0, 2, 4, 6, 1, 3, 5, 7]` order directly into `[K // 2, N]` with **zero transposes** and zero `[K, N]` intermediates. |
| **`M = 1` (`N <= 4608`)** | **CuTe DSL `NT2 Split-K` GEMV** | Reads `W_nt2.view(int32)` (`0` extra VRAM), `8` N-lanes (`32 B` GDDR6X sector) × `4` K-lanes/warp × `4` warps/block (each warp owns distinct `g` groups → `4×` fewer scale/zero loads) with `grid_y = SPLIT_K` and preallocated CUDA-Graph-safe `partials`. |
| **`M = 1` (`N > 4608`)** | **1-Kernel 2D-GEMV (`gate_up`)** | Coalesced `64 × 128` tiles, `SPLIT_K = 1`, `HFMA2` dequantization (`3.13 ms` across 28 layers on `7B`). |
| **`M = 2..128`** | **Zero-Transpose `NT2` TC (`PTX lop3.b32`)** | Shape-aware `(BM, BN, HALF_K, SPLIT_K)` routing, inline PTX `prmt.b32 + lop3.b32 + fma.rn.f16x2` (`5` instructions per `half2`, bit-exact with FP16 reference), `out_dtype=tl.float16` inner group accumulation (`K=128`) + `FP32` accumulation across groups. |
| **`M >= 256` & Prefill** | **Fused `NT2` TC (`BM=64, BN=128, nw=4, ns=3`)** | L2 swizzling (`GROUP_M=8`), `EVEN_M`/`EVEN_N` unmasked fast paths, zero temporary FP16 weight buffer in VRAM (saves ~26 GB GDDR6X traffic per 7B prefill pass); sustained **`~114 TFLOPS`** on RTX 4070 Ti Super. |
| **RTN Path (`cutedsl_w4a16`)** | **CuTe DSL GEMV + Triton TC** | Retained in `cutedsl_ops/w4a16_gemv.py` (3-way shape-routed `M=1` CuTe DSL GEMV hitting `5.72 ms` / `~606 GB/s` Cold-L2 on 7B). |

---

## Benchmark Results (`kv_cache_dtype="auto"`)

### 1. TTFT, Prefill & End-to-End Serving — Qwen2.5-7B-Instruct-AWQ (`prefix_cache=OFF`)

![Qwen2.5-7B TTFT Prefill and End-to-End Serving](assets/benchmark_ttft_e2e_7b.png)

| Prompt × Batch | AWQ-Marlin TTFT | **CuTeDSL + NT2 TTFT** | AWQ-Marlin Prefill | **CuTeDSL + NT2 Prefill** | Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `512 × 1` | 93.2 ms | **76.8 ms** | 5,493.9 tok/s | **6,668.5 tok/s** | **1.21×** |
| `1024 × 1` | 186.3 ms | **146.7 ms** | 5,495.1 tok/s | **6,982.5 tok/s** | **1.27×** |
| `2048 × 1` | 388.1 ms | **282.1 ms** | 5,277.0 tok/s | **7,259.4 tok/s** | **1.38×** |
| `3072 × 1` | 576.8 ms | **436.2 ms** | 5,325.9 tok/s | **7,042.6 tok/s** | **1.32×** |
| `512 × 8` | 722.4 ms | **545.8 ms** | 5,670.2 tok/s | **7,505.0 tok/s** | **1.32×** |
| `1024 × 4` | 680.3 ms | **550.0 ms** | 6,020.7 tok/s | **7,447.1 tok/s** | **1.24×** |
| `2048 × 4` | 1,373.7 ms | **1,169.9 ms** | 5,963.6 tok/s | **7,002.6 tok/s** | **1.17×** |

| Workload (`Prompt → Out`, Batch) | AWQ-Marlin E2E | **CuTeDSL + NT2 E2E** | AWQ-Marlin Total tok/s | **CuTeDSL + NT2 Total tok/s** | Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1024 → 128`, `B=1` | **1.250 s** | 1.399 s | **921.3** | 823.3 | 0.89× |
| `2048 → 128`, `B=1` | **1.439 s** | 1.518 s | **1,512.0** | 1,433.5 | 0.95× |
| `512 → 128`, `B=16` | **2.565 s** | 2.643 s | **3,992.2** | 3,875.0 | 0.97× |
| `1024 → 128`, `B=16` | 4.022 s | **3.808 s** | 4,582.5 | **4,840.8** | **1.06×** |
| `512 → 128`, `B=64` | 12.859 s | **7.035 s** | 3,185.3 | **5,822.3** | **1.83×** |
| Full `lm-eval` (WikiText + GSM8K + ARC-C) | 625.7 s | **468.2 s** | — | — | **1.34×** |

---

### 2. Decode Scaling — Qwen2.5-7B-Instruct-AWQ (256 output tokens)

![Qwen2.5-7B Throughput and Relative Ratio vs Marlin](assets/benchmark_7b_and_ratio.png)

| Batch | AWQ-Marlin (tok/s) | CuTeDSL + Triton NT2 AWQ (tok/s) | vs Marlin |
| :---: | :---: | :---: | :---: |
| 1 | 113.7 | **120.6** | **1.06×** |
| 4 | **446.0** | 418.6 | 0.94× |
| 8 | **872.8** | 815.4 | 0.93× |
| 16 | **1,658.6** | 1,583.5 | 0.95× |
| 32 | 2,966.9 | **3,068.8** | **1.03×** |
| 64 | 3,807.4 | **4,030.5** | **1.06×** |
| 128 | 4,413.4 | **5,207.8** | **1.18×** |
| 256 | 4,213.7 | **5,630.4** | **1.34×** |

---

### 3. Decode Scaling — Qwen2.5-1.5B-Instruct (256 output tokens, unquantized `lm_head`)

![Qwen2.5-1.5B Throughput and Pareto Frontier](assets/benchmark_1_5b.png)

| Batch | BF16 (tok/s) | AWQ-Marlin (tok/s) | CuTeDSL + Triton NT2 AWQ (tok/s) | vs BF16 | vs Marlin |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 148.9 | 329.2 | **332.4** | **2.23×** | **1.01×** |
| 4 | 536.4 | **1,261.9** | 1,161.6 | **2.17×** | 0.92× |
| 8 | 1,112.4 | **2,498.3** | 2,264.2 | **2.04×** | 0.91× |
| 16 | 2,142.0 | **4,693.5** | 4,393.7 | **2.05×** | 0.94× |
| 32 | 3,868.8 | 8,221.0 | **8,645.0** | **2.23×** | **1.05×** |
| 64 | 6,935.6 | 11,713.5 | **11,939.2** | **1.72×** | **1.02×** |
| 128 | 12,546.6 | 15,009.1 | **15,463.5** | **1.23×** | **1.03×** |
| 256 | 15,878.4 | 16,717.3 | **18,696.5** | **1.18×** | **1.12×** |
| 384 | 16,175.4 | 17,287.1 | **20,039.5** | **1.24×** | **1.16×** |
| 512 | 16,136.5 | 17,881.4 | **21,807.1** | **1.35×** | **1.22×** |

---

## Quality Evaluation & Ablations (`lm-eval`)

![Quality Parity and Quantization Ablation](assets/quality_ablation.png)

| Model & Backend | KV dtype | WikiText-2 PPL ↓ | GSM8K 5-shot (strict / flex) ↑ | ARC-C `acc_norm` ↑ |
| :--- | :---: | :---: | :---: | :---: |
| `1.5B` BF16 Baseline | `auto` | 13.47 | 53.3% / 59.1% | — |
| `1.5B` RTN (`cutedsl_w4a16`, 4-bit `lm_head`) | `auto` | 16.22 | 41.8% / 36.9% | — |
| `1.5B` AWQ (`cutedsl_awq`, cast `fp16→bf16`) | `auto` | 14.64 | 49.2% / 50.3% | — |
| `1.5B` AWQ (`cutedsl_awq` CuTeDSL + NT2, native `fp16`) | `auto` | **14.622** | **49.05%** / **49.89%** | — |
| `1.5B` AWQ (`awq_marlin`, official vLLM) | `auto` | **14.62** | 48.8% / 49.7% | — |
| `1.5B` AWQ (`cutedsl_awq`, **uncalibrated FP8**) | `fp8` | **73.36** | **0.8%** / 1.4% | — |
| `7B` AWQ (`cutedsl_awq` CuTeDSL + NT2, native `fp16`) | `auto` | **10.595** | 75.82% / **80.52%** | **54.44%** |
| `7B` AWQ (`awq_marlin`, official vLLM) | `auto` | 10.599 | **76.12%** / 80.44% | 54.27% |

### Key Ablation Findings
1. **Uncalibrated FP8 KV cache breaks Qwen2.5-1.5B:** without calibrated `k_scale`/`v_scale`, activation outliers overflow FP8 E4M3 (`±448`), collapsing GSM8K from **`49.05%` → `0.8%`** (`PPL 14.62 → 73.36`). All production benchmarks therefore use lossless `kv_cache_dtype="auto"`.
2. **Naive RTN vs calibrated AWQ:** RTN yielded `~11.1–11.8%` relative weight error on `down_proj` outliers (`PPL 16.22`, GSM8K `41.8%`), while calibrated AWQ recovered 1:1 parity with Marlin.
3. **Preserving native `FP16` scales:** avoiding `float16 → bfloat16` casting preserved the 10-bit scale mantissa (`PPL 14.64 → 14.622`).
4. **Why Zero-Transpose `NT2` + `out_dtype=tl.float16` beats `AWQ-Marlin` in prefill and large batches:** consumer Ada Lovelace (SM 8.9) cuts `FP32`-accumulated Tensor Core throughput in half (`~88 TFLOPS`) compared to `FP16`-accumulated MMA (`~176 TFLOPS`). Accumulating within each `K=128` quantization group in `FP16` and across groups in `FP32` unlocks `~114 TFLOPS` sustained while maintaining cosine similarity `> 0.9999` and 1:1 `lm-eval` parity.
5. **Single-copy CuTe DSL `NT2 Split-K` closes the `M = 1` gap:** operating directly on `W_nt2.view(int32)` with warp-level group striding and `SPLIT_K` keeps VRAM identical to Marlin (`5.39 GiB` on `7B`) while beating Marlin at `B = 1` (`1.06×` on `7B`, `1.01×` on `1.5B`).

---

## Reproducing

```bash
# Install editable vLLM plugin (entry point registered automatically per worker)
pip install -e . --no-build-isolation

# Correctness & AWQ/NT2 parity tests (185 checks)
pytest -q tests/test_w4a16.py

# TTFT, Prefill & End-to-End 1:1 comparison (7B, prefix_cache=OFF, kv=auto)
PYTHONPATH=. python benchmark/bench_vllm_e2e_ttft.py --backend awq_marlin --tag 7b
PYTHONPATH=. python benchmark/bench_vllm_e2e_ttft.py --backend cutedsl_awq --tag 7b

# Decode scaling benchmarks (1.5B and 7B, lossless kv=auto)
python benchmark/bench_vllm_compare.py --backend cutedsl_awq_fp16 --kv-dtype auto
python benchmark/bench_vllm_7b.py --backend cutedsl_awq_fp16

# Full quality evaluation via lm-eval (1.5B and 7B, lossless kv=auto)
python benchmark/run_lm_eval.py --preset cutedsl_awq_fp16_1.5b --tasks wikitext,gsm8k --kv-dtype auto
python benchmark/run_lm_eval.py --preset cutedsl_awq_fp16_7b --tasks wikitext,gsm8k,arc_challenge --kv-dtype auto

# Regenerate all 4 plots from results/*.json
python benchmark/generate_plots.py
```

## Engineering Notes & Known Limitations
- Tuned for single-GPU consumer Ada Lovelace (SM 8.9, 66 SMs); `SPLIT_K` targets would benefit from querying `sm_count` dynamically on other GPUs.
- At `Batch = 4..16`, the Triton TC path slightly trails hand-tuned PTX `AWQ-Marlin` (`0.91×–0.95×`); closing that remaining ~5–9% gap requires warp-specialized PTX `ldmatrix` + `mma.sync` over the `NT2` layout.
