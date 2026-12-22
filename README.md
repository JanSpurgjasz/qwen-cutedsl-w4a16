# Custom W4A16 (INT4) Kernels & vLLM AWQ Backend for Qwen2.5

End-to-end **CuTe DSL + Triton** W4A16 (`group_size=128`, asymmetric INT4) linear backend integrated as a native vLLM quantization plugin (`cutedsl_awq` and `cutedsl_w4a16`), benchmarked 1:1 against the official vLLM **AWQ-Marlin** backend on **Qwen2.5-1.5B-Instruct** and **Qwen2.5-7B-Instruct-AWQ**.

Tested environment: **NVIDIA RTX 4070 Ti Super (16 GiB VRAM, SM 8.9 / Ada Lovelace)**, **vLLM v0.35.0 (V1 engine)**, **Python 3.14**, **WSL2** *(note: pinned host memory is unavailable under WSL2, adding a small fixed CPU-side overhead on low-batch decode)*.

---

## Key Highlights

- **Decode (`Batch = 1`, `kv=auto`):** beats official vLLM `AWQ-Marlin` on both models — **384.6 vs 329.2 tok/s (`+17%`, `2.58×` vs BF16)** on `1.5B` and **121.7 vs 113.7 tok/s (`+7%`, up to `123.8 tok/s` / `+9%`)** on `7B`.
- **Cold-L2 GEMV bandwidth (`7B`, 28 layers extrapolated):** **`5.72 ms`** (~`3.47 GB` weights + metadata read → **`~606 GB/s`** effective GDDR6X bandwidth).
- **1:1 Quality Parity with `AWQ-Marlin`:**
  - `1.5B`: WikiText-2 PPL **`14.62`** vs `14.62`, GSM8K 5-shot **`49.0%`** vs `48.8%`
  - `7B`: WikiText-2 PPL **`10.58`** vs `10.60`, GSM8K 5-shot **`75.9%`** vs `76.1%` (flex: **`80.7%`** vs `80.4%`), ARC-Challenge `acc_norm` **`54.4%`** vs `54.3%`
- **Real `lm-eval` end-to-end speed (`7B`):** **`+6.0%`** faster on full GSM8K (`6:52` vs `7:15`, `504.2` vs `475.8 out tok/s`) and **`+3.2%–4.1%`** faster on WikiText prefill.
- **Memory footprint parity:** `1.11 GiB` vs `1.09 GiB` Marlin (`1.5B`, **`2.68×` smaller** than `2.97 GiB` BF16); `5.37 GiB` vs `5.28 GiB` Marlin (`7B`).
- **Verification:** `101/101` `pytest` checks passing across `FP16`/`BF16`, `1.5B` and `7B` shapes, `25×` activation outliers, and Triton AWQ bit-unpacking.

---

## Architecture & Optimization Path

Hybrid dispatcher (`cutedsl_ops/w4a16_gemv.py` + `cutedsl_ops/w4a16_tc_gemm.py`) backed by a single-copy `[G, N]` FP16 metadata layout (`scales_t`, `zeros_adj_t = -(qz + 16) * s`):

| Regime | Backend | Design Choices |
| :--- | :--- | :--- |
| **`M = 1`** | **CuTe DSL GEMV** | 3-way shape routing: `2row-4w` (`N > 4096`, input `x` reuse), `4wpr` (`N <= 4096, K >= 4096`, ~full SM occupancy), `1row-2w` (no SMEM barrier). `LDG.64` packed loads. |
| **`M = 2..3`** | **CuTe DSL Small-M** | Register-level dequantization without Tensor Core padding overhead. |
| **`M = 4..256`** | **Triton TC GEMM** | 100% coalesced `W` reads (`offs_b` contiguous), `eviction_policy` hints (`W`: `evict_first`, `X`: `evict_last`). On `FP16`: single-instruction `HFMA2` `(16 + q) * s + z_adj`, sequential `w_lo -> dot -> w_hi -> dot`, and **`out_dtype=tl.float16`** inner accumulation (`2×` Tensor Core throughput on SM 8.9) with `FP32` accumulation across groups. |
| **`M > 256`** | **Triton Dequant + cuBLAS** | Coalesced `[G, N]` → native `FP16`/`BF16` dequantization followed by cuBLAS GEMM (unquantized `lm_head`). |
| **Model load** | **Triton AWQ Repacker** | Fused unpacking of AutoAWQ GEMM `[0, 2, 4, 6, 1, 3, 5, 7]` bit order and `zeros_adj` precomputation without large `[K, N]` intermediates. |

---

## Benchmark Results (`kv_cache_dtype="auto"`)

### Qwen2.5-1.5B-Instruct (256 output tokens, 1:1 unquantized `lm_head`)

![Qwen2.5-1.5B Throughput and Pareto Frontier](assets/benchmark_1_5b.png)

| Batch | BF16 (tok/s) | AWQ-Marlin (tok/s) | CuTeDSL+Triton AWQ (tok/s) | vs BF16 | vs Marlin |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 148.9 | 329.2 | **384.6** | **2.58×** | **1.17×** |
| 4 | 536.4 | 1261.9 | **1283.8** | **2.39×** | **1.02×** |
| 8 | 1112.4 | 2498.3 | **2577.9** | **2.32×** | **1.03×** |
| 16 | 2142.0 | 4693.5 | **4762.9** | **2.22×** | **1.01×** |
| 32 | 3868.8 | 8221.0 | 8055.4 | 2.08× | 0.98× |
| 64 | 6935.6 | 11713.5 | 9946.5 | 1.43× | 0.85× |
| 128 | 12546.6 | 15009.1 | 13050.4 | 1.04× | 0.87× |
| 256 | 15878.4 | 16717.3 | 14556.3 | 0.92× | 0.87× |
| 384 | 16175.4 | 17287.1 | 14483.6 | 0.90× | 0.84× |
| 512 | 16136.5 | 17881.4 | 15009.0 | 0.93× | 0.84× |

### Qwen2.5-7B-Instruct-AWQ (256 output tokens)

![Qwen2.5-7B Throughput and Relative Ratio vs Marlin](assets/benchmark_7b_and_ratio.png)

| Batch | AWQ-Marlin (tok/s) | CuTeDSL+Triton AWQ (tok/s) | vs Marlin |
| :---: | :---: | :---: | :---: |
| 1 | 113.7 | **121.7** | **1.07×** |
| 4 | 446.0 | 345.5 | 0.77× |
| 8 | 872.8 | 677.3 | 0.78× |
| 16 | 1658.6 | 1298.3 | 0.78× |
| 32 | 2966.9 | 2267.1 | 0.76× |
| 64 | 3807.3 | 3032.9 | 0.80× |
| 128 | 4413.4 | 3381.9 | 0.77× |
| 256 | 4213.6 | 3203.7 | 0.76× |

---

## Quality Evaluation & Ablations (`lm-eval`)

![Quality Parity and Quantization Ablation](assets/quality_ablation.png)

| Model & Backend | KV dtype | WikiText-2 PPL ↓ | GSM8K 5-shot (strict / flex) ↑ | ARC-C `acc_norm` ↑ |
| :--- | :---: | :---: | :---: | :---: |
| `1.5B` BF16 Baseline | `auto` | 13.47 | 53.3% / 59.1% | — |
| `1.5B` RTN (`cutedsl_w4a16`, 4-bit `lm_head`) | `auto` | 16.22 | 41.8% / 36.9% | — |
| `1.5B` AWQ (`cutedsl_awq`, cast `fp16→bf16`) | `auto` | 14.64 | 49.2% / 50.3% | — |
| `1.5B` AWQ (`cutedsl_awq`, native `fp16`) | `auto` | **14.62** | **49.0%** / 49.7% | — |
| `1.5B` AWQ (`awq_marlin`, official vLLM) | `auto` | **14.62** | 48.8% / 49.7% | — |
| `1.5B` AWQ (`cutedsl_awq`, **uncalibrated FP8**) | `fp8` | **73.36** | **0.8%** / 1.4% | — |
| `7B` AWQ (`cutedsl_awq`, native `fp16`) | `auto` | **10.58** | 75.9% / **80.7%** | **54.4%** |
| `7B` AWQ (`awq_marlin`, official vLLM) | `auto` | 10.60 | **76.1%** / 80.4% | 54.3% |

### Key Ablation Findings
1. **Uncalibrated FP8 KV cache breaks Qwen2.5-1.5B:** without calibrated `k_scale`/`v_scale`, activation outliers overflow FP8 E4M3 (`±448`), collapsing GSM8K from **`49.0%` → `0.8%`** (`PPL 14.62 → 73.36`). All production benchmarks therefore use lossless `kv_cache_dtype="auto"`.
2. **Naive RTN vs calibrated AWQ:** RTN yielded `~11.1–11.8%` relative weight error on `down_proj` outliers (`PPL 16.22`, GSM8K `41.8%`), while calibrated AWQ recovered parity with Marlin (`14.62`, `49.0%`).
3. **Preserving native `FP16` scales:** avoiding `float16 → bfloat16` casting removed 100+ vLLM dtype warnings and preserved the 10-bit scale mantissa (`PPL 14.64 → 14.62`, matching Marlin).
4. **Speculative decoding on `7B`:** draft `Qwen2.5-0.5B-Instruct` is rejected by vLLM due to `vocab_size` mismatch (`152064` vs `151936`); model-free `ngram` (`k=5`) stayed below baseline on general text (`85.5` vs `122.9 tok/s`) due to verification overhead at `M=6`.

---

## Reproducing

```bash
# Install editable vLLM plugin (entry point registered automatically per worker)
pip install -e . --no-build-isolation

# Correctness & AWQ repack parity tests
pytest -q tests/test_w4a16.py

# Throughput benchmarks (1.5B and 7B, lossless kv=auto)
python benchmark/bench_vllm_compare.py --backend cutedsl_awq_fp16 --kv-dtype auto
python benchmark/bench_vllm_7b.py --backend cutedsl_awq_fp16

# Quality evaluation via lm-eval
python benchmark/run_lm_eval.py --preset cutedsl_awq_fp16_7b --tasks wikitext,gsm8k,arc_challenge --kv-dtype auto

# Regenerate plots from results/*.json
python benchmark/generate_plots.py
```

## Engineering Notes & Known Limitations
- Built and tuned for single-GPU consumer Ada Lovelace (SM 8.9, 66 SMs); `SPLIT_K` wave targets would benefit from querying `sm_count` dynamically on other GPUs.
- At `Batch = 4..256`, Triton TC GEMM still trails hand-tuned PTX `AWQ-Marlin` (`0.76×–0.87×`) — bridging that gap requires software-pipelined async `cp.async` + warp-specialized PTX `mma.sync` kernels.
