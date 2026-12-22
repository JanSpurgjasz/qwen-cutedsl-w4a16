import torch
import cutedsl_ops.w4a16_gemv as gemv_mod
from cutedsl_ops.w4a16_gemv import quantize_w4a16_group128
from cutedsl_ops.w4a16_tc_gemm import triton_w4a16_tc_gemm

# Automatyczne wykrycie funkcji GEMV z Twojego modułu
gemv_fn = (
    getattr(gemv_mod, "cutedsl_w4a16_gemv", None)
    or getattr(gemv_mod, "w4a16_gemv", None)
    or getattr(gemv_mod, "cutedsl_w4a16_linear", None)
)

torch.manual_seed(0)
shapes = [
    ("down_proj", 1536, 8960),   # małe N, duże K -> SPLIT_K=4
    ("gate_up", 17920, 1536),    # duże N -> SPLIT_K=1
]

# 1. Przygotowanie danych i rozgrzewka (poza oknem Nsight Compute)
cases = []
for name, N, K in shapes:
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    b = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.02
    wq, sc, zr = quantize_w4a16_group128(w)
    sc_t = sc.t().contiguous()
    zr_t = zr.t().contiguous()
    x1 = torch.randn(1, K, device="cuda", dtype=torch.bfloat16)
    x16 = torch.randn(16, K, device="cuda", dtype=torch.bfloat16)

    # Warmup JIT (Triton + CuTe DSL)
    _ = triton_w4a16_tc_gemm(x16, wq, sc, zr, b, scales_t=sc_t, zeros_t=zr_t)
    if gemv_fn is not None:
        try:
            _ = gemv_fn(x1, wq, sc, zr, b)
        except TypeError:
            _ = gemv_fn(x1.squeeze(0), wq, sc, zr, b)
    cases.append((name, wq, sc, zr, sc_t, zr_t, b, x1, x16))

torch.cuda.synchronize()

# 2. Okno profilowane przez ncu (--profile-from-start off)
torch.cuda.cudart().cudaProfilerStart()

for name, wq, sc, zr, sc_t, zr_t, b, x1, x16 in cases:
    if gemv_fn is not None:
        torch.cuda.nvtx.range_push(f"gemv_M1_{name}")
        try:
            _ = gemv_fn(x1, wq, sc, zr, b)
        except TypeError:
            _ = gemv_fn(x1.squeeze(0), wq, sc, zr, b)
        torch.cuda.nvtx.range_pop()

    torch.cuda.nvtx.range_push(f"tc_gemm_M16_{name}")
    _ = triton_w4a16_tc_gemm(x16, wq, sc, zr, b, scales_t=sc_t, zeros_t=zr_t)
    torch.cuda.nvtx.range_pop()

torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
print("Profiling zakończony. GEMV wykryte:", gemv_fn.__name__ if gemv_fn else "BRAK (sprawdź nazwę w w4a16_gemv.py)")
