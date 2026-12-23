import pytest
import torch
import torch.nn.functional as F

from cutedsl_ops.w4a16_gemv import (
    cutedsl_w4a16_linear_fast,
    dequantize_w4a16_g128_packed,
    quantize_w4a16_g128_packed,
)
from vllm_plugin.cutedsl_w4a16 import repack_awq_to_cutedsl

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Wymaga GPU CUDA")


def _awq_pack(t: torch.Tensor) -> torch.Tensor:
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    r, c = t.shape
    t8 = t.reshape(r, c // 8, 8)
    out = torch.zeros(r, c // 8, device=t.device, dtype=torch.int32)
    for slot, orig_idx in enumerate(order):
        out |= t8[:, :, orig_idx] << (slot * 4)
    return out


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "N,K,has_bias",
    [
        (2048, 1536, True),    # Qwen2.5-1.5B qkv_proj
        (1536, 8960, False),   # Qwen2.5-1.5B down_proj (4wpr / SPLIT_K)
        (4608, 3584, True),    # Qwen2.5-7B qkv_proj
        (3584, 18944, False),  # Qwen2.5-7B down_proj
        (37888, 3584, False),  # Qwen2.5-7B gate_up_proj
    ],
)
@pytest.mark.parametrize("M", [1, 2, 3, 4, 16, 48, 64, 128, 300])
def test_w4a16_linear_parity(dtype, N, K, has_bias, M):
    torch.manual_seed(42)
    w = torch.randn(N, K, device="cuda", dtype=dtype) * 0.02
    bias = torch.randn(N, device="cuda", dtype=dtype) * 0.02 if has_bias else None
    wq, st, zat = quantize_w4a16_g128_packed(w)
    w_deq = dequantize_w4a16_g128_packed(wq, st, zat, out_dtype=dtype)

    x = torch.randn(M, K, device="cuda", dtype=dtype)
    x[:, :4] *= 25.0  # symulacja outlierów aktywacji Qwen2.5
    y = cutedsl_w4a16_linear_fast(x, wq, st, zat, bias)
    ref = F.linear(x, w_deq, bias)

    assert y.shape == (M, N)
    assert y.dtype == dtype
    assert torch.isfinite(y).all()
    cos = F.cosine_similarity(y.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.9997, f"Niska zgodność dla {dtype} ({N}x{K}) M={M}: cos={cos:.6f}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("M", [1, 3, 16, 64, 300])
def test_awq_triton_repack_parity(dtype, M):
    torch.manual_seed(7)
    K, N = 3584, 4608
    G = K // 128
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int32)
    qz = torch.randint(0, 16, (G, N), device="cuda", dtype=torch.int32)
    sc = (torch.rand(G, N, device="cuda", dtype=torch.float32) * 0.04 + 0.005).to(torch.float16)

    wq, st, zat = repack_awq_to_cutedsl(_awq_pack(q), _awq_pack(qz), sc)
    w_ref = (
        (q.float() - qz.float().repeat_interleave(128, dim=0))
        * sc.float().repeat_interleave(128, dim=0)
    ).t().to(dtype)

    x = torch.randn(M, K, device="cuda", dtype=dtype)
    y = cutedsl_w4a16_linear_fast(x, wq, st, zat)
    ref = F.linear(x, w_ref)

    cos = F.cosine_similarity(y.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.9998, f"AWQ repack rozjazd dla {dtype} M={M}: cos={cos:.6f}"


def test_zero_batch_edge_case():
    w = torch.randn(256, 256, device="cuda", dtype=torch.float16) * 0.02
    wq, st, zat = quantize_w4a16_g128_packed(w)
    x = torch.empty((0, 256), device="cuda", dtype=torch.float16)
    y = cutedsl_w4a16_linear_fast(x, wq, st, zat)
    assert y.shape == (0, 256) and y.dtype == torch.float16


# =====================================================================
# Testy zunifikowanego backendu 1-kopiowego NT2 (PTX lop3.b32 + Prefill)
# =====================================================================
@pytest.mark.parametrize("N,K", [(2048, 1536), (1536, 8960), (4608, 3584)])
@pytest.mark.parametrize("M", [1, 4, 16, 17, 64, 256, 512])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("has_bias", [False, True])
def test_nt2_repack_and_linear_parity(N, K, M, dtype, has_bias):
    from cutedsl_ops.w4a16_nt2 import repack_awq_to_nt2, w4a16_nt2_linear

    torch.manual_seed(42)
    G = K // 128
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int32)
    qz = torch.randint(0, 16, (G, N), device="cuda", dtype=torch.int32)
    sc = (torch.rand(G, N, device="cuda", dtype=torch.float32) * 0.03 + 0.005).to(torch.float16)
    bias = torch.randn(N, device="cuda", dtype=dtype) * 0.02 if has_bias else None

    order = [0, 2, 4, 6, 1, 3, 5, 7]
    def _pack_awq(t):
        r, c = t.shape
        t8 = t.reshape(r, c // 8, 8)
        out = torch.zeros(r, c // 8, device=t.device, dtype=torch.int32)
        for slot, idx in enumerate(order):
            out |= t8[:, :, idx] << (slot * 4)
        return out

    w_nt2, st, zat = repack_awq_to_nt2(_pack_awq(q), _pack_awq(qz), sc)
    x = torch.randn(M, K, device="cuda", dtype=dtype) * 0.5
    y = w4a16_nt2_linear(x, w_nt2, st, zat, bias)

    w_ref = ((q.reshape(G, 128, N).float() - qz[:, None, :].float()) * sc[:, None, :].float()).reshape(K, N)
    y_ref = torch.nn.functional.linear(x.float(), w_ref.t(), bias.float() if bias is not None else None)

    cos = torch.nn.functional.cosine_similarity(y.float().flatten(), y_ref.flatten(), dim=0).item()
    assert y.dtype == dtype and y.shape == (M, N)
    assert cos > 0.9995, f"NT2 parity fail N={N} K={K} M={M} dtype={dtype}: cos={cos}"


@pytest.mark.parametrize("N,K", [(17920, 1536), (37888, 3584), (1408, 1536)])
@pytest.mark.parametrize("M", [1, 5, 9, 17, 64, 65, 513])
def test_nt2_fused_swiglu_accuracy(M, N, K):
    import torch.nn.functional as F
    from cutedsl_ops.w4a16_nt2 import repack_awq_to_nt2, w4a16_nt2_fused_swiglu

    torch.manual_seed(42)
    inter, G = N // 2, K // 128
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int32)
    qz = torch.randint(0, 16, (G, N), device="cuda", dtype=torch.int32)
    sc = (torch.rand(G, N, device="cuda", dtype=torch.float32) * 0.03 + 0.005).to(torch.float16)

    order = [0, 2, 4, 6, 1, 3, 5, 7]
    def _pack(t):
        r, c = t.shape
        t8 = t.reshape(r, c // 8, 8)
        out = torch.zeros(r, c // 8, device=t.device, dtype=torch.int32)
        for slot, idx in enumerate(order):
            out |= (t8[:, :, idx] & 0xF) << (slot * 4)
        return out

    w_nt2, st, zat = repack_awq_to_nt2(_pack(q), _pack(qz), sc)
    w_ref = ((q.reshape(G, 128, N).float() - qz[:, None, :].float()) * sc[:, None, :].float()).reshape(K, N)
    x = (torch.randn(M, K, device="cuda", dtype=torch.float32) / (K ** 0.5)).to(torch.float16)
    yl = x.float() @ w_ref
    y_ref = (F.silu(yl[:, :inter]) * yl[:, inter:]).to(torch.float16)
    y_got = w4a16_nt2_fused_swiglu(x, w_nt2, st, zat)
    torch.testing.assert_close(y_got, y_ref, rtol=1e-3, atol=1e-3)
