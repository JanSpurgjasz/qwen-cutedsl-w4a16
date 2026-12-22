import torch
import torch.nn.functional as F

from triton_ops.rmsnorm import triton_rms_norm, triton_fused_add_rms_norm
from triton_ops.swiglu import triton_fused_swiglu
from triton_ops.rope_kv import triton_fused_rope_kv_cache
from cutedsl_ops.w8a16_gemv import cutedsl_w8a16_gemv


def _rotate_half_ref(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def test_rmsnorm():
    torch.manual_seed(0)
    x = torch.randn(2, 16, 3584, device="cuda", dtype=torch.bfloat16)
    res = torch.randn_like(x)
    w = torch.randn(3584, device="cuda", dtype=torch.bfloat16)
    eps = 1e-6

    # Standalone
    ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1,
           keepdim=True) + eps)).to(torch.bfloat16) * w
    out = triton_rms_norm(x, w, eps)
    assert torch.allclose(
        out, ref, atol=2e-2, rtol=1e-2), f"RMSNorm max diff: {(out - ref).abs().max()}"

    # Fused Add + RMSNorm
    res_ref = (x.float() + res.float()).to(torch.bfloat16)
    out_ref = (res_ref.float() * torch.rsqrt(res_ref.float().pow(2).mean(-1,
               keepdim=True) + eps)).to(torch.bfloat16) * w

    res_in = res.clone()
    out_fused, res_fused = triton_fused_add_rms_norm(x, res_in, w, eps)
    assert torch.allclose(res_fused, res_ref, atol=2e-2, rtol=1e-2)
    assert torch.allclose(out_fused, out_ref, atol=2e-2, rtol=1e-2)
    print("[OK] Triton RMSNorm + Fused Add RMSNorm")


def test_swiglu():
    torch.manual_seed(1)
    gate_up = torch.randn(1, 8, 2 * 18944, device="cuda", dtype=torch.bfloat16)
    g, u = gate_up.chunk(2, dim=-1)
    ref = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
    out = triton_fused_swiglu(gate_up)
    assert torch.allclose(
        out, ref, atol=2e-2, rtol=1e-2), f"SwiGLU max diff: {(out - ref).abs().max()}"
    print("[OK] Triton Fused SwiGLU")


def test_rope_kv_cache():
    torch.manual_seed(2)
    B, S, H_q, H_kv, D, MAX_S = 1, 5, 28, 4, 128, 64
    q_dim, kv_dim = H_q * D, H_kv * D

    # Symulacja nieciągłych widoków po qkv_proj -> torch.split -> unflatten
    qkv = torch.randn(B, S, q_dim + 2 * kv_dim,
                      device="cuda", dtype=torch.bfloat16)
    q, k, v = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
    q = q.unflatten(-1, (H_q, D))
    k = k.unflatten(-1, (H_kv, D))
    v = v.unflatten(-1, (H_kv, D))

    cos = torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16)
    cache_pos = torch.arange(10, 10 + S, device="cuda", dtype=torch.int64)

    k_cache = torch.zeros(
        B, H_kv, MAX_S, D, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.zeros(
        B, H_kv, MAX_S, D, device="cuda", dtype=torch.bfloat16)

    q_out = triton_fused_rope_kv_cache(
        q, k, v, cos, sin, cache_pos, k_cache, v_cache)

    # Referencja
    q_t, k_t, v_t = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    c_u, s_u = cos.unsqueeze(1).float(), sin.unsqueeze(1).float()
    q_ref = (q_t.float() * c_u + _rotate_half_ref(q_t.float())
             * s_u).to(torch.bfloat16)
    k_ref = (k_t.float() * c_u + _rotate_half_ref(k_t.float())
             * s_u).to(torch.bfloat16)

    assert torch.allclose(q_out, q_ref, atol=2e-2, rtol=1e-2)
    assert torch.allclose(
        k_cache[:, :, 10: 10 + S, :], k_ref, atol=2e-2, rtol=1e-2)
    assert torch.allclose(
        v_cache[:, :, 10: 10 + S, :], v_t, atol=1e-3, rtol=1e-3)
    print("[OK] Triton Fused RoPE + Static KV-Cache (zero-copy split)")


def test_cutedsl_w8a16_gemv():
    torch.manual_seed(3)
    N, K = 4608, 3584  # np. połączone QKV w Qwen 2.5
    x = torch.randn(1, K, device="cuda", dtype=torch.bfloat16)
    w_bf16 = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    bias = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.1

    w_fp32 = w_bf16.float()
    scales = (w_fp32.abs().amax(dim=1).clamp(min=1e-8) / 127.0).contiguous()
    w_q = torch.round(w_fp32 / scales.unsqueeze(1)).clamp(-127,
                                                          127).to(torch.int8).contiguous()

    w_deq = w_q.float() * scales.unsqueeze(1)
    ref_no_bias = F.linear(x.float(), w_deq).to(torch.bfloat16)
    ref_bias = F.linear(x.float(), w_deq, bias.float()).to(torch.bfloat16)

    out_no_bias = cutedsl_w8a16_gemv(x, w_q, scales, bias=None)
    out_bias = cutedsl_w8a16_gemv(x, w_q, scales, bias=bias)

    assert torch.allclose(out_no_bias, ref_no_bias, atol=2e-2, rtol=1e-2), (
        f"W8A16 (no bias) max diff: {(out_no_bias - ref_no_bias).abs().max()}"
    )
    assert torch.allclose(out_bias, ref_bias, atol=2e-2, rtol=1e-2), (
        f"W8A16 (bias) max diff: {(out_bias - ref_bias).abs().max()}"
    )
    print("[OK] CuTe DSL SMEM-tiled W8A16 GEMV (z biasem i bez)")


if __name__ == "__main__":
    test_rmsnorm()
    test_swiglu()
    test_rope_kv_cache()
    test_cutedsl_w8a16_gemv()
    print("\nWszystkie testy numeryczne zaliczone!")
