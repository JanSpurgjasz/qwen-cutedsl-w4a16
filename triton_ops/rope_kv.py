import torch
import triton
import triton.language as tl


@triton.jit
def _fused_rope_kv_cache_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    cos_ptr,
    sin_ptr,
    cache_pos_ptr,
    q_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    stride_qb, stride_qs, stride_qh,
    stride_kb, stride_ks, stride_kh,
    stride_vb, stride_vs, stride_vh,
    stride_cs_b, stride_cs_s,
    stride_qob, stride_qoh, stride_qos,
    stride_kcb, stride_kch, stride_kcs,
    stride_vcb, stride_vch, stride_vcs,
    H_kv,
    HALF_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    s = tl.program_id(0)
    b = tl.program_id(1)
    h = tl.program_id(2)

    d = tl.arange(0, BLOCK_D)
    mask = d < HALF_DIM

    cs_off = b * stride_cs_b + s * stride_cs_s
    c1 = tl.load(cos_ptr + cs_off + d, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + cs_off + d, mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cos_ptr + cs_off + d + HALF_DIM, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(sin_ptr + cs_off + d + HALF_DIM, mask=mask, other=0.0).to(tl.float32)

    # Q: RoPE (rotate_half) + zapis w układzie SDPA [B, H_q, S, D]
    q_in_off = b * stride_qb + s * stride_qs + h * stride_qh
    q1 = tl.load(q_ptr + q_in_off + d, mask=mask, other=0.0).to(tl.float32)
    q2 = tl.load(q_ptr + q_in_off + d + HALF_DIM, mask=mask, other=0.0).to(tl.float32)

    q_out_off = b * stride_qob + h * stride_qoh + s * stride_qos
    q_dtype = q_out_ptr.dtype.element_ty
    tl.store(q_out_ptr + q_out_off + d, (q1 * c1 - q2 * s1).to(q_dtype), mask=mask)
    tl.store(q_out_ptr + q_out_off + d + HALF_DIM, (q2 * c2 + q1 * s2).to(q_dtype), mask=mask)

    # K i V (GQA: tylko dla głów 0 .. H_kv - 1) -> zapis in-place do StaticCache
    if h < H_kv:
        pos = tl.load(cache_pos_ptr + s).to(tl.int64)

        k_in_off = b * stride_kb + s * stride_ks + h * stride_kh
        k1 = tl.load(k_ptr + k_in_off + d, mask=mask, other=0.0).to(tl.float32)
        k2 = tl.load(k_ptr + k_in_off + d + HALF_DIM, mask=mask, other=0.0).to(tl.float32)

        kc_off = b * stride_kcb + h * stride_kch + pos * stride_kcs
        k_dtype = k_cache_ptr.dtype.element_ty
        tl.store(k_cache_ptr + kc_off + d, (k1 * c1 - k2 * s1).to(k_dtype), mask=mask)
        tl.store(k_cache_ptr + kc_off + d + HALF_DIM, (k2 * c2 + k1 * s2).to(k_dtype), mask=mask)

        v_in_off = b * stride_vb + s * stride_vs + h * stride_vh
        vc_off = b * stride_vcb + h * stride_vch + pos * stride_vcs
        v1 = tl.load(v_ptr + v_in_off + d, mask=mask, other=0.0)
        v2 = tl.load(v_ptr + v_in_off + d + HALF_DIM, mask=mask, other=0.0)
        tl.store(v_cache_ptr + vc_off + d, v1, mask=mask)
        tl.store(v_cache_ptr + vc_off + d + HALF_DIM, v2, mask=mask)


def triton_fused_rope_kv_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cache_position: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> torch.Tensor:
    B, S, H_q, D = q.shape
    H_kv = k.shape[2]
    half_dim = D // 2
    q_out = torch.empty((B, H_q, S, D), device=q.device, dtype=q.dtype)

    stride_cs_b = cos.stride(0) if cos.shape[0] > 1 else 0
    BLOCK_D = triton.next_power_of_2(half_dim)

    _fused_rope_kv_cache_kernel[(S, B, H_q)](
        q, k, v, cos, sin, cache_position, q_out, k_cache, v_cache,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        stride_cs_b, cos.stride(1),
        q_out.stride(0), q_out.stride(1), q_out.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        H_kv,
        HALF_DIM=half_dim,
        BLOCK_D=BLOCK_D,
        num_warps=2 if BLOCK_D <= 64 else 4,
    )
    return q_out