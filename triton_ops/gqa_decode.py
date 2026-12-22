import math
import torch
import triton
import triton.language as tl


@triton.jit
def _gqa_decode_attn_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    POS_ptr,
    Out_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_od,
    stride_pos,
    sm_scale,
    KV_GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_b = tl.program_id(1)
    kv_h = pid_h // KV_GROUP_SIZE

    kv_len = (tl.load(POS_ptr + pid_b * stride_pos) + 1).to(tl.int32)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(Q_ptr + pid_b * stride_qb + pid_h * stride_qh + offs_d * stride_qd).to(tl.float32)
    k_base = K_ptr + pid_b * stride_kb + kv_h * stride_kh
    v_base = V_ptr + pid_b * stride_vb + kv_h * stride_vh

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for start_n in range(0, kv_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < kv_len

        k = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)

        scores = tl.sum(k * q[None, :], axis=1) * sm_scale
        scores = tl.where(mask_n, scores, -float("inf"))

        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)

        l_i = l_i * alpha + tl.sum(p, axis=0)

        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)

        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    out = (acc / l_i).to(Out_ptr.dtype.element_ty)
    tl.store(Out_ptr + pid_b * stride_ob + pid_h * stride_oh + offs_d * stride_od, out)


def triton_gqa_decode_attn(
    q: torch.Tensor,          # [B, num_heads, 1, head_dim]
    k_cache: torch.Tensor,    # [B, num_kv_heads, max_cache_len, head_dim]
    v_cache: torch.Tensor,    # [B, num_kv_heads, max_cache_len, head_dim]
    cache_pos: torch.Tensor,  # [1] lub [B] int64
    scale: float | None = None,
) -> torch.Tensor:
    B, num_heads, S, head_dim = q.shape
    assert S == 1
    num_kv_heads = k_cache.shape[1]
    kv_group_size = num_heads // num_kv_heads
    sm_scale = (1.0 / math.sqrt(head_dim)) if scale is None else scale

    out = torch.empty((B, 1, num_heads * head_dim), device=q.device, dtype=q.dtype)
    pos_1d = cache_pos.reshape(-1)
    stride_pos = 0 if (pos_1d.numel() == 1 and B > 1) else 1

    _gqa_decode_attn_kernel[(num_heads, B)](
        q, k_cache, v_cache, pos_1d, out,
        q.stride(0), q.stride(1), q.stride(3),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        out.stride(0), head_dim, 1,
        stride_pos,
        sm_scale,
        KV_GROUP_SIZE=kv_group_size,
        HEAD_DIM=head_dim,
        BLOCK_N=64,
        num_warps=4,
    )
    return out


@triton.jit
def _gqa_verify_attn_kernel(
    Q_ptr,       # [1, num_heads, S, head_dim]
    K_ptr,       # [1, num_kv_heads, max_cache_len, head_dim]
    V_ptr,       # [1, num_kv_heads, max_cache_len, head_dim]
    POS_ptr,     # [S] int64 — dokładna pozycja w cache dla każdego z S tokenów
    Out_ptr,     # [1, S, num_heads * head_dim]
    stride_qh, stride_qs, stride_qd,
    stride_kh, stride_kn, stride_kd,
    stride_vh, stride_vn, stride_vd,
    stride_os, stride_oh, stride_od,
    sm_scale,
    KV_GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_s = tl.program_id(1)
    kv_h = pid_h // KV_GROUP_SIZE

    # Kauzalność wprost z POS_ptr: token s widzi 0 .. POS_ptr[s]
    kv_len = (tl.load(POS_ptr + pid_s) + 1).to(tl.int32)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(Q_ptr + pid_h * stride_qh + pid_s * stride_qs + offs_d * stride_qd).to(tl.float32)
    k_base = K_ptr + kv_h * stride_kh
    v_base = V_ptr + kv_h * stride_vh

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for start_n in range(0, kv_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < kv_len

        k = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)

        scores = tl.sum(k * q[None, :], axis=1) * sm_scale
        scores = tl.where(mask_n, scores, -float("inf"))

        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)

        l_i = l_i * alpha + tl.sum(p, axis=0)

        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)

        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    out = (acc / l_i).to(Out_ptr.dtype.element_ty)
    tl.store(Out_ptr + pid_s * stride_os + pid_h * stride_oh + offs_d * stride_od, out)


def triton_gqa_verify_attn(
    q: torch.Tensor,          # [1, num_heads, S, head_dim]
    k_cache: torch.Tensor,    # [1, num_kv_heads, max_cache_len, head_dim]
    v_cache: torch.Tensor,    # [1, num_kv_heads, max_cache_len, head_dim]
    cache_pos: torch.Tensor,  # [S] int64
    scale: float | None = None,
) -> torch.Tensor:
    B, num_heads, S, head_dim = q.shape
    assert B == 1
    num_kv_heads = k_cache.shape[1]
    kv_group_size = num_heads // num_kv_heads
    sm_scale = (1.0 / math.sqrt(head_dim)) if scale is None else scale

    out = torch.empty((1, S, num_heads * head_dim), device=q.device, dtype=q.dtype)
    pos_1d = cache_pos.reshape(-1)

    _gqa_verify_attn_kernel[(num_heads, S)](
        q, k_cache, v_cache, pos_1d, out,
        q.stride(1), q.stride(2), q.stride(3),
        k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        out.stride(1), head_dim, 1,
        sm_scale,
        KV_GROUP_SIZE=kv_group_size,
        HEAD_DIM=head_dim,
        BLOCK_N=64,
        num_warps=4,
    )
    return out