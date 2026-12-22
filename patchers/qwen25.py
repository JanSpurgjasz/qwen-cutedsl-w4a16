import inspect
import math
import types
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from packaging import version
from transformers.cache_utils import Cache, StaticCache

from triton_ops.rmsnorm import triton_rms_norm, triton_fused_add_rms_norm
from triton_ops.swiglu import triton_fused_swiglu
from triton_ops.rope_kv import triton_fused_rope_kv_cache
from triton_ops.gqa_decode import triton_gqa_decode_attn, triton_gqa_verify_attn
from cutedsl_ops.w8a16_gemv import cutedsl_w8a16_gemv
from cutedsl_ops.w4a16_gemv import (
    GROUP_SIZE as W4_GROUP_SIZE,
    cutedsl_w4a16_gemv,
    cutedsl_w4a16_small_m,
    quantize_w4a16_group128,
    dequantize_w4a16_group128,
)

_DECODER_RETURNS_TENSOR = version.parse(
    transformers.__version__) >= version.parse("4.54.0")
_CACHE_UPDATE_USES_KWARGS = "kwargs" in inspect.signature(
    Cache.update).parameters


class CuTeW8A16Linear(nn.Module):
    """Warstwa liniowa INT8 weight-only: CuTe DSL GEMV dla M=1, cuBLAS dla prefillu (M>1)."""

    def __init__(self, weight_bf16: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        w_fp32 = weight_bf16.detach().float()
        scales = (w_fp32.abs().amax(dim=1).clamp(
            min=1e-8) / 127.0).contiguous()
        w_int8 = torch.round(w_fp32 / scales.unsqueeze(1)
                             ).clamp(-127, 127).to(torch.int8).contiguous()

        self.register_buffer("w_q", w_int8)
        self.register_buffer("scales", scales)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(
                torch.bfloat16).contiguous())
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "CuTeW8A16Linear":
        return cls(linear.weight, linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        M = x_2d.shape[0]
        if M == 1:
            out = cutedsl_w4a16_gemv(
                x_2d, self.w_q, self.scales, self.zeros, self.bias
            )
            return out.view(*orig_shape[:-1], self.w_q.shape[0])
        if M <= 8:
            out = cutedsl_w4a16_small_m(
                x_2d, self.w_q, self.scales, self.zeros, self.bias
            )
            return out.view(*orig_shape[:-1], self.w_q.shape[0])
        w_deq = dequantize_w4a16_group128(
            self.w_q, self.scales, self.zeros
        ).to(x.dtype)
        return F.linear(x, w_deq, self.bias)


class CuTeW4A16Linear(nn.Module):
    """Warstwa liniowa asymetryczna INT4 (group_size=128): CuTe DSL GEMV dla M=1, cuBLAS dla M>1."""

    def __init__(self, weight_bf16: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        w_packed, scales, zeros = quantize_w4a16_group128(weight_bf16.detach())
        self.register_buffer("w_q", w_packed)
        self.register_buffer("scales", scales)
        self.register_buffer("zeros", zeros)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(
                torch.bfloat16).contiguous())
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "CuTeW4A16Linear":
        return cls(linear.weight, linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        M = x_2d.shape[0]
        if M == 1:
            out = cutedsl_w4a16_gemv(
                x_2d, self.w_q, self.scales, self.zeros, self.bias
            )
            return out.view(*orig_shape[:-1], self.w_q.shape[0])
        if M <= 8:
            out = cutedsl_w4a16_small_m(
                x_2d, self.w_q, self.scales, self.zeros, self.bias
            )
            return out.view(*orig_shape[:-1], self.w_q.shape[0])
        w_deq = dequantize_w4a16_group128(
            self.w_q, self.scales, self.zeros
        ).to(x.dtype)
        return F.linear(x, w_deq, self.bias)


def _make_linear(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    quant_mode: str,
) -> nn.Module:
    if quant_mode == "w4a16" and weight.shape[1] % W4_GROUP_SIZE == 0:
        return CuTeW4A16Linear(weight, bias)
    if quant_mode in ("w8a16", "w4a16"):
        return CuTeW8A16Linear(weight, bias)

    linear = nn.Linear(
        weight.shape[1], weight.shape[0], bias=(bias is not None),
        device=weight.device, dtype=weight.dtype,
    )
    with torch.no_grad():
        linear.weight.copy_(weight)
        if bias is not None:
            linear.bias.copy_(bias)
    return linear


def _quantize_existing_linear(linear: nn.Linear, quant_mode: str) -> nn.Module:
    if quant_mode == "none":
        return linear
    return _make_linear(
        linear.weight.detach(),
        linear.bias.detach() if linear.bias is not None else None,
        quant_mode,
    )


def _make_fused_linear(linears: list[nn.Linear], quant_mode: str) -> nn.Module:
    weight = torch.cat([m.weight.detach()
                       for m in linears], dim=0).contiguous()
    has_bias = any(m.bias is not None for m in linears)
    if has_bias:
        biases = [
            m.bias.detach() if m.bias is not None
            else torch.zeros(m.out_features, device=weight.device, dtype=weight.dtype)
            for m in linears
        ]
        bias = torch.cat(biases, dim=0).contiguous()
    else:
        bias = None
    return _make_linear(weight, bias, quant_mode)


class HybridQwen2RMSNorm(nn.Module):
    def __init__(self, orig_norm: nn.Module):
        super().__init__()
        self.weight = orig_norm.weight
        self.variance_epsilon = orig_norm.variance_epsilon

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return triton_rms_norm(hidden_states, self.weight, self.variance_epsilon)


class HybridQwen2MLP(nn.Module):
    def __init__(self, orig_mlp: nn.Module, quant_mode: str = "w4a16"):
        super().__init__()
        self.gate_up_proj = _make_fused_linear(
            [orig_mlp.gate_proj, orig_mlp.up_proj], quant_mode)
        self.down_proj = _quantize_existing_linear(
            orig_mlp.down_proj, quant_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(x)
        act = triton_fused_swiglu(gate_up)
        return self.down_proj(act)


def _get_static_kv_buffers(past_kv, layer_idx: int):
    if past_kv is None or not isinstance(past_kv, StaticCache):
        return None, None, None
    # transformers 4.x
    if hasattr(past_kv, "key_cache") and len(past_kv.key_cache) > layer_idx:
        k_buf, v_buf = past_kv.key_cache[layer_idx], past_kv.value_cache[layer_idx]
        if k_buf is not None and k_buf.numel() > 0:
            return k_buf, v_buf, None
    # transformers 5.x (standardowy StaticLayer z cumulative_length)
    if hasattr(past_kv, "layers") and len(past_kv.layers) > layer_idx:
        layer_cache = past_kv.layers[layer_idx]
        if (
            getattr(layer_cache, "is_initialized", False)
            and hasattr(layer_cache, "cumulative_length")
            and not hasattr(layer_cache, "cumulative_length_int")
        ):
            k_buf = getattr(layer_cache, "keys", None)
            v_buf = getattr(layer_cache, "values", None)
            if k_buf is not None and v_buf is not None and k_buf.numel() > 0:
                return k_buf, v_buf, layer_cache
    return None, None, None


class HybridQwen2Attention(nn.Module):
    def __init__(self, orig_attn: nn.Module, config, quant_mode: str = "w4a16"):
        super().__init__()
        self.config = config
        self.layer_idx = orig_attn.layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(orig_attn, "head_dim",
                                config.hidden_size // self.num_heads)
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.scaling = 1.0 / math.sqrt(self.head_dim)

        self.qkv_proj = _make_fused_linear(
            [orig_attn.q_proj, orig_attn.k_proj, orig_attn.v_proj], quant_mode
        )
        self.o_proj = _quantize_existing_linear(orig_attn.o_proj, quant_mode)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        past_key_value=None,
        past_key_values=None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ):
        kv_cache = (
            cache
            if cache is not None
            else (past_key_values if past_key_values is not None else past_key_value)
        )
        cache_pos = cache_position if cache_position is not None else kwargs.get(
            "cache_position")
        if cache_pos is None and position_ids is not None:
            cache_pos = position_ids[0]

        B, S, _ = hidden_states.shape
        qkv = self.qkv_proj(hidden_states)
        q, k, v = torch.split(
            qkv, [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)

        q = q.unflatten(-1, (self.num_heads, self.head_dim))
        k = k.unflatten(-1, (self.num_kv_heads, self.head_dim))
        v = v.unflatten(-1, (self.num_kv_heads, self.head_dim))

        cos, sin = position_embeddings
        k_cache, v_cache, layer_cache = _get_static_kv_buffers(
            kv_cache, self.layer_idx)

        if k_cache is not None and (layer_cache is not None or cache_pos is not None):
            # 1) Najszybsza ścieżka: batch=1, S=1 (Twój dotychczasowy Triton Fused RoPE + KV)
            if B == 1 and S == 1:
                if layer_cache is not None and cache_pos is None:
                    cache_pos = layer_cache.cumulative_length.add_(1)
                q_states = triton_fused_rope_kv_cache(
                    q, k, v, cos, sin, cache_pos, k_cache, v_cache
                )
                attn_out = triton_gqa_decode_attn(
                    q_states, k_cache, v_cache, cache_pos, scale=self.scaling
                )
                return self.o_proj(attn_out), None

            # 2) Batched decode (B > 1, S == 1) lub Speculative Verify (B == 1, S <= 16)
            if cache_pos is not None and ((B > 1 and S == 1) or (B == 1 and S <= 16)):
                from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
                q_states = q.transpose(1, 2)
                k_states = k.transpose(1, 2)
                v_states = v.transpose(1, 2)
                q_states, k_states = apply_rotary_pos_emb(
                    q_states, k_states, cos, sin)

                pos_idx = cache_pos.reshape(-1)
                k_cache.index_copy_(2, pos_idx, k_states)
                v_cache.index_copy_(2, pos_idx, v_states)

                if S == 1:
                    attn_out = triton_gqa_decode_attn(
                        q_states, k_cache, v_cache, pos_idx, scale=self.scaling
                    )
                else:
                    attn_out = triton_gqa_verify_attn(
                        q_states, k_cache, v_cache, pos_idx, scale=self.scaling
                    )
                return self.o_proj(attn_out), None

        # Inicjalizacja StaticCache na prefillu lub fallback dla DynamicCache
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        q_states = q.transpose(1, 2)
        k_states = k.transpose(1, 2)
        v_states = v.transpose(1, 2)
        q_states, k_states = apply_rotary_pos_emb(
            q_states, k_states, cos, sin)

        if kv_cache is not None:
            update_kwargs = dict(kwargs)
            update_kwargs["sin"] = sin
            update_kwargs["cos"] = cos
            if cache_pos is not None:
                update_kwargs["cache_position"] = cache_pos
            if _CACHE_UPDATE_USES_KWARGS:
                k_states, v_states = kv_cache.update(
                    k_states, v_states, self.layer_idx, kwargs=update_kwargs
                )
            else:
                k_states, v_states = kv_cache.update(
                    k_states, v_states, self.layer_idx, update_kwargs
                )

        is_causal = False if attention_mask is not None else (S > 1)
        attn_out = F.scaled_dot_product_attention(
            q_states,
            k_states,
            v_states,
            attn_mask=attention_mask,
            scale=self.scaling,
            is_causal=is_causal,
            enable_gqa=(self.num_heads != self.num_kv_heads),
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, S, self.q_dim)
        return self.o_proj(attn_out), None


def _patched_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    past_key_value=None,
    past_key_values=None,
    output_attentions: bool | None = False,
    use_cache: bool | None = False,
    cache_position: torch.LongTensor | None = None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **kwargs,
):
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)

    attn_out, attn_weights = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        past_key_value=past_key_value,
        past_key_values=past_key_values,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        **kwargs,
    )

    hidden_states, residual = triton_fused_add_rms_norm(
        attn_out,
        residual,
        self.post_attention_layernorm.weight,
        self.post_attention_layernorm.variance_epsilon,
    )

    mlp_out = self.mlp(hidden_states)
    hidden_states = residual + mlp_out

    if _DECODER_RETURNS_TENSOR and not output_attentions:
        return hidden_states

    outputs = (hidden_states,)
    if output_attentions:
        outputs += (attn_weights,)
    return outputs


def patch_qwen25_hybrid(
    model: nn.Module,
    quantize_w8a16: bool = True,
    quantize_lm_head: bool = True,
    quant_mode: str = "w4a16",
    lm_head_quant_mode="w4a16",
) -> nn.Module:
    """
    Podmienia moduły Qwen 2.5 na wersję hybrydową:
    Triton (norm/swiglu/rope/gqa_decode) + CuTe DSL (W4A16/W8A16 GEMV).
    """
    core = model.model if hasattr(model, "model") else model
    config = model.config

    layer_mode = "none" if not quantize_w8a16 else quant_mode
    head_mode = "none" if (
        not quantize_w8a16 or not quantize_lm_head) else lm_head_quant_mode

    for layer in core.layers:
        layer.input_layernorm = HybridQwen2RMSNorm(layer.input_layernorm)
        layer.post_attention_layernorm = HybridQwen2RMSNorm(
            layer.post_attention_layernorm)
        layer.self_attn = HybridQwen2Attention(
            layer.self_attn, config, quant_mode=layer_mode)
        layer.mlp = HybridQwen2MLP(layer.mlp, quant_mode=layer_mode)
        layer.forward = types.MethodType(_patched_decoder_layer_forward, layer)

    core.norm = HybridQwen2RMSNorm(core.norm)

    if (
        head_mode != "none"
        and hasattr(model, "lm_head")
        and isinstance(model.lm_head, nn.Linear)
    ):
        model.lm_head = _quantize_existing_linear(model.lm_head, head_mode)

    torch.cuda.empty_cache()
    return model
