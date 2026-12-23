import os
import types
import torch
import torch.nn as nn
import triton
import triton.language as tl

from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)

from cutedsl_ops.w4a16_gemv import (
    GROUP_SIZE,
    _compile_w4a16_gemv,
    _compile_w4a16_small_m,
    cutedsl_w4a16_linear_fast,
    dequantize_w4a16_g128_packed,
    quantize_w4a16_g128_packed,
)
from cutedsl_ops.w4a16_tc_gemm import triton_w4a16_tc_gemm_fast
from cutedsl_ops.w4a16_nt2 import (
    precompile_nt2_kernels,
    repack_awq_to_nt2,
    w4a16_nt2_fused_swiglu,
    w4a16_nt2_linear,
)

_PRECOMPILED_DTYPES: set[bool] = set()


@triton.jit
def _repack_awq_qweight_kernel(
    QW_ptr,   # [K, N // 8] int32
    Out_ptr,  # [N, K // 2] uint8
    K,
    N_pack,
    BLOCK_KP: tl.constexpr,
    BLOCK_NP: tl.constexpr,
):
    pid_kp = tl.program_id(0)
    pid_np = tl.program_id(1)

    kp_offs = pid_kp * BLOCK_KP + tl.arange(0, BLOCK_KP)
    np_offs = pid_np * BLOCK_NP + tl.arange(0, BLOCK_NP)
    K_half = K // 2
    mask_kp = kp_offs < K_half
    mask_np = np_offs < N_pack
    mask = mask_kp[:, None] & mask_np[None, :]

    w_even = tl.load(QW_ptr + (2 * kp_offs[:, None]) * N_pack + np_offs[None, :], mask=mask, other=0)
    w_odd = tl.load(QW_ptr + (2 * kp_offs[:, None] + 1) * N_pack + np_offs[None, :], mask=mask, other=0)

    # AutoAWQ GEMM order [0, 2, 4, 6, 1, 3, 5, 7] -> przesunięcia [0, 16, 4, 20, 8, 24, 12, 28]
    c = tl.arange(0, 8)
    shifts = ((c // 2) * 4 + (c % 2) * 16).to(tl.int32)

    q_even = ((w_even[:, :, None] >> shifts[None, None, :]) & 0xF).to(tl.uint8)
    q_odd = ((w_odd[:, :, None] >> shifts[None, None, :]) & 0xF).to(tl.uint8)
    packed = tl.reshape(q_even | (q_odd << 4), (BLOCK_KP, BLOCK_NP * 8))
    packed_nk = tl.trans(packed)

    n_offs = pid_np * (BLOCK_NP * 8) + tl.arange(0, BLOCK_NP * 8)
    N = N_pack * 8
    out_mask = (n_offs[:, None] < N) & mask_kp[None, :]
    tl.store(Out_ptr + n_offs[:, None] * K_half + kp_offs[None, :], packed_nk, mask=out_mask)


@triton.jit
def _repack_awq_scales_zeros_kernel(
    QZ_ptr,   # [G, N // 8] int32
    SC_ptr,   # [G, N] fp16/bf16
    ST_ptr,   # [G, N] fp16
    ZAT_ptr,  # [G, N] fp16 (zeros_adj = -(qz + 16) * sc)
    N_pack,
    BLOCK_NP: tl.constexpr,
):
    pid_g = tl.program_id(0)
    pid_np = tl.program_id(1)
    np_offs = pid_np * BLOCK_NP + tl.arange(0, BLOCK_NP)
    mask_np = np_offs < N_pack

    qz_w = tl.load(QZ_ptr + pid_g * N_pack + np_offs, mask=mask_np, other=0)
    c = tl.arange(0, 8)
    shifts = ((c // 2) * 4 + (c % 2) * 16).to(tl.int32)
    qz = tl.reshape(((qz_w[:, None] >> shifts[None, :]) & 0xF).to(tl.float32), (BLOCK_NP * 8,))

    N = N_pack * 8
    n_offs = pid_np * (BLOCK_NP * 8) + tl.arange(0, BLOCK_NP * 8)
    mask_n = n_offs < N
    sc = tl.load(SC_ptr + pid_g * N + n_offs, mask=mask_n, other=0.0).to(tl.float32)
    z_adj = -(qz + 16.0) * sc

    tl.store(ST_ptr + pid_g * N + n_offs, sc.to(tl.float16), mask=mask_n)
    tl.store(ZAT_ptr + pid_g * N + n_offs, z_adj.to(tl.float16), mask=mask_n)


def repack_awq_to_cutedsl(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sfuzowana konwersja AutoAWQ GEMM -> 1-kopiowy format CuTeDSL/Triton:
    (w_q [N, K//2] uint8, scales_t [G, N] fp16, zeros_adj_t [G, N] fp16).
    """
    K, n_pack = qweight.shape
    G, z_pack = qzeros.shape
    N = n_pack * 8

    assert z_pack == n_pack, f"Niezgodne qzeros={qzeros.shape} vs qweight={qweight.shape}"
    assert scales.shape == (G, N), f"Niezgodne scales={scales.shape} vs ({G}, {N})"
    assert K % GROUP_SIZE == 0 and K // GROUP_SIZE == G, (
        f"Wymagane group_size={GROUP_SIZE}, otrzymano K={K}, G={G}"
    )

    qw_c = qweight.contiguous()
    qz_c = qzeros.contiguous()
    sc_c = scales.contiguous()

    w_packed = torch.empty((N, K // 2), device=qweight.device, dtype=torch.uint8)
    BLOCK_KP, BLOCK_NP = 32, 8
    _repack_awq_qweight_kernel[(triton.cdiv(K // 2, BLOCK_KP), triton.cdiv(n_pack, BLOCK_NP))](
        qw_c, w_packed, K, n_pack, BLOCK_KP=BLOCK_KP, BLOCK_NP=BLOCK_NP, num_warps=4,
    )

    scales_t = torch.empty((G, N), device=qweight.device, dtype=torch.float16)
    zeros_adj_t = torch.empty((G, N), device=qweight.device, dtype=torch.float16)
    SZ_NP = 32
    _repack_awq_scales_zeros_kernel[(G, triton.cdiv(n_pack, SZ_NP))](
        qz_c, sc_c, scales_t, zeros_adj_t, n_pack, BLOCK_NP=SZ_NP, num_warps=4,
    )
    return w_packed, scales_t, zeros_adj_t


def _precompile_kernels(device: torch.device, is_fp16: bool) -> None:
    if is_fp16 in _PRECOMPILED_DTYPES:
        return
    # 1. CuTe DSL GEMV + Small-M
    for hb in (False, True):
        _compile_w4a16_gemv(hb, is_fp16)
        for m in (2, 3, 4, 5, 6, 7, 8):
            _compile_w4a16_small_m(m, hb, is_fp16)

    # 2. Pre-warmup kernela Tritona (TC GEMM + dequant) poza przechwytywaniem CUDA Graphs
    act_dtype = torch.float16 if is_fp16 else torch.bfloat16
    for N, K, ms in (
        (2048, 1536, (4, 32, 64)),      # BLOCK_M=16,32,64; SPLIT_K=2,1
        (1536, 4096, (4, 32, 64)),      # K>=4096; SPLIT_K=6,3
        (4608, 128, (4, 32, 64)),       # N>4096; SPLIT_K=1
    ):
        wq = torch.zeros((N, K // 2), device=device, dtype=torch.uint8)
        st = torch.ones((K // GROUP_SIZE, N), device=device, dtype=torch.float16)
        zt = torch.zeros((K // GROUP_SIZE, N), device=device, dtype=torch.float16)
        b_t = torch.zeros((N,), device=device, dtype=act_dtype)
        for m in ms:
            x = torch.zeros((m, K), device=device, dtype=act_dtype)
            triton_w4a16_tc_gemm_fast(x, wq, st, zt, None, precomputed_zadj=True)
            if N <= 4096 and K < 4096:
                triton_w4a16_tc_gemm_fast(x, wq, st, zt, b_t, precomputed_zadj=True)
    # Dekwantyzacja prefill
    wq = torch.zeros((64, 64), device=device, dtype=torch.uint8)
    st = torch.ones((1, 64), device=device, dtype=torch.float16)
    zt = torch.zeros((1, 64), device=device, dtype=torch.float16)
    dequantize_w4a16_g128_packed(wq, st, zt, out_dtype=act_dtype)
    torch.cuda.synchronize(device)
    _PRECOMPILED_DTYPES.add(is_fp16)


class CuTeDSLW4A16LinearMethod(UnquantizedLinearMethod):
    """Ścieżka RTN: ładuje wagi FP16/BF16 i pakuje do 1-kopiowego INT4 (group_size=128)."""

    def tie_weights(self, layer: nn.Module, embed_tokens: nn.Module) -> nn.Module:
        layer.weight = embed_tokens.weight
        return layer

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        w = layer.weight.data
        _precompile_kernels(w.device, is_fp16=(w.dtype == torch.float16))
        if w.shape[1] % GROUP_SIZE != 0:
            super().process_weights_after_loading(layer)
            layer._use_cutedsl_w4 = False
            return

        w_packed, scales_t, zeros_adj_t = quantize_w4a16_g128_packed(w)
        layer._parameters.pop("weight", None)
        layer.register_buffer("w_q", w_packed)
        layer.register_buffer("scales_t", scales_t)
        layer.register_buffer("zeros_adj_t", zeros_adj_t)
        layer._use_cutedsl_w4 = True

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not getattr(layer, "_use_cutedsl_w4", False):
            return super().apply(layer, x, bias)
        return cutedsl_w4a16_linear_fast(x, layer.w_q, layer.scales_t, layer.zeros_adj_t, bias)


@register_quantization_config("cutedsl_w4a16")
class CuTeDSLW4A16Config(QuantizationConfig):
    def __init__(self, quantize_lm_head: bool | None = None):
        super().__init__()
        if quantize_lm_head is None:
            quantize_lm_head = os.environ.get("VLLM_CUTEDSL_QUANTIZE_LM_HEAD", "1") == "1"
        self.quantize_lm_head = quantize_lm_head

    def get_name(self) -> str:
        return "cutedsl_w4a16"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "CuTeDSLW4A16Config":
        return cls()

    def get_quant_method(
        self, layer: nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase):
            return CuTeDSLW4A16LinearMethod()
        if isinstance(layer, ParallelLMHead) and self.quantize_lm_head:
            return CuTeDSLW4A16LinearMethod()
        return None


class CuTeDSLAWQLinearMethod(UnquantizedLinearMethod):
    """Ścieżka kalibrowana: ładuje checkpoint AutoAWQ (INT4 g=128) w pełnej precyzji skal FP16."""

    def __init__(self, quant_config: "CuTeDSLAWQConfig"):
        super().__init__()
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        group_size = self.quant_config.group_size
        pack_factor = self.quant_config.pack_factor
        output_size_per_partition = sum(output_partition_sizes)

        if input_size_per_partition % group_size != 0:
            raise ValueError(f"input_size={input_size_per_partition} niepodzielne przez {group_size}")
        if output_size_per_partition % pack_factor != 0:
            raise ValueError(f"output_size={output_size_per_partition} niepodzielne przez {pack_factor}")

        weight_loader = extra_weight_attrs.get("weight_loader")
        num_groups = input_size_per_partition // group_size
        layer._cutedsl_act_dtype = params_dtype

        qweight = PackedvLLMParameter(
            data=torch.empty(
                input_size_per_partition,
                output_size_per_partition // pack_factor,
                dtype=torch.int32,
            ),
            input_dim=0,
            output_dim=1,
            packed_dim=1,
            packed_factor=pack_factor,
            weight_loader=weight_loader,
        )
        qzeros = PackedvLLMParameter(
            data=torch.empty(
                num_groups,
                output_size_per_partition // pack_factor,
                dtype=torch.int32,
            ),
            input_dim=0,
            output_dim=1,
            packed_dim=1,
            packed_factor=pack_factor,
            weight_loader=weight_loader,
        )
        # Rejestrujemy scales jako float16, aby nigdy nie ucinać 10-bitowej mantysy AWQ przed repackingiem
        scales = GroupQuantScaleParameter(
            data=torch.empty(
                num_groups,
                output_size_per_partition,
                dtype=torch.float16,
            ),
            input_dim=0,
            output_dim=1,
            weight_loader=weight_loader,
        )
        layer.register_parameter("qweight", qweight)
        layer.register_parameter("qzeros", qzeros)
        layer.register_parameter("scales", scales)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        act_dtype = getattr(layer, "_cutedsl_act_dtype", torch.float16)
        is_fp16 = act_dtype == torch.float16
        if is_fp16 not in _PRECOMPILED_DTYPES:
            precompile_nt2_kernels(layer.qweight.device, is_fp16=is_fp16)
            _PRECOMPILED_DTYPES.add(is_fp16)
        w_nt2, scales_t, zeros_adj_t = repack_awq_to_nt2(
            layer.qweight.data, layer.qzeros.data, layer.scales.data
        )
        for p_name in ("qweight", "qzeros", "scales"):
            layer._parameters.pop(p_name, None)

        layer.register_buffer("w_nt2", w_nt2)
        layer.register_buffer("scales_t", scales_t)
        layer.register_buffer("zeros_adj_t", zeros_adj_t)
        layer._use_cutedsl_w4 = True

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return w4a16_nt2_linear(x, layer.w_nt2, layer.scales_t, layer.zeros_adj_t, bias)


@register_quantization_config("cutedsl_awq")
class CuTeDSLAWQConfig(QuantizationConfig):
    def __init__(
        self,
        bits: int = 4,
        group_size: int = 128,
        zero_point: bool = True,
        version: str = "gemm",
        modules_to_not_convert: list[str] | None = None,
    ):
        super().__init__()
        if bits != 4 or group_size != GROUP_SIZE or not zero_point:
            raise ValueError(
                f"cutedsl_awq wymaga bits=4, group_size={GROUP_SIZE}, zero_point=True; "
                f"otrzymano bits={bits}, group_size={group_size}, zero_point={zero_point}"
            )
        if version.lower() != "gemm":
            raise ValueError(f"cutedsl_awq obsługuje format AWQ version='gemm', otrzymano '{version}'")
        self.bits = bits
        self.group_size = group_size
        self.zero_point = zero_point
        self.version = version.lower()
        self.pack_factor = 32 // bits
        self.modules_to_not_convert = modules_to_not_convert or []
        _install_swiglu_hook()

    def get_name(self) -> str:
        return "cutedsl_awq"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg, user_quant, hf_config=None
    ) -> str | None:
        if (
            user_quant == "cutedsl_awq"
            and hf_quant_cfg.get("quant_method", "").lower() == "awq"
        ):
            return "cutedsl_awq"
        return None

    @classmethod
    def from_config(cls, config: dict) -> "CuTeDSLAWQConfig":
        return cls(
            bits=config.get("bits", 4),
            group_size=config.get("group_size", 128),
            zero_point=config.get("zero_point", True),
            version=config.get("version", "gemm"),
            modules_to_not_convert=config.get("modules_to_not_convert"),
        )

    def get_quant_method(
        self, layer: nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, ParallelLMHead):
            return None
        if isinstance(layer, LinearBase):
            if any(m in prefix for m in self.modules_to_not_convert):
                return UnquantizedLinearMethod()
            return CuTeDSLAWQLinearMethod(self)
        return None



_SWIGLU_HOOK_INSTALLED = False
_SWIGLU_LOGGED_COUNT = 0


def _install_swiglu_hook() -> None:
    global _SWIGLU_HOOK_INSTALLED
    if _SWIGLU_HOOK_INSTALLED:
        return
    if os.environ.get("CUTEDSL_FUSE_SWIGLU", os.environ.get("VLLM_CUTEDSL_FUSE_SWIGLU", "1")) != "1":
        return
    try:
        from vllm.model_executor.layers.activation import SiluAndMul
        from vllm.model_executor.models.transformers.fusers.glu import GLUFuser
    except Exception as e:
        print(f"[cutedsl_awq] Pominięto hook Fused SwiGLU: {e}")
        return

    orig_fuse = GLUFuser.fuse

    def _patched_fuse(self, module, prefix, vllm_config):
        global _SWIGLU_LOGGED_COUNT
        fused = orig_fuse(self, module, prefix, vllm_config)
        quant_cfg = getattr(vllm_config, "quant_config", None)
        if not isinstance(quant_cfg, CuTeDSLAWQConfig) or self.down_name is None:
            return fused

        act = getattr(fused, self.act_name, None)
        is_silu = isinstance(act, SiluAndMul) or (
            act is not None and any(isinstance(c, SiluAndMul) for c in act.children())
        )
        if not is_silu:
            return fused

        merged_name = self.merged_name
        down_name = self.down_name
        orig_fwd = fused.forward
        orig_fn = getattr(orig_fwd, "__func__", None)

        def _cutedsl_swiglu_forward(mod, x: torch.Tensor) -> torch.Tensor:
            gu = getattr(mod, merged_name)
            if (
                getattr(gu, "_use_cutedsl_w4", False)
                and getattr(gu, "bias", None) is None
                and x.dtype == torch.float16
            ):
                h = w4a16_nt2_fused_swiglu(x, gu.w_nt2, gu.scales_t, gu.zeros_adj_t)
                out = getattr(mod, down_name)(h)
                return out[0] if isinstance(out, tuple) else out
            if orig_fn is not None:
                return orig_fn(mod, x)
            return orig_fwd(x)

        fused.forward = types.MethodType(_cutedsl_swiglu_forward, fused)
        _SWIGLU_LOGGED_COUNT += 1
        if _SWIGLU_LOGGED_COUNT == 1:
            print(f"[cutedsl_awq] Aktywowano Fused W4A16 SwiGLU na warstwach MLP (np. {prefix}).")
        return fused

    GLUFuser.fuse = _patched_fuse  # type: ignore[method-assign]
    _SWIGLU_HOOK_INSTALLED = True


def register() -> None:
    """Entry point wywoływany automatycznie przez vLLM w każdym workerze."""
    _install_swiglu_hook()
    return None
