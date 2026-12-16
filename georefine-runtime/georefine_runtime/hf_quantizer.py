"""HuggingFace `transformers` `HfQuantizer` adapter for GeoRefine (`georefine_clear_e4m8` & `georefine_facet_bw16`).

Registers both codecs into `transformers.quantizers.auto` so `AutoModelForCausalLM.from_pretrained(...)`
can validate and dispatch directly to our lossless codecs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from georefine_runtime.vllm_plugin import (
    CLEAR_E4M8_QUANT_NAME,
    E4M8PackedTensor,
    FACET_BW16_QUANT_NAME,
    decode_e4m8_to_bf16,
    pack_bf16_to_e4m8,
)

SUPPORTED_HF_QUANT_METHODS: tuple[str, str] = (
    CLEAR_E4M8_QUANT_NAME,
    FACET_BW16_QUANT_NAME,
)

# ---------------------------------------------------------------------------
# Optional `transformers` base-class imports
# ---------------------------------------------------------------------------
try:
    from transformers.quantizers.base import HfQuantizer
    from transformers.utils.quantization_config import QuantizationConfigMixin

    TRANSFORMERS_AVAILABLE = True
except ImportError:  # pragma: no cover
    TRANSFORMERS_AVAILABLE = False

    class QuantizationConfigMixin:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

        def to_dict(self) -> dict[str, Any]:
            return dict(self.__dict__)

        @classmethod
        def from_dict(cls, config_dict: dict[str, Any], **kwargs: Any) -> Any:
            merged = dict(config_dict)
            merged.update(kwargs)
            return cls(**merged)

    class HfQuantizer:  # type: ignore[no-redef]
        requires_calibration = False

        def __init__(self, quantization_config: Any, **kwargs: Any) -> None:
            self.quantization_config = quantization_config
            self.pre_quantized = kwargs.pop("pre_quantized", True)


# ---------------------------------------------------------------------------
# PyTorch Linear Module for HF Transformers Dispatch
# ---------------------------------------------------------------------------
@dataclass
class _BW16Pack6TorchPayload:
    z_codes: torch.Tensor   # int8 (N, K)
    scale: torch.Tensor     # float32 (N,) or (N, K // 64)
    shape: tuple[int, int]


class GeoRefineLinearTorch(nn.Module):
    """PyTorch `nn.Module` drop-in for `nn.Linear` backed by E4M8 Clear or BW16-Pack6 Facet."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        quant_method: str = CLEAR_E4M8_QUANT_NAME,
        bias: bool = True,
        group_size: int = 64,
    ) -> None:
        super().__init__()
        if quant_method not in SUPPORTED_HF_QUANT_METHODS:
            raise ValueError(
                f"Unsupported quant_method {quant_method!r}; expected one of {SUPPORTED_HF_QUANT_METHODS}"
            )
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.quant_method = quant_method
        self.group_size = int(group_size)
        self._e4m8_packed: E4M8PackedTensor | None = None
        self._bw16_payload: _BW16Pack6TorchPayload | None = None
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros(out_features, dtype=torch.bfloat16))
        else:
            self.register_parameter("bias", None)

    def pack_weight(self, weight: torch.Tensor) -> None:
        """Pack a dense 2D weight tensor `(out_features, in_features)` into the configured codec."""
        w = weight.detach()
        if w.shape != (self.out_features, self.in_features):
            raise ValueError(
                f"Weight shape mismatch: got {tuple(w.shape)}, expected {(self.out_features, self.in_features)}"
            )
        if self.quant_method == CLEAR_E4M8_QUANT_NAME:
            self._e4m8_packed = pack_bf16_to_e4m8(w)
            self._bw16_payload = None
        else:
            w_f32 = w.to(device="cpu", dtype=torch.float32)
            N, K = w_f32.shape
            if self.group_size == 64 and K % 64 == 0:
                blk = w_f32.reshape(N, K // 64, 64)
                amax = blk.abs().amax(dim=2).clamp(min=1e-8)
                scale = amax / 31.0
                z = (blk / scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).reshape(N, K)
            else:
                amax = w_f32.abs().amax(dim=1).clamp(min=1e-8)
                scale = amax / 31.0
                z = (w_f32 / scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
            self._bw16_payload = _BW16Pack6TorchPayload(z_codes=z, scale=scale, shape=(N, K))
            self._e4m8_packed = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        quant_method: str = CLEAR_E4M8_QUANT_NAME,
        group_size: int = 64,
    ) -> "GeoRefineLinearTorch":
        mod = cls(
            linear.in_features,
            linear.out_features,
            quant_method=quant_method,
            bias=linear.bias is not None,
            group_size=group_size,
        )
        mod.pack_weight(linear.weight.data)
        if linear.bias is not None and mod.bias is not None:
            with torch.no_grad():
                mod.bias.copy_(linear.bias.data.to(dtype=mod.bias.dtype))
        return mod

    def decode_weight(self, *, device: torch.device | str = "cpu", dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        if self._e4m8_packed is not None:
            return decode_e4m8_to_bf16(self._e4m8_packed, device=device).to(dtype=dtype)
        if self._bw16_payload is not None:
            N, K = self._bw16_payload.shape
            z = self._bw16_payload.z_codes.to(device=device, dtype=torch.float32)
            sc = self._bw16_payload.scale.to(device=device, dtype=torch.float32)
            if sc.ndim == 2:
                w = (z.reshape(N, K // 64, 64) * sc.unsqueeze(-1)).reshape(N, K)
            else:
                w = z * sc.unsqueeze(-1)
            return w.to(dtype=dtype)
        raise RuntimeError("GeoRefineLinearTorch has no packed weight bound")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.decode_weight(device=x.device, dtype=x.dtype)
        b = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


# ---------------------------------------------------------------------------
# HuggingFace QuantizationConfig & HfQuantizer
# ---------------------------------------------------------------------------
class GeoRefineHfQuantizationConfig(QuantizationConfigMixin):
    """`transformers`-compatible quantization config for `georefine_clear_e4m8` and `georefine_facet_bw16`."""

    def __init__(
        self,
        quant_method: str = CLEAR_E4M8_QUANT_NAME,
        modules_to_not_convert: Sequence[str] | None = None,
        group_size: int = 64,
        **kwargs: Any,
    ) -> None:
        self.quant_method = str(quant_method)
        self.modules_to_not_convert: list[str] = (
            list(modules_to_not_convert)
            if modules_to_not_convert is not None
            else ["lm_head", "embed_tokens"]
        )
        self.group_size: int = int(group_size)
        for k, v in kwargs.items():
            setattr(self, k, v)
        self.post_init()

    def post_init(self) -> None:
        if self.quant_method not in SUPPORTED_HF_QUANT_METHODS:
            raise ValueError(
                f"Invalid GeoRefine quant_method {self.quant_method!r}; "
                f"expected one of {SUPPORTED_HF_QUANT_METHODS}"
            )
        if self.group_size <= 0 or (self.group_size % 16 != 0):
            raise ValueError(f"group_size must be a positive multiple of 16, got {self.group_size}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "quant_method": self.quant_method,
            "modules_to_not_convert": list(self.modules_to_not_convert),
            "group_size": self.group_size,
        }

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], **kwargs: Any) -> "GeoRefineHfQuantizationConfig":
        merged = dict(config_dict)
        merged.update(kwargs)
        return cls(**merged)


class GeoRefineHfQuantizer(HfQuantizer):
    """`transformers.quantizers.base.HfQuantizer` dispatching directly to GeoRefine lossless codecs."""

    requires_calibration = False
    requires_parameters_quantization = True

    def __init__(self, quantization_config: GeoRefineHfQuantizationConfig, **kwargs: Any) -> None:
        super().__init__(quantization_config, **kwargs)
        if quantization_config.quant_method not in SUPPORTED_HF_QUANT_METHODS:
            raise ValueError(
                f"GeoRefineHfQuantizer does not support {quantization_config.quant_method!r}"
            )

    def validate_environment(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        if self.quantization_config.quant_method not in SUPPORTED_HF_QUANT_METHODS:
            raise ValueError(f"Unsupported quant_method: {self.quantization_config.quant_method!r}")

    def update_dtype(self, dtype: torch.dtype | None) -> torch.dtype:
        if dtype is None:
            return torch.bfloat16
        return dtype

    def _should_quantize_module(self, name: str, module: nn.Module) -> bool:
        if not isinstance(module, nn.Linear):
            return False
        if any(skip in name for skip in self.quantization_config.modules_to_not_convert):
            return False
        align = 256 if self.quantization_config.quant_method == CLEAR_E4M8_QUANT_NAME else 16
        return (int(module.in_features) % align) == 0

    def _process_model_before_weight_loading(self, model: nn.Module, **kwargs: Any) -> None:
        del kwargs
        self._replace_linear_modules(model, pack_existing=False)

    def _process_model_after_weight_loading(self, model: nn.Module, **kwargs: Any) -> None:
        del kwargs
        return None

    def quantize_model(self, model: nn.Module) -> nn.Module:
        """In-place replace and pack eligible `nn.Linear` layers in `model` with `GeoRefineLinearTorch`."""
        self._replace_linear_modules(model, pack_existing=True)
        return model

    def _replace_linear_modules(self, model: nn.Module, *, pack_existing: bool) -> None:
        to_replace: list[tuple[nn.Module, str, nn.Linear]] = []
        for full_name, mod in model.named_modules():
            if not self._should_quantize_module(full_name, mod):
                continue
            parts = full_name.rsplit(".", 1)
            if len(parts) == 2:
                parent = model.get_submodule(parts[0])
                attr = parts[1]
            else:
                parent = model
                attr = parts[0]
            to_replace.append((parent, attr, mod))

        for parent, attr, lin in to_replace:
            if pack_existing:
                new_mod = GeoRefineLinearTorch.from_linear(
                    lin,
                    quant_method=self.quantization_config.quant_method,
                    group_size=self.quantization_config.group_size,
                )
            else:
                new_mod = GeoRefineLinearTorch(
                    lin.in_features,
                    lin.out_features,
                    quant_method=self.quantization_config.quant_method,
                    bias=lin.bias is not None,
                    group_size=self.quantization_config.group_size,
                )
            setattr(parent, attr, new_mod)

    def check_quantized_param(
        self,
        model: nn.Module,
        param_value: torch.Tensor,
        param_name: str,
        state_dict: dict[str, Any],
        **kwargs: Any,
    ) -> bool:
        del param_value, state_dict, kwargs
        if not param_name.endswith(".weight"):
            return False
        mod_path = param_name[: -len(".weight")]
        try:
            mod = model.get_submodule(mod_path)
        except AttributeError:
            return False
        return isinstance(mod, GeoRefineLinearTorch)

    def create_quantized_param(
        self,
        model: nn.Module,
        param_value: torch.Tensor,
        param_name: str,
        target_device: torch.device | str,
        state_dict: dict[str, Any],
        unexpected_keys: list[str] | None = None,
    ) -> None:
        del target_device, state_dict, unexpected_keys
        mod_path = param_name[: -len(".weight")]
        mod = model.get_submodule(mod_path)
        if not isinstance(mod, GeoRefineLinearTorch):
            raise TypeError(f"Expected GeoRefineLinearTorch at {mod_path!r}, got {type(mod).__name__}")
        mod.pack_weight(param_value)

    @property
    def is_serializable(self) -> bool:
        return True

    @property
    def is_trainable(self) -> bool:
        return False


def register_hf_quantizer() -> dict[str, type[GeoRefineHfQuantizer]]:
    """Idempotently register `georefine_clear_e4m8` and `georefine_facet_bw16` in `transformers`."""
    registered: dict[str, type[GeoRefineHfQuantizer]] = {}
    try:
        from transformers.quantizers import auto as hf_auto
    except ImportError:
        return registered

    q_map = getattr(hf_auto, "AUTO_QUANTIZER_MAPPING", None)
    cfg_map = getattr(hf_auto, "AUTO_QUANTIZATION_CONFIG_MAPPING", None)

    for method in SUPPORTED_HF_QUANT_METHODS:
        if isinstance(q_map, dict):
            q_map[method] = GeoRefineHfQuantizer
        if isinstance(cfg_map, dict):
            cfg_map[method] = GeoRefineHfQuantizationConfig
        registered[method] = GeoRefineHfQuantizer

    return registered


__all__ = [
    "GeoRefineHfQuantizationConfig",
    "GeoRefineHfQuantizer",
    "GeoRefineLinearTorch",
    "SUPPORTED_HF_QUANT_METHODS",
    "TRANSFORMERS_AVAILABLE",
    "register_hf_quantizer",
]
