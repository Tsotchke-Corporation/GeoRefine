"""Unified vLLM plugin registering both `georefine_facet_bw16` and `georefine_clear_e4m8`.

Auto-discovered by stock vLLM via the `[project.entry-points."vllm.general_plugins"]`
entry points declared in `pyproject.toml`.
"""
from __future__ import annotations

import functools
import importlib
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLEAR_E4M8_QUANT_NAME = "georefine_clear_e4m8"
CLEAR_E4M8_LOAD_FORMAT = "georefine_clear_e4m8"
CLEAR_E4M8_CONFIG_FILENAMES = ["georefine_clear_e4m8.json", "quantize_config.json"]

FACET_BW16_QUANT_NAME = "georefine_facet_bw16"
FACET_GLCU_LOAD_FORMAT = "georefine_facet_glcu"

DEFAULT_EXCLUDED_CLEAR_SUBSTRINGS: tuple[str, ...] = (
    "embed_tokens",
    "lm_head",
    "norm",
    "rotary_emb",
)

# ---------------------------------------------------------------------------
# Optional vLLM base-class imports (zero hard dependency on CPU/macOS CI)
# ---------------------------------------------------------------------------
try:  # pragma: no cover - exercised when vLLM is installed
    from vllm.model_executor.layers.linear import (
        LinearBase as _VLLMLinearBase,
        LinearMethodBase,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
        QuantizeMethodBase,
    )

    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    _VLLMLinearBase = None  # type: ignore[assignment]

    class QuantizeMethodBase(ABC):  # type: ignore[no-redef]
        @abstractmethod
        def create_weights(self, layer: nn.Module, *weight_args: Any, **extra_weight_attrs: Any) -> None:
            raise NotImplementedError

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            return None

        @abstractmethod
        def apply(self, layer: nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
            raise NotImplementedError

    class LinearMethodBase(QuantizeMethodBase):  # type: ignore[no-redef]
        @abstractmethod
        def create_weights(
            self,
            layer: nn.Module,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs: Any,
        ) -> None:
            raise NotImplementedError

        @abstractmethod
        def apply(
            self,
            layer: nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            raise NotImplementedError

    class UnquantizedLinearMethod(LinearMethodBase):  # type: ignore[no-redef]
        def create_weights(
            self,
            layer: nn.Module,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs: Any,
        ) -> None:
            del input_size, output_size, extra_weight_attrs
            weight = nn.Parameter(
                torch.empty(sum(output_partition_sizes), input_size_per_partition, dtype=params_dtype),
                requires_grad=False,
            )
            layer.register_parameter("weight", weight)

        def apply(
            self,
            layer: nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return F.linear(x, layer.weight, bias)

    class QuantizationConfig(ABC):  # type: ignore[no-redef]
        @classmethod
        @abstractmethod
        def get_name(cls) -> str:
            raise NotImplementedError

        @classmethod
        @abstractmethod
        def get_supported_act_dtypes(cls) -> list[torch.dtype]:
            raise NotImplementedError

        @classmethod
        @abstractmethod
        def get_min_capability(cls) -> int:
            raise NotImplementedError

        @classmethod
        @abstractmethod
        def get_config_filenames(cls) -> list[str]:
            raise NotImplementedError

        @classmethod
        @abstractmethod
        def from_config(cls, config: dict[str, Any]) -> "QuantizationConfig":
            raise NotImplementedError

        @abstractmethod
        def get_quant_method(self, layer: nn.Module, prefix: str) -> QuantizeMethodBase | None:
            raise NotImplementedError

        def get_scaled_act_names(self) -> list[str]:
            return []


try:  # pragma: no cover - optional vLLM BaseModelLoader
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    VLLM_MODEL_LOADER_AVAILABLE = True
except ImportError:
    try:  # pragma: no cover - older vLLM path
        from vllm.model_executor.model_loader.loader import BaseModelLoader  # type: ignore[no-redef]

        VLLM_MODEL_LOADER_AVAILABLE = True
    except ImportError:
        VLLM_MODEL_LOADER_AVAILABLE = False

        class BaseModelLoader(ABC):  # type: ignore[no-redef]
            def __init__(self, load_config: Any = None) -> None:
                self.load_config = load_config

            @abstractmethod
            def download_model(self, model_config: Any) -> None:
                raise NotImplementedError

            @abstractmethod
            def load_weights(self, model: nn.Module, model_config: Any) -> None:
                raise NotImplementedError


# ---------------------------------------------------------------------------
# Bit-exact E4M8 Pack / Decode helpers (delegates to metal_e4m8_clear when present)
# ---------------------------------------------------------------------------
@dataclass
class E4M8PackedTensor:
    """Bit-exact E4M8 (12.01 bpw) packed representation of a 2D (N, K) BF16 matrix."""

    packed: np.ndarray   # (N, K // 256, 96) uint32
    lut: np.ndarray      # (16,) uint32 (top-15 exponents << 23)
    row_ptr: np.ndarray  # (N + 1,) uint32
    esc_col: np.ndarray  # (max(1, n_escapes),) uint16
    esc_val: np.ndarray  # (max(1, n_escapes),) uint16
    shape: tuple[int, int]
    n_escapes: int


def pack_bf16_to_e4m8(weight: torch.Tensor) -> E4M8PackedTensor:
    """Pack a 2D BF16/FP32 PyTorch weight `(N, K)` into bit-exact E4M8 (requires `K % 256 == 0`)."""
    w_bf16 = weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    if w_bf16.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(w_bf16.shape)}")
    w_u16 = w_bf16.view(torch.uint16).numpy()

    try:
        from georefine_runtime.metal_e4m8_clear import pack_e4m8_linear

        p = pack_e4m8_linear(w_u16)
        return E4M8PackedTensor(
            packed=p.packed,
            lut=p.lut,
            row_ptr=p.row_ptr,
            esc_col=p.esc_col,
            esc_val=p.esc_val,
            shape=p.shape,
            n_escapes=p.n_escapes,
        )
    except ImportError:
        pass

    N, K = w_u16.shape
    if K % 256 != 0:
        raise ValueError(f"E4M8 SoA requires K divisible by 256, got K={K}")
    exps = ((w_u16 >> 7) & 0xFF).astype(np.uint8)
    counts = np.bincount(exps.ravel(), minlength=256)
    top15 = np.argsort(counts)[::-1][:15].astype(np.uint8)
    lut = np.zeros(16, dtype=np.uint32)
    lut[1:] = top15.astype(np.uint32) << 23
    inv = np.zeros(256, dtype=np.uint8)
    for idx, exp_val in enumerate(top15, start=1):
        inv[int(exp_val)] = idx
    codes = inv[exps]
    esc_mask = codes == 0
    smb = (((w_u16 >> 8) & 0x80) | (w_u16 & 0x7F)).astype(np.uint8)
    smb[esc_mask] = 0
    nib = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    n_blk = K // 256
    s_u32 = smb.view(np.uint32).reshape(N, n_blk, 64)
    nb_u32 = nib.view(np.uint32).reshape(N, n_blk, 32)
    packed = np.ascontiguousarray(np.concatenate([s_u32, nb_u32], axis=2))
    er, ec = np.nonzero(esc_mask)
    n_esc = int(len(ec))
    rc = np.bincount(er, minlength=N).astype(np.uint32)
    row_ptr = np.zeros(N + 1, dtype=np.uint32)
    np.cumsum(rc, out=row_ptr[1:])
    esc_col = ec.astype(np.uint16) if n_esc else np.zeros(1, dtype=np.uint16)
    esc_val = w_u16[er, ec].astype(np.uint16) if n_esc else np.zeros(1, dtype=np.uint16)
    return E4M8PackedTensor(
        packed=packed,
        lut=lut,
        row_ptr=row_ptr,
        esc_col=esc_col,
        esc_val=esc_val,
        shape=(N, K),
        n_escapes=n_esc,
    )


def decode_e4m8_to_bf16(p: E4M8PackedTensor, *, device: torch.device | str = "cpu") -> torch.Tensor:
    """Bit-exact decode of `E4M8PackedTensor` back to `torch.bfloat16`."""
    try:
        from georefine_runtime.metal_e4m8_clear import (
            E4M8PackedLinear,
            decode_e4m8_linear_to_u16,
        )

        w_u16 = decode_e4m8_linear_to_u16(
            E4M8PackedLinear(
                packed=p.packed,
                lut=p.lut,
                row_ptr=p.row_ptr,
                esc_col=p.esc_col,
                esc_val=p.esc_val,
                shape=p.shape,
                n_escapes=p.n_escapes,
            )
        )
    except ImportError:
        N, K = p.shape
        s_u32 = np.ascontiguousarray(p.packed[:, :, :64])
        nb_u32 = np.ascontiguousarray(p.packed[:, :, 64:])
        smb = s_u32.view(np.uint8).reshape(N, K)
        nib = nb_u32.view(np.uint8).reshape(N, K // 2)
        codes = np.empty((N, K), dtype=np.uint8)
        codes[:, 0::2] = nib & 0x0F
        codes[:, 1::2] = nib >> 4
        exp_table = (p.lut >> 23).astype(np.uint16)
        exps = exp_table[codes]
        w_u16 = ((smb.astype(np.uint16) & 0x80) << 8) | (exps << 7) | (smb.astype(np.uint16) & 0x7F)
        if p.n_escapes > 0:
            for r in range(N):
                a, b = int(p.row_ptr[r]), int(p.row_ptr[r + 1])
                if a < b:
                    w_u16[r, p.esc_col[a:b]] = p.esc_val[a:b]
    return torch.from_numpy(np.ascontiguousarray(w_u16)).view(torch.bfloat16).to(device=device)


# ---------------------------------------------------------------------------
# Clear E4M8 LinearMethod & vLLM QuantizationConfig (`georefine_clear_e4m8`)
# ---------------------------------------------------------------------------
class ClearE4M8LinearMethod(LinearMethodBase):
    """vLLM `LinearMethodBase` for bit-exact Selenite-Clear E4M8 (12.01 bpw) weights."""

    def __init__(self, quant_config: "GeoRefineClearE4M8VLLMConfig", prefix: str = "") -> None:
        self.quant_config = quant_config
        self.prefix = prefix

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, extra_weight_attrs
        out_features = int(sum(output_partition_sizes))
        in_features = int(input_size_per_partition)
        layer.clear_e4m8_in_features = in_features
        layer.clear_e4m8_out_features = out_features
        layer.clear_e4m8_output_partition_sizes = [int(s) for s in output_partition_sizes]
        layer.clear_e4m8_params_dtype = params_dtype
        layer.clear_e4m8_prefix = self.prefix
        layer.clear_e4m8_packed = None
        weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.bfloat16),
            requires_grad=False,
        )
        layer.register_parameter("weight", weight)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Pack loaded BF16 weight into bit-exact E4M8 representation and drop dense weight."""
        weight = getattr(layer, "weight", None)
        if weight is None:
            return
        if int(weight.shape[-1]) % 256 != 0:
            return
        packed = pack_bf16_to_e4m8(weight.data)
        layer.clear_e4m8_packed = packed
        layer.register_parameter("weight", None)

    def bind_packed(self, layer: nn.Module, packed: E4M8PackedTensor) -> None:
        """Directly bind a pre-packed `E4M8PackedTensor` onto `layer`."""
        layer.clear_e4m8_packed = packed
        layer.clear_e4m8_out_features, layer.clear_e4m8_in_features = packed.shape
        if hasattr(layer, "weight") and isinstance(getattr(layer, "weight"), nn.Parameter):
            layer.register_parameter("weight", None)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        packed: E4M8PackedTensor | None = getattr(layer, "clear_e4m8_packed", None)
        if packed is not None:
            w = decode_e4m8_to_bf16(packed, device=x.device).to(dtype=x.dtype)
            b = bias.to(device=x.device, dtype=x.dtype) if bias is not None else None
            return F.linear(x, w, b)
        weight = getattr(layer, "weight", None)
        if weight is None:
            raise RuntimeError(f"ClearE4M8LinearMethod layer {self.prefix!r} has neither packed E4M8 nor dense weight")
        return F.linear(x, weight.to(device=x.device, dtype=x.dtype), bias)


class GeoRefineClearE4M8VLLMConfig(QuantizationConfig):
    """vLLM `QuantizationConfig` for Selenite-Clear bit-exact E4M8 (`georefine_clear_e4m8`)."""

    def __init__(
        self,
        *,
        excluded_substrings: Sequence[str] = DEFAULT_EXCLUDED_CLEAR_SUBSTRINGS,
        min_in_features: int = 256,
    ) -> None:
        super().__init__()
        self.excluded_substrings: tuple[str, ...] = tuple(excluded_substrings)
        self.min_in_features: int = int(min_in_features)

    @classmethod
    def get_name(cls) -> str:
        return CLEAR_E4M8_QUANT_NAME

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return list(CLEAR_E4M8_CONFIG_FILENAMES)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "GeoRefineClearE4M8VLLMConfig":
        excluded = config.get("excluded_substrings", DEFAULT_EXCLUDED_CLEAR_SUBSTRINGS)
        min_in = int(config.get("min_in_features", 256))
        return cls(excluded_substrings=excluded, min_in_features=min_in)

    def _is_clear_e4m8_layer(self, layer: nn.Module, prefix: str) -> bool:
        if any(ex in prefix for ex in self.excluded_substrings):
            return False
        in_f = getattr(layer, "in_features", None) or getattr(layer, "input_size_per_partition", None)
        if in_f is not None and (int(in_f) < self.min_in_features or int(in_f) % 256 != 0):
            return False
        return True

    def get_quant_method(self, layer: nn.Module, prefix: str) -> QuantizeMethodBase | None:
        is_linear = isinstance(layer, nn.Linear) or (
            _VLLMLinearBase is not None and isinstance(layer, _VLLMLinearBase)
        )
        if not is_linear:
            return None
        if self._is_clear_e4m8_layer(layer, prefix):
            return ClearE4M8LinearMethod(self, prefix=prefix)
        return UnquantizedLinearMethod()

    def get_scaled_act_names(self) -> list[str]:
        return []


class GeoRefineClearE4M8ModelLoader(BaseModelLoader):
    """vLLM `BaseModelLoader` for Selenite-Clear E4M8 model directories."""

    LOAD_FORMAT: str = CLEAR_E4M8_LOAD_FORMAT

    def __init__(self, load_config: Any = None) -> None:
        super().__init__(load_config)

    @staticmethod
    def _extract_model_ref(model_path_or_config: Any) -> str | None:
        if model_path_or_config is None:
            return None
        if isinstance(model_path_or_config, (str, os.PathLike)):
            return os.fspath(model_path_or_config) or None
        if isinstance(model_path_or_config, Mapping):
            val = model_path_or_config.get("model")
            return os.fspath(val) if isinstance(val, (str, os.PathLike)) else None
        val = getattr(model_path_or_config, "model", None)
        return os.fspath(val) if isinstance(val, (str, os.PathLike)) else None

    @classmethod
    def is_clear_e4m8_model(cls, model_path_or_config: Any) -> bool:
        ref = cls._extract_model_ref(model_path_or_config)
        if not ref:
            return False
        p = Path(ref)
        return p.is_dir() and (p / "georefine_clear_e4m8.json").is_file()

    def download_model(self, model_config: Any) -> None:
        ref = self._extract_model_ref(model_config)
        if not ref or not Path(ref).is_dir():
            raise FileNotFoundError(f"Expected local Clear E4M8 model directory: {ref!r}")

    def load_weights(self, model: nn.Module, model_config: Any) -> None:
        del model_config
        for mod in model.modules():
            qm = getattr(mod, "quant_method", None)
            if isinstance(qm, ClearE4M8LinearMethod):
                qm.process_weights_after_loading(mod)


# ---------------------------------------------------------------------------
# Idempotent Unified vLLM Registration (`georefine_facet_bw16` + `georefine_clear_e4m8`)
# ---------------------------------------------------------------------------
def _register_quant_config_in_vllm(qmod: Any, cls: type) -> bool:
    name = cls.get_name()
    register_fn = getattr(qmod, "register_quantization_config", None)
    q_methods = getattr(qmod, "QUANTIZATION_METHODS", None)
    custom_methods = getattr(qmod, "_CUSTOM_QUANTIZATION_METHODS", None)

    if callable(register_fn):
        existing = None
        if isinstance(custom_methods, dict) and name in custom_methods:
            existing = custom_methods[name]
        elif isinstance(q_methods, dict) and name in q_methods:
            existing = q_methods[name]
        if existing is None:
            register_fn(name)(cls)
        elif existing is not cls:
            raise ValueError(f"Quantization plugin collision for {name!r}: {existing!r}")
        return True
    if isinstance(q_methods, dict):
        q_methods[name] = cls
        return True
    return False


def _register_clear_e4m8_vllm_plugin() -> dict[str, Any]:
    registered: dict[str, Any] = {}
    try:
        qmod = importlib.import_module("vllm.model_executor.layers.quantization")
    except ImportError:
        return registered

    if _register_quant_config_in_vllm(qmod, GeoRefineClearE4M8VLLMConfig):
        registered[CLEAR_E4M8_QUANT_NAME] = GeoRefineClearE4M8VLLMConfig

    try:
        ml_mod = importlib.import_module("vllm.model_executor.model_loader")
    except ImportError:
        return registered

    loader_register_fn = getattr(ml_mod, "register_model_loader", None)
    if callable(loader_register_fn):
        try:
            loader_register_fn(CLEAR_E4M8_LOAD_FORMAT)(GeoRefineClearE4M8ModelLoader)
        except ValueError:
            pass
        registered[CLEAR_E4M8_LOAD_FORMAT] = GeoRefineClearE4M8ModelLoader

    orig_get_loader = getattr(ml_mod, "get_model_loader", None)
    if callable(orig_get_loader) and not getattr(orig_get_loader, "_georefine_clear_e4m8_wrapped", False):

        @functools.wraps(orig_get_loader)
        def _clear_get_model_loader(load_config: Any, *args: Any, **kwargs: Any) -> Any:
            fmt = str(getattr(load_config, "load_format", "") or "").strip().lower()
            if fmt == CLEAR_E4M8_LOAD_FORMAT:
                return GeoRefineClearE4M8ModelLoader(load_config)
            if fmt in ("", "auto"):
                mc = kwargs.get("model_config") or (args[0] if args else None)
                if mc is None:
                    mc = getattr(load_config, "model_config", None) or getattr(load_config, "model", None)
                if mc is not None and GeoRefineClearE4M8ModelLoader.is_clear_e4m8_model(mc):
                    return GeoRefineClearE4M8ModelLoader(load_config)
            return orig_get_loader(load_config, *args, **kwargs)

        _clear_get_model_loader._georefine_clear_e4m8_wrapped = True  # type: ignore[attr-defined]
        ml_mod.get_model_loader = _clear_get_model_loader
        registered[CLEAR_E4M8_LOAD_FORMAT] = GeoRefineClearE4M8ModelLoader

    return registered


def register() -> dict[str, Any]:
    """Idempotently register BOTH `georefine_facet_bw16` and `georefine_clear_e4m8` in vLLM."""
    registered: dict[str, Any] = {}

    # 1. Delegate `georefine_facet_bw16` to georefine_runtime.vllm_facet_bw16_plugin
    try:
        from georefine_runtime.vllm_facet_bw16_plugin import (
            register_facet_bw16_vllm_plugin,
        )

        registered.update(register_facet_bw16_vllm_plugin())
    except ImportError:
        pass

    # 2. Register `georefine_clear_e4m8` (`GeoRefineClearE4M8VLLMConfig` + loader)
    registered.update(_register_clear_e4m8_vllm_plugin())
    return registered


__all__ = [
    "CLEAR_E4M8_CONFIG_FILENAMES",
    "CLEAR_E4M8_LOAD_FORMAT",
    "CLEAR_E4M8_QUANT_NAME",
    "ClearE4M8LinearMethod",
    "DEFAULT_EXCLUDED_CLEAR_SUBSTRINGS",
    "E4M8PackedTensor",
    "FACET_BW16_QUANT_NAME",
    "FACET_GLCU_LOAD_FORMAT",
    "GeoRefineClearE4M8ModelLoader",
    "GeoRefineClearE4M8VLLMConfig",
    "VLLM_AVAILABLE",
    "VLLM_MODEL_LOADER_AVAILABLE",
    "decode_e4m8_to_bf16",
    "pack_bf16_to_e4m8",
    "register",
]
