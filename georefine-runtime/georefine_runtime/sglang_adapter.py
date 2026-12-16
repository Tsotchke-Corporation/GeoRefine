"""SGLang `QuantizationConfig` adapter for Selenite-Clear (`georefine_clear_e4m8`) and Selenite-Facet (`georefine_facet_bw16`)."""
from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from georefine_runtime.vllm_plugin import (
    CLEAR_E4M8_CONFIG_FILENAMES,
    CLEAR_E4M8_QUANT_NAME,
    ClearE4M8LinearMethod,
    DEFAULT_EXCLUDED_CLEAR_SUBSTRINGS,
    FACET_BW16_QUANT_NAME,
    GeoRefineClearE4M8VLLMConfig,
    UnquantizedLinearMethod,
)

# ---------------------------------------------------------------------------
# Optional SGLang base-class imports (zero hard dependency on CPU/macOS CI)
# ---------------------------------------------------------------------------
try:  # pragma: no cover - exercised when sglang is installed
    from sglang.srt.layers.quantization.base_config import (
        QuantizationConfig as SGLangQuantizationConfig,
        QuantizeMethodBase as SGLangQuantizeMethodBase,
    )

    SGLANG_AVAILABLE = True
except ImportError:
    SGLANG_AVAILABLE = False

    class SGLangQuantizeMethodBase(ABC):  # type: ignore[no-redef]
        @abstractmethod
        def create_weights(self, layer: nn.Module, *weight_args: Any, **extra_weight_attrs: Any) -> None:
            raise NotImplementedError

        @abstractmethod
        def apply(self, layer: nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
            raise NotImplementedError

    class SGLangQuantizationConfig(ABC):  # type: ignore[no-redef]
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
        def from_config(cls, config: dict[str, Any]) -> "SGLangQuantizationConfig":
            raise NotImplementedError

        @abstractmethod
        def get_quant_method(self, layer: nn.Module, prefix: str) -> Any:
            raise NotImplementedError

        def get_scaled_act_names(self) -> list[str]:
            return []


SUPPORTED_SGLANG_CODECS: tuple[str, str] = (
    CLEAR_E4M8_QUANT_NAME,
    FACET_BW16_QUANT_NAME,
)


def _is_linear_layer(layer: nn.Module) -> bool:
    if isinstance(layer, nn.Linear):
        return True
    cls_name = type(layer).__name__
    return cls_name.endswith("Linear") or hasattr(layer, "input_size_per_partition")


class GeoRefineSGLangQuantConfig(SGLangQuantizationConfig):
    """Unified SGLang `QuantizationConfig` supporting both `georefine_facet_bw16` and `georefine_clear_e4m8`."""

    CODEC_NAME: str = CLEAR_E4M8_QUANT_NAME

    def __init__(
        self,
        *,
        codec: str | None = None,
        excluded_substrings: Sequence[str] | None = None,
        min_in_features: int = 256,
        bw16_prefixes: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        resolved_codec = codec if codec is not None else self.CODEC_NAME
        if resolved_codec not in SUPPORTED_SGLANG_CODECS:
            raise ValueError(
                f"Unsupported GeoRefine SGLang codec {resolved_codec!r}; "
                f"expected one of {SUPPORTED_SGLANG_CODECS}"
            )
        self.codec: str = resolved_codec
        self.min_in_features: int = int(min_in_features)
        self.excluded_substrings: tuple[str, ...] = (
            tuple(excluded_substrings)
            if excluded_substrings is not None
            else DEFAULT_EXCLUDED_CLEAR_SUBSTRINGS
        )
        self.bw16_prefixes: set[str] | None = set(bw16_prefixes) if bw16_prefixes is not None else None

        self._clear_delegate = GeoRefineClearE4M8VLLMConfig(
            excluded_substrings=self.excluded_substrings,
            min_in_features=self.min_in_features,
        )
        self._facet_delegate: Any = None
        if self.codec == FACET_BW16_QUANT_NAME:
            try:
                from georefine_runtime.vllm_facet_bw16_plugin import (
                    GeoRefineFacetBW16VLLMConfig,
                )

                self._facet_delegate = GeoRefineFacetBW16VLLMConfig(
                    bw16_prefixes=sorted(self.bw16_prefixes) if self.bw16_prefixes is not None else None,
                    excluded_substrings=self.excluded_substrings,
                )
            except ImportError:
                self._facet_delegate = None

    @classmethod
    def get_name(cls) -> str:
        return cls.CODEC_NAME

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        if cls.CODEC_NAME == FACET_BW16_QUANT_NAME:
            return ["glc_uni_index.json"]
        return list(CLEAR_E4M8_CONFIG_FILENAMES)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "GeoRefineSGLangQuantConfig":
        raw_method = str(
            config.get("quant_method")
            or config.get("codec")
            or config.get("mode")
            or cls.CODEC_NAME
        ).strip()
        if raw_method in (FACET_BW16_QUANT_NAME, "facet_bw16"):
            target_cls: type[GeoRefineSGLangQuantConfig] = GeoRefineFacetBW16SGLangConfig
            codec = FACET_BW16_QUANT_NAME
        elif raw_method in (CLEAR_E4M8_QUANT_NAME, "clear_e4m8"):
            target_cls = GeoRefineClearE4M8SGLangConfig
            codec = CLEAR_E4M8_QUANT_NAME
        else:
            raise ValueError(
                f"Unknown GeoRefine SGLang quant_method {raw_method!r}; "
                f"expected one of {SUPPORTED_SGLANG_CODECS}"
            )

        bw16_prefixes: list[str] | None = None
        tensors = config.get("tensors")
        if codec == FACET_BW16_QUANT_NAME and isinstance(tensors, Mapping):
            bw16_prefixes = sorted(
                str(tname[:-7] if str(tname).endswith(".weight") else tname)
                for tname, meta in tensors.items()
                if isinstance(meta, Mapping) and meta.get("kind") == "bw16_gsr64"
            )
        elif "bw16_prefixes" in config and config["bw16_prefixes"] is not None:
            bw16_prefixes = list(config["bw16_prefixes"])

        return target_cls(
            codec=codec,
            excluded_substrings=config.get("excluded_substrings"),
            min_in_features=int(config.get("min_in_features", 256)),
            bw16_prefixes=bw16_prefixes,
        )

    def get_quant_method(self, layer: nn.Module, prefix: str) -> Any:
        if not _is_linear_layer(layer):
            return None
        if self.codec == FACET_BW16_QUANT_NAME:
            if self._facet_delegate is not None:
                return self._facet_delegate.get_quant_method(layer, prefix)
            if any(ex in prefix for ex in self.excluded_substrings):
                return UnquantizedLinearMethod()
            return ClearE4M8LinearMethod(self._clear_delegate, prefix=prefix)
        return self._clear_delegate.get_quant_method(layer, prefix)

    def get_scaled_act_names(self) -> list[str]:
        return []


class GeoRefineClearE4M8SGLangConfig(GeoRefineSGLangQuantConfig):
    """SGLang `QuantizationConfig` bound to `georefine_clear_e4m8`."""

    CODEC_NAME: str = CLEAR_E4M8_QUANT_NAME


class GeoRefineFacetBW16SGLangConfig(GeoRefineSGLangQuantConfig):
    """SGLang `QuantizationConfig` bound to `georefine_facet_bw16`."""

    CODEC_NAME: str = FACET_BW16_QUANT_NAME


def register_sglang_quantization() -> dict[str, type[GeoRefineSGLangQuantConfig]]:
    """Idempotently register `georefine_clear_e4m8` and `georefine_facet_bw16` in SGLang."""
    registered: dict[str, type[GeoRefineSGLangQuantConfig]] = {}
    try:
        qmod = importlib.import_module("sglang.srt.layers.quantization")
    except ImportError:
        return registered

    q_methods = getattr(qmod, "QUANTIZATION_METHODS", None)
    register_fn = getattr(qmod, "register_quantization_config", None)

    for cfg_cls in (GeoRefineClearE4M8SGLangConfig, GeoRefineFacetBW16SGLangConfig):
        name = cfg_cls.get_name()
        if callable(register_fn):
            existing = q_methods.get(name) if isinstance(q_methods, dict) else None
            if existing is None:
                register_fn(name)(cfg_cls)
            elif existing is not cfg_cls:
                raise ValueError(f"SGLang quantization collision for {name!r}: {existing!r}")
            registered[name] = cfg_cls
        elif isinstance(q_methods, dict):
            existing = q_methods.get(name)
            if existing is not None and existing is not cfg_cls:
                raise ValueError(f"SGLang quantization collision for {name!r}: {existing!r}")
            q_methods[name] = cfg_cls
            registered[name] = cfg_cls

    return registered


__all__ = [
    "GeoRefineClearE4M8SGLangConfig",
    "GeoRefineFacetBW16SGLangConfig",
    "GeoRefineSGLangQuantConfig",
    "SGLANG_AVAILABLE",
    "SUPPORTED_SGLANG_CODECS",
    "register_sglang_quantization",
]
