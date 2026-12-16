"""Unified `georefine-runtime` package for stock vLLM, SGLang, mlx-lm, and transformers."""
from __future__ import annotations

from typing import Any

__version__ = "0.1.0"

from georefine_runtime.hf_quantizer import (
    GeoRefineHfQuantizationConfig,
    GeoRefineHfQuantizer,
    GeoRefineLinearTorch,
    register_hf_quantizer,
)
from georefine_runtime.mlx_adapter import (
    BW16Pack6Linear,
    E4M8Linear,
    convert_mlx_model_to_georefine,
)
from georefine_runtime.sglang_adapter import (
    GeoRefineClearE4M8SGLangConfig,
    GeoRefineFacetBW16SGLangConfig,
    GeoRefineSGLangQuantConfig,
    register_sglang_quantization,
)
from georefine_runtime.vllm_plugin import (
    CLEAR_E4M8_QUANT_NAME,
    FACET_BW16_QUANT_NAME,
    GeoRefineClearE4M8VLLMConfig,
    register as register_vllm_plugins,
)


def register_all() -> dict[str, dict[str, Any]]:
    """Idempotently register GeoRefine codecs across every installed engine."""
    return {
        "vllm": register_vllm_plugins(),
        "sglang": register_sglang_quantization(),
        "transformers": register_hf_quantizer(),
    }


__all__ = [
    "BW16Pack6Linear",
    "CLEAR_E4M8_QUANT_NAME",
    "E4M8Linear",
    "FACET_BW16_QUANT_NAME",
    "GeoRefineClearE4M8SGLangConfig",
    "GeoRefineClearE4M8VLLMConfig",
    "GeoRefineFacetBW16SGLangConfig",
    "GeoRefineHfQuantizationConfig",
    "GeoRefineHfQuantizer",
    "GeoRefineLinearTorch",
    "GeoRefineSGLangQuantConfig",
    "__version__",
    "convert_mlx_model_to_georefine",
    "register_all",
    "register_hf_quantizer",
    "register_sglang_quantization",
    "register_vllm_plugins",
]
