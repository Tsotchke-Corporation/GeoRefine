"""Unified `georefine-runtime` package for stock vLLM, SGLang, mlx-lm, and transformers."""
from __future__ import annotations

from typing import Any

__version__ = "3.8.3"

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
from georefine_runtime.pack_qwen4_facet_to_glcu import (
    estimate_qwen4_35b_glcu_disk_bytes,
    pack_qwen4_facet_to_glcu,
)
from georefine_runtime.qwen4_facet_torch import (
    FacetBW16Linear,
    FacetBW16MoE,
    MmapQ8PLEEmbeddingTorch,
    detect_facet_repo_format,
    load_facet_model,
    load_facet_safetensors_weights_into_model,
    pack_bw16_pack6_moe_torch,
    pack_bw16_pack6_torch,
    unpack_bw16_pack6_batched,
    unpack_bw16_pack6_to_tensor,
)
from georefine_runtime.sglang_adapter import (
    GeoRefineClearE4M8SGLangConfig,
    GeoRefineFacetBW16SGLangConfig,
    GeoRefineSGLangQuantConfig,
    register_sglang_quantization,
)
from georefine_runtime.vllm_facet_bw16_plugin import (
    FacetBW16FusedMoEMethod,
    FacetQuantizedLMHeadMethod,
    FacetQuantizedLMHeadSlot,
    GeoRefineFacetBW16VLLMConfig,
    GeoRefineFacetGLCUModelLoader,
    GeoRefineFacetModelLoader,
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
    "FacetBW16FusedMoEMethod",
    "FacetBW16Linear",
    "FacetBW16MoE",
    "FacetQuantizedLMHeadMethod",
    "FacetQuantizedLMHeadSlot",
    "GeoRefineClearE4M8SGLangConfig",
    "GeoRefineClearE4M8VLLMConfig",
    "GeoRefineFacetBW16SGLangConfig",
    "GeoRefineFacetBW16VLLMConfig",
    "GeoRefineFacetGLCUModelLoader",
    "GeoRefineFacetModelLoader",
    "GeoRefineHfQuantizationConfig",
    "GeoRefineHfQuantizer",
    "GeoRefineLinearTorch",
    "GeoRefineSGLangQuantConfig",
    "MmapQ8PLEEmbeddingTorch",
    "__version__",
    "convert_mlx_model_to_georefine",
    "detect_facet_repo_format",
    "estimate_qwen4_35b_glcu_disk_bytes",
    "load_facet_model",
    "load_facet_safetensors_weights_into_model",
    "pack_bw16_pack6_moe_torch",
    "pack_bw16_pack6_torch",
    "pack_qwen4_facet_to_glcu",
    "register_all",
    "register_hf_quantizer",
    "register_sglang_quantization",
    "register_vllm_plugins",
    "unpack_bw16_pack6_batched",
    "unpack_bw16_pack6_to_tensor",
]
