"""Out-of-tree vLLM Quantization & Direct `.glcu` Loader Plugin for Selenite-Facet (`georefine_facet_bw16`).

Implements Tsotchke Research's ADR-0004 direct compressed serving path for `GLC-UNI1` (`.glcu`)
archives containing Barnes-Wall Lambda_16 (`bw16_gsr64`, BiIP GSR-64 or QAT GSR-64) language
matrices alongside bit-exact `bf16` norms, embeddings, GDN projections, and vision tensors:

  - `GLCUniArchiveReader`:
      Reads `glc_uni_index.json` + `.glcu` container directly, decodes `GLC-UNI1` frames
      (`coder_id=0` raw / bit-packed, `coder_id=1` const, `coder_id=2` palette4, `coder_id=3`
      16-lane rANS, `flags & 1` raw passthrough, zigzag inverse, FP16 scale & BF16 bit-struct
      reassembly) via `libglc_uni_core` (with bit-exact pure-Python fallback) and packs
      `bw16_gsr64` into VRAM-resident LMAX=12 canonical Huffman (`bw16_huff`, ~5.5 bpw).
  - `FacetBW16HuffLinearMethod` + `GeoRefineFacetBW16VLLMConfig` (`georefine_facet_bw16`):
      Never materializes dense `(out_features, in_features)` BF16 weights on GPU. Supports both
      single projections (`out_proj`, `o_proj`, `down_proj`, `in_proj_qkv`, `in_proj_z`) and
      vLLM fused projections (`qkv_proj`, `gate_up_proj`, `in_proj_qkvz`) with exact BiIP
      sequency-ordered Walsh-Hadamard (`H_ip`, `seed_in`, `seed_out`, `gsr_diag`, `COVOL=2^(3/4)`)
      and standard GSR-64 QAT (`H_64`, `gsr_diag`) transforms.
      Multi-backend dispatch:
        * NVIDIA CUDA (`sm_80/86/89/90/120`) / AMD ROCm HIP (`libglc_uni_cuda.so` / `libglc_uni_hip.so`):
            - `M <= 4`: `glc_uni_gpu_launch_bw16_huff_splitk_lowrank_bf16_gemv`
            - `M >= 5`: `glc_uni_gpu_launch_bw16_huff_tiled_bf16_gemm`
        * x86_64 / ARM64 CPU with `libglc_uni_core`:
            - `glc_uni_fused_gemv_bw16_huff_gsr64` (zero dense weight materialization)
        * Apple Silicon MPS / Metal & pure-PyTorch reference fallback:
            - Exact dequant + `F.linear` on target device so it never fails on macOS or CPU-only boxes.
  - `GeoRefineFacetGLCUModelLoader` (`load_format="georefine_facet_glcu"`):
      Streams `.glcu` weights directly into vLLM models (also auto-dispatched when
      `glc_uni_index.json` is detected).
"""
from __future__ import annotations

import ctypes
import functools
import hashlib
import importlib
import json
import math
import os
import struct
import sys
import zlib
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
FACET_BW16_QUANT_NAME = "georefine_facet_bw16"
FACET_QUANT_NAME = "georefine_facet"
FACET_GLCU_LOAD_FORMAT = "georefine_facet_glcu"
FACET_LOAD_FORMAT = "georefine_facet"
GLC_UNI_INDEX_FILENAME = "glc_uni_index.json"
GLC_UNI_MAGIC = b"GLC-UNI1"
BW16_COVOL = float(2.0 ** 0.75)  # Barnes-Wall Lambda_16 covolume^(1/16) = 2^(12/16)
BW16_HUFF_LMAX = 12
BW16_SPLIT_K = 8
LM_HEAD_QUANT_GROUP_SIZE = 64
LM_HEAD_QUANT_CHUNK_ROWS = 8192


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return raw.strip().lower() in ("1", "true", "yes")


def _get_lm_head_quant_mode() -> str:
    raw = os.environ.get("GEOREFINE_FACET_LM_HEAD_QUANT", "none").strip().lower()
    if raw in ("", "none", "0", "false", "off"):
        return "none"
    if raw in ("q8", "int8"):
        return "q8"
    if raw in ("q4", "int4"):
        return "q4"
    raise ValueError(
        f"Unsupported GEOREFINE_FACET_LM_HEAD_QUANT={raw!r}; expected one of 'none', 'q8', 'q4'"
    )

# 32-entry RM(1,4) first-order Reed-Muller codeword masks (exact parity with glc_uni_core.c)
RM14_MASKS_U16 = np.array(
    [
        0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
        0xFF00, 0x55AA, 0x33CC, 0x9966, 0x0FF0, 0xA55A, 0xC33C, 0x6996,
        0xFFFF, 0x5555, 0x3333, 0x9999, 0x0F0F, 0xA5A5, 0xC3C3, 0x6969,
        0x00FF, 0xAA55, 0xCC33, 0x6699, 0xF00F, 0x5AA5, 0x3CC3, 0x9669,
    ],
    dtype=np.uint16,
)

# Default fused module constituent mapping (vLLM Qwen3.5/3.8 + Llama/Qwen2/3 conventions)
DEFAULT_FUSED_PROJECTION_MAP: dict[str, tuple[str, ...]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
}

DEFAULT_EXCLUDED_BW16_SUBSTRINGS: tuple[str, ...] = (
    "embed_tokens",
    "lm_head",
    "visual.",
    "model.visual",
    "mtp.",
    "in_proj_ba",
    "in_proj_a",
    "in_proj_b",
    "conv1d",
    "norm",
    "dt_bias",
    "A_log",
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


_VLLMFusedMoE: Any = None
_VLLMRoutedExperts: Any = None
FusedMoEMethodBase: Any = None
VLLM_FUSED_MOE_AVAILABLE = False

for _mod_name in (
    "vllm.model_executor.layers.fused_moe.fused_moe_method_base",
    "vllm.model_executor.layers.fused_moe.layer",
    "vllm.model_executor.layers.fused_moe",
):
    try:  # pragma: no cover - optional vLLM FusedMoEMethodBase across vLLM 0.8-0.36+
        _m = __import__(_mod_name, fromlist=["FusedMoEMethodBase"])
        if hasattr(_m, "FusedMoEMethodBase"):
            FusedMoEMethodBase = getattr(_m, "FusedMoEMethodBase")
            VLLM_FUSED_MOE_AVAILABLE = True
            break
    except ImportError:
        continue

for _mod_name in (
    "vllm.model_executor.layers.fused_moe.layer",
    "vllm.model_executor.layers.fused_moe",
):
    try:  # pragma: no cover
        _m = __import__(_mod_name, fromlist=["FusedMoE"])
        if hasattr(_m, "FusedMoE"):
            _VLLMFusedMoE = getattr(_m, "FusedMoE")
            break
    except ImportError:
        continue

try:  # pragma: no cover - vLLM 0.36 nightly RoutedExperts (FusedMoEFactory)
    from vllm.model_executor.layers.fused_moe.routed_experts import (
        RoutedExperts as _VLLMRoutedExperts,
    )
except ImportError:
    _VLLMRoutedExperts = None

if FusedMoEMethodBase is None:
    class FusedMoEMethodBase(QuantizeMethodBase):  # type: ignore[no-redef]
        def __init__(self, moe: Any = None) -> None:
            self.moe = moe

        def get_fused_moe_quant_config(self, layer: nn.Module) -> Any:
            return None

        @abstractmethod
        def create_weights(
            self,
            layer: nn.Module,
            num_experts: int,
            hidden_size: int,
            intermediate_size_per_partition: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs: Any,
        ) -> None:
            raise NotImplementedError

        @abstractmethod
        def apply(self, layer: nn.Module, x: torch.Tensor, router_logits: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            raise NotImplementedError


try:  # pragma: no cover - optional vLLM SharedFusedMoE (vLLM 0.11+ / 0.36 nightly)
    from vllm.model_executor.layers.fused_moe.shared_fused_moe import (
        SharedFusedMoE as _VLLMSharedFusedMoE,
    )
except ImportError:
    try:  # pragma: no cover
        from vllm.model_executor.layers.fused_moe.layer import (  # type: ignore[no-redef]
            SharedFusedMoE as _VLLMSharedFusedMoE,
        )
    except ImportError:
        _VLLMSharedFusedMoE = None  # type: ignore[assignment]


_FUSED_MOE_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "FusedMoE",
        "SharedFusedMoE",
        "RoutedExperts",
        "Qwen4MoeExperts",
        "Qwen3MoeExperts",
        "Qwen3_5MoeExperts",
    }
)


def _is_fused_moe_layer(layer: nn.Module) -> bool:
    """Return True if `layer` is a vLLM `FusedMoE` / `SharedFusedMoE` / `RoutedExperts` or Qwen MoE experts container."""
    if _VLLMFusedMoE is not None and isinstance(layer, _VLLMFusedMoE):
        return True
    if _VLLMSharedFusedMoE is not None and isinstance(layer, _VLLMSharedFusedMoE):
        return True
    if _VLLMRoutedExperts is not None and isinstance(layer, _VLLMRoutedExperts):
        return True
    for cls in type(layer).__mro__:
        cname = cls.__name__
        if cname in _FUSED_MOE_CLASS_NAMES or cname.endswith("FusedMoE"):
            return True
    return hasattr(layer, "moe_config")


# ---------------------------------------------------------------------------
# Native C17 & CUDA/HIP library discovery (all platforms)
# ---------------------------------------------------------------------------
def _is_dir_safe(p: Path) -> bool:
    try:
        return p.is_dir()
    except OSError:
        return False


def _is_file_safe(p: Path) -> bool:
    try:
        return p.is_file()
    except OSError:
        return False


def _candidate_lib_dirs() -> list[Path]:
    dirs: list[Path] = []
    for env_key in ("GEOREFINE_GLC_UNI_LIB_DIR", "GLC_UNI_LIB_DIR", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        raw = os.environ.get(env_key, "")
        if raw:
            for part in raw.split(os.pathsep):
                if part:
                    p = Path(part)
                    if _is_dir_safe(p) and p not in dirs:
                        dirs.append(p)
    # Check installed georefine_runtime package directory (for wheel/bundle users)
    try:
        gr_mod = importlib.import_module("georefine_runtime")
        gr_file = getattr(gr_mod, "__file__", None)
        if gr_file:
            gr_dir = Path(gr_file).resolve().parent
            for sub in (gr_dir, gr_dir / "lib", gr_dir / "libs", gr_dir.parent):
                if _is_dir_safe(sub) and sub not in dirs:
                    dirs.append(sub)
    except ImportError:
        pass
    # Local module sibling / repo build dirs
    here = Path(__file__).resolve().parent
    for cand in (
        here,
        here / ".build",
        here.parents[2] / "native_codec" / "glc_uni" / "build",
        Path("/home/tyr/bytehole/selenite-facet-runtime/build-glc-uni-cuda"),
    ):
        if _is_dir_safe(cand) and cand not in dirs:
            dirs.append(cand)
    return dirs


def _find_shared_lib(basenames: Sequence[str]) -> Path | None:
    for d in _candidate_lib_dirs():
        for name in basenames:
            p = d / name
            if _is_file_safe(p):
                return p
    return None


@functools.lru_cache(maxsize=2)
def load_glc_uni_core_lib(explicit_path: str | None = None) -> ctypes.CDLL | None:
    """Load `libglc_uni_core` (.so / .dylib / .dll) if available; return None if absent."""
    if explicit_path:
        lib_path: Path | None = Path(explicit_path)
        if not lib_path.is_file():
            return None
    else:
        lib_path = _find_shared_lib(
            ("libglc_uni_core.so", "libglc_uni_core.dylib", "glc_uni_core.dll", "libglc_uni_core.dll")
        )
    if lib_path is None:
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError:
        return None

    # Bind C17 core functions
    lib.glc_uni_rans16_decode.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.glc_uni_rans16_decode.restype = ctypes.c_int

    lib.glc_uni_palette4_decode.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.glc_uni_palette4_decode.restype = ctypes.c_int

    lib.glc_uni_bw16_huff_pack_bits.argtypes = [
        ctypes.c_void_p,  # symbols_u8
        ctypes.c_void_p,  # code_arr256 (uint16_t*)
        ctypes.c_void_p,  # len_arr256 (uint8_t*)
        ctypes.c_uint32,  # out_features
        ctypes.c_uint32,  # in_features
        ctypes.c_void_p,  # out_stream
        ctypes.c_size_t,  # out_stream_cap
        ctypes.POINTER(ctypes.c_size_t),  # out_stream_len
        ctypes.c_void_p,  # grp_bit_off (uint32_t*)
    ]
    lib.glc_uni_bw16_huff_pack_bits.restype = ctypes.c_int

    lib.glc_uni_bw16_huff_dequant_f32.argtypes = [
        ctypes.c_void_p,  # huff_stream
        ctypes.c_size_t,  # huff_stream_len
        ctypes.c_void_p,  # grp_bit_off
        ctypes.c_void_p,  # huff_lut
        ctypes.c_void_p,  # cid
        ctypes.c_void_p,  # scales
        ctypes.c_float,   # delta
        ctypes.c_void_p,  # out_w
        ctypes.c_uint32,  # out_features
        ctypes.c_uint32,  # in_features
    ]
    lib.glc_uni_bw16_huff_dequant_f32.restype = ctypes.c_int

    lib.glc_uni_fused_gemv_bw16_huff_gsr64.argtypes = [
        ctypes.c_void_p,  # huff_stream
        ctypes.c_size_t,  # huff_stream_len
        ctypes.c_void_p,  # grp_bit_off
        ctypes.c_void_p,  # huff_lut
        ctypes.c_void_p,  # cid
        ctypes.c_void_p,  # scales
        ctypes.c_float,   # delta
        ctypes.c_void_p,  # x (float*)
        ctypes.c_void_p,  # y (float*)
        ctypes.c_uint32,  # batch
        ctypes.c_uint32,  # out_features
        ctypes.c_uint32,  # in_features
    ]
    lib.glc_uni_fused_gemv_bw16_huff_gsr64.restype = ctypes.c_int

    if hasattr(lib, "glc_uni_bw16_huff_decode_z_i8"):
        lib.glc_uni_bw16_huff_decode_z_i8.argtypes = [
            ctypes.c_void_p,  # huff_stream
            ctypes.c_size_t,  # huff_stream_len
            ctypes.c_void_p,  # grp_bit_off
            ctypes.c_void_p,  # huff_lut
            ctypes.c_void_p,  # out_z (int8*)
            ctypes.c_uint32,  # out_features
            ctypes.c_uint32,  # in_features
        ]
        lib.glc_uni_bw16_huff_decode_z_i8.restype = ctypes.c_int

    if hasattr(lib, "glc_uni_bw16_huff_encode_z_i8"):
        lib.glc_uni_bw16_huff_encode_z_i8.argtypes = [
            ctypes.c_void_p,  # z_codes (int8*)
            ctypes.c_uint32,  # out_features
            ctypes.c_uint32,  # in_features
            ctypes.c_void_p,  # out_stream (uint8*, nullable for size query)
            ctypes.c_size_t,  # out_stream_cap
            ctypes.POINTER(ctypes.c_size_t),  # out_stream_len
            ctypes.c_void_p,  # grp_bit_off (uint32*)
            ctypes.c_void_p,  # out_huff_lut (uint16[4096])
        ]
        lib.glc_uni_bw16_huff_encode_z_i8.restype = ctypes.c_int

    if hasattr(lib, "glc_uni_rans16_encode"):
        lib.glc_uni_rans16_encode.argtypes = [
            ctypes.c_void_p,  # in_syms
            ctypes.c_size_t,  # n
            ctypes.c_void_p,  # out_buf
            ctypes.c_size_t,  # out_cap
            ctypes.POINTER(ctypes.c_size_t),  # out_len
        ]
        lib.glc_uni_rans16_encode.restype = ctypes.c_int

    return lib


@functools.lru_cache(maxsize=2)
def load_glc_uni_cuda_lib(explicit_path: str | None = None) -> ctypes.CDLL | None:
    """Load `libglc_uni_cuda` (CUDA or ROCm/HIP) if available; return None if absent."""
    if explicit_path:
        lib_path: Path | None = Path(explicit_path)
        if not lib_path.is_file():
            return None
    else:
        lib_path = _find_shared_lib(
            ("libglc_uni_cuda.so", "libglc_uni_hip.so", "glc_uni_cuda.dll", "libglc_uni_cuda.dll")
        )
    if lib_path is None:
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError:
        return None

    lib.glc_uni_gpu_launch_bw16_huff_splitk_lowrank_bf16_gemv.argtypes = [
        ctypes.c_void_p,  # d_hs
        ctypes.c_uint32,  # slen
        ctypes.c_void_p,  # d_goff
        ctypes.c_void_p,  # d_hlut
        ctypes.c_void_p,  # d_cid
        ctypes.c_void_p,  # d_scales
        ctypes.c_float,   # delta
        ctypes.c_void_p,  # d_lr_u
        ctypes.c_void_p,  # d_lr_v
        ctypes.c_uint32,  # rank
        ctypes.c_float,   # lr_scale
        ctypes.c_void_p,  # d_x_bf16
        ctypes.c_void_p,  # d_y_bf16
        ctypes.c_void_p,  # d_splitk_buf
        ctypes.c_void_p,  # d_lr_tmp
        ctypes.c_uint32,  # batch
        ctypes.c_uint32,  # out_features
        ctypes.c_uint32,  # in_features
        ctypes.c_void_p,  # stream
    ]
    lib.glc_uni_gpu_launch_bw16_huff_splitk_lowrank_bf16_gemv.restype = ctypes.c_int

    lib.glc_uni_gpu_launch_bw16_huff_tiled_bf16_gemm.argtypes = [
        ctypes.c_void_p,  # d_hs
        ctypes.c_uint32,  # slen
        ctypes.c_void_p,  # d_goff
        ctypes.c_void_p,  # d_hlut
        ctypes.c_void_p,  # d_cid
        ctypes.c_void_p,  # d_scales
        ctypes.c_float,   # delta
        ctypes.c_void_p,  # d_x_bf16
        ctypes.c_void_p,  # d_y_bf16
        ctypes.c_uint32,  # batch
        ctypes.c_uint32,  # out_features
        ctypes.c_uint32,  # in_features
        ctypes.c_void_p,  # stream
    ]
    lib.glc_uni_gpu_launch_bw16_huff_tiled_bf16_gemm.restype = ctypes.c_int

    if hasattr(lib, "glc_uni_gpu_launch_bw16_pack6_bf16_gemv"):
        lib.glc_uni_gpu_launch_bw16_pack6_bf16_gemv.argtypes = [
            ctypes.c_void_p,  # d_p0
            ctypes.c_void_p,  # d_p1
            ctypes.c_void_p,  # d_p2
            ctypes.c_void_p,  # d_cid
            ctypes.c_void_p,  # d_scales
            ctypes.c_float,   # delta
            ctypes.c_void_p,  # d_esc_row_ptr
            ctypes.c_void_p,  # d_esc_col
            ctypes.c_void_p,  # d_esc_z
            ctypes.c_void_p,  # d_x_bf16
            ctypes.c_void_p,  # d_y_bf16
            ctypes.c_uint32,  # batch
            ctypes.c_uint32,  # out_features
            ctypes.c_uint32,  # in_features
            ctypes.c_void_p,  # stream
        ]
        lib.glc_uni_gpu_launch_bw16_pack6_bf16_gemv.restype = ctypes.c_int

    if hasattr(lib, "glc_uni_gpu_launch_bw16_pack6_dequant_bf16"):
        lib.glc_uni_gpu_launch_bw16_pack6_dequant_bf16.argtypes = [
            ctypes.c_void_p,  # d_p0
            ctypes.c_void_p,  # d_p1
            ctypes.c_void_p,  # d_p2
            ctypes.c_void_p,  # d_cid
            ctypes.c_void_p,  # d_scales
            ctypes.c_float,   # delta
            ctypes.c_void_p,  # d_esc_row_ptr
            ctypes.c_void_p,  # d_esc_col
            ctypes.c_void_p,  # d_esc_z
            ctypes.c_void_p,  # d_out_bf16
            ctypes.c_uint32,  # out_features
            ctypes.c_uint32,  # in_features
            ctypes.c_void_p,  # stream
        ]
        lib.glc_uni_gpu_launch_bw16_pack6_dequant_bf16.restype = ctypes.c_int

    if hasattr(lib, "glc_uni_gpu_launch_uva_embed_bf16"):
        lib.glc_uni_gpu_launch_uva_embed_bf16.argtypes = [
            ctypes.c_void_p,  # h_weight_bf16 (pinned host)
            ctypes.c_void_p,  # d_token_ids (int64 GPU)
            ctypes.c_void_p,  # d_out_bf16 (GPU)
            ctypes.c_uint32,  # n_tokens
            ctypes.c_uint32,  # hidden_dim
            ctypes.c_uint32,  # vocab_size
            ctypes.c_void_p,  # stream
        ]
        lib.glc_uni_gpu_launch_uva_embed_bf16.restype = ctypes.c_int

    if hasattr(lib, "glc_uni_gpu_launch_scale_fwht64_bf16"):
        lib.glc_uni_gpu_launch_scale_fwht64_bf16.argtypes = [
            ctypes.c_void_p,  # d_x_bf16
            ctypes.c_void_p,  # d_pre_scale_bf16 (nullable)
            ctypes.c_void_p,  # d_post_scale_bf16 (nullable)
            ctypes.c_void_p,  # d_bias_bf16 (nullable)
            ctypes.c_void_p,  # d_y_bf16
            ctypes.c_uint32,  # batch
            ctypes.c_uint32,  # dim
            ctypes.c_int,     # is_sequency_t
            ctypes.c_void_p,  # stream
        ]
        lib.glc_uni_gpu_launch_scale_fwht64_bf16.restype = ctypes.c_int

    if hasattr(lib, "glc_uni_gpu_launch_int8_rowwise_bf16_gemv"):
        lib.glc_uni_gpu_launch_int8_rowwise_bf16_gemv.argtypes = [
            ctypes.c_void_p,  # d_w_i8
            ctypes.c_void_p,  # d_row_scale_f32
            ctypes.c_void_p,  # d_bias_bf16 (nullable)
            ctypes.c_void_p,  # d_x_bf16
            ctypes.c_void_p,  # d_y_bf16
            ctypes.c_uint32,  # batch
            ctypes.c_uint32,  # out_features
            ctypes.c_uint32,  # in_features
            ctypes.c_void_p,  # stream
        ]
        lib.glc_uni_gpu_launch_int8_rowwise_bf16_gemv.restype = ctypes.c_int

    return lib


# ---------------------------------------------------------------------------
# GSR-64 & BiIP Hadamard / Sign Primitives
# ---------------------------------------------------------------------------
def _bitrev6(x: int) -> int:
    r = 0
    for _ in range(6):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r


_SEQUENCY_PERM_64 = [_bitrev6(j ^ (j >> 1)) for j in range(64)]


@functools.lru_cache(maxsize=16)
def hadamard_64_sylvester(device_str: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalized 64x64 Sylvester-Hadamard matrix H_64 (symmetric orthogonal, H_64 @ H_64 = I)."""
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]])
    return torch.from_numpy((h / 8.0).astype(np.float32)).to(device=torch.device(device_str), dtype=dtype)


@functools.lru_cache(maxsize=16)
def hadamard_64_sequency(device_str: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalized 64x64 sequency-ordered Walsh-Hadamard matrix H_ip (orthogonal, H_ip @ H_ip.T = I)."""
    h = hadamard_64_sylvester("cpu", torch.float32)
    h_ip = h[:, _SEQUENCY_PERM_64].contiguous()
    return h_ip.to(device=torch.device(device_str), dtype=dtype)


def make_biip_signs(seed: int, n: int) -> np.ndarray:
    """Deterministic +/-1 Rademacher sign vector matching BiIP_GSR64 packer (`np.random.default_rng`)."""
    rng = np.random.default_rng(int(seed))
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=int(n)).astype(np.float32, copy=False)


def apply_block64_mat(x: torch.Tensor, mat64: torch.Tensor) -> torch.Tensor:
    """Apply 64x64 matrix `mat64` on the right to each 64-element block of the last dimension."""
    d = int(x.shape[-1])
    if d % 64 != 0:
        raise ValueError(f"Last dimension must be divisible by 64, got {d}")
    return torch.matmul(x.reshape(*x.shape[:-1], d // 64, 64), mat64).reshape_as(x)


# ---------------------------------------------------------------------------
# Pure-Python Fallbacks for GLC-UNI1 Plane Decoding & Huffman Packing
# ---------------------------------------------------------------------------
def _unpack_bits_lsb(data: bytes, n: int, width_bits: int) -> np.ndarray:
    if width_bits == 8:
        arr = np.frombuffer(data, dtype=np.uint8)
        if arr.size != n:
            raise ValueError(f"RAW width=8 plane length mismatch: got {arr.size}, expected {n}")
        return arr.copy()
    need_bits = n * width_bits
    need_bytes = (need_bits + 7) // 8
    raw = np.frombuffer(data, dtype=np.uint8)
    if raw.size < need_bytes:
        raise ValueError(
            f"RAW width={width_bits} plane truncated: got {raw.size * 8} bits, need {need_bits}"
        )
    if width_bits == 1:
        return np.unpackbits(raw[:need_bytes], bitorder="little")[:n].copy()
    # Chunked unpack in multiples of 8 elements so every chunk aligns on an exact byte boundary
    # (prevents multi-tens-of-GB temporary allocations on 1.27B-element embed/lm_head tensors).
    out = np.empty(n, dtype=np.uint8)
    weights = (1 << np.arange(width_bits, dtype=np.uint8))
    chunk_n = 8_388_608  # exact multiple of 8
    for start in range(0, n, chunk_n):
        end = min(start + chunk_n, n)
        cnt = end - start
        b0 = (start * width_bits) // 8
        b1 = ((end * width_bits) + 7) // 8
        bits = np.unpackbits(raw[b0:b1], bitorder="little")[: cnt * width_bits].reshape(cnt, width_bits)
        # Sum with uint8 (max value <= 127 for width_bits <= 7), zero uint64/uint16 bloat.
        acc = bits[:, 0].copy()
        for bit_i in range(1, width_bits):
            acc |= bits[:, bit_i] << bit_i
        out[start:end] = acc
    return out


def _palette4_decode_py(blob: bytes, n_expected: int) -> np.ndarray:
    if len(blob) < 5:
        raise ValueError("PALETTE4 blob truncated")
    k = blob[0]
    n = struct.unpack_from("<I", blob, 1)[0]
    if n != n_expected:
        raise ValueError(f"PALETTE4 symbol count mismatch: got {n}, expected {n_expected}")
    lut = np.frombuffer(blob, dtype=np.uint8, count=k, offset=5)
    packed = np.frombuffer(blob, dtype=np.uint8, offset=5 + k)
    idx = np.empty(n, dtype=np.uint8)
    idx[0::2] = packed[: (n + 1) // 2] & 0x0F
    if n > 1:
        idx[1::2] = packed[: n // 2] >> 4
    return lut[idx]


def _rans16_decode_py(blob: bytes, n_expected: int) -> np.ndarray:
    """Bit-exact pure-Python fallback for 16-lane interleaved 32-bit byte-rANS (`M=4096, L=2^23`)."""
    if len(blob) < 6:
        raise ValueError("RANS16 blob truncated")
    k = struct.unpack_from("<H", blob, 0)[0]
    n = struct.unpack_from("<I", blob, 2)[0]
    if n != n_expected:
        raise ValueError(f"RANS16 symbol count mismatch: got {n}, expected {n_expected}")
    pos = 6
    freqs = [0] * 256
    for _ in range(k):
        sym = blob[pos]
        freq = struct.unpack_from("<H", blob, pos + 1)[0]
        freqs[sym] = freq
        pos += 3
    cum = [0] * 256
    running = 0
    sym_table = [0] * 4096
    for s in range(256):
        f = freqs[s]
        if f:
            cum[s] = running
            for slot in range(running, running + f):
                sym_table[slot] = s
            running += f
    states = list(struct.unpack_from("<16I", blob, pos))
    pos += 64
    stream = blob[pos:]
    sptr = 0
    out = bytearray(n)
    RANS_L = 1 << 23
    for i in range(n):
        lane = i & 15
        st = states[lane]
        slot = st & 0xFFF
        s = sym_table[slot]
        out[i] = s
        st = freqs[s] * (st >> 12) + (slot - cum[s])
        while st < RANS_L and sptr < len(stream):
            st = (st << 8) | stream[sptr]
            sptr += 1
        states[lane] = st
    return np.frombuffer(bytes(out), dtype=np.uint8).copy()


def _length_limited_huff_lengths(counts: np.ndarray, lmax: int = BW16_HUFF_LMAX) -> dict[int, int]:
    """Build exact length-limited (LMAX=12) canonical Huffman code lengths matching `_glc_uni_serving.py`."""
    present = [int(s) for s in np.nonzero(counts)[0]]
    if not present:
        return {0: 1}
    if len(present) == 1:
        return {present[0]: 1}

    # Build standard Huffman tree with heapq
    import heapq

    heap: list[tuple[int, int, Any]] = []
    uid = 0
    for s in present:
        heapq.heappush(heap, (int(counts[s]), uid, s))
        uid += 1
    while len(heap) > 1:
        c1, _, n1 = heapq.heappop(heap)
        c2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (c1 + c2, uid, (n1, n2)))
        uid += 1

    lengths: dict[int, int] = {}

    def _walk(node: Any, depth: int) -> None:
        if isinstance(node, int):
            lengths[node] = max(1, depth)
        else:
            _walk(node[0], depth + 1)
            _walk(node[1], depth + 1)

    _walk(heap[0][2], 0)

    # Enforce LMAX via Kraft budget repair (exact match with _glc_uni_serving._length_limited_huff_lengths)
    for s in list(lengths.keys()):
        if lengths[s] > lmax:
            lengths[s] = lmax

    budget = 1 << lmax
    kraft = sum(1 << (lmax - l) for l in lengths.values())

    # If over budget, lengthen least-frequent symbols with length < lmax
    by_freq_asc = sorted(present, key=lambda s: (int(counts[s]), -lengths[s]))
    while kraft > budget:
        progressed = False
        for s in by_freq_asc:
            if lengths[s] < lmax:
                old_w = 1 << (lmax - lengths[s])
                lengths[s] += 1
                new_w = 1 << (lmax - lengths[s])
                kraft -= (old_w - new_w)
                progressed = True
                if kraft <= budget:
                    break
        if not progressed:
            raise ValueError(f"Cannot satisfy Kraft inequality for {len(present)} symbols with lmax={lmax}")

    # If strictly under budget, shorten most-frequent symbols where valid
    by_freq_desc = sorted(present, key=lambda s: (-int(counts[s]), lengths[s]))
    while kraft < budget:
        progressed = False
        for s in by_freq_desc:
            if lengths[s] > 1:
                add = 1 << (lmax - lengths[s])
                if kraft + add <= budget:
                    lengths[s] -= 1
                    kraft += add
                    progressed = True
        if not progressed:
            break
    return lengths


def pack_bw16_huff_gsr64(
    z_codes: np.ndarray,
    *,
    lmax: int = BW16_HUFF_LMAX,
    core_lib: ctypes.CDLL | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack `int8[out_features, in_features]` z_codes into per-GSR64-group canonical Huffman.

    Returns `(huff_stream[uint8], grp_bit_off[uint32, (M, K//64)], huff_lut[uint16, (4096,)])`.
    Uses C17 `glc_uni_bw16_huff_pack_bits` when available, with bit-identical Python fallback.
    """
    zc = np.ascontiguousarray(z_codes, dtype=np.int8)
    if zc.ndim != 2:
        raise ValueError(f"z_codes must be 2-D, got shape {zc.shape}")
    out_f, in_f = int(zc.shape[0]), int(zc.shape[1])
    if in_f % 64 != 0:
        raise ValueError(f"in_features must be divisible by 64, got {in_f}")

    u8 = zc.view(np.uint8)
    counts = np.bincount(u8.ravel(), minlength=256)
    lengths = _length_limited_huff_lengths(counts, lmax=lmax)

    ordered = sorted(lengths.items(), key=lambda kv: (kv[1], kv[0]))
    codes: dict[int, tuple[int, int]] = {}
    code_val = 0
    prev_len = 0
    for sym, clen in ordered:
        code_val <<= (clen - prev_len)
        codes[sym] = (code_val, clen)
        code_val += 1
        prev_len = clen

    lut = np.zeros(1 << lmax, dtype=np.uint16)
    for sym, (cval, clen) in codes.items():
        shift = lmax - clen
        lo = cval << shift
        hi = lo + (1 << shift)
        lut[lo:hi] = np.uint16((clen << 8) | (sym & 0xFF))

    n_groups = in_f // 64
    lib = core_lib if core_lib is not None else load_glc_uni_core_lib()
    if lib is not None:
        code_u16 = np.zeros(256, dtype=np.uint16)
        len_u8 = np.zeros(256, dtype=np.uint8)
        for sym, (cv, cl) in codes.items():
            code_u16[sym] = cv
            len_u8[sym] = cl
        flat_u8 = np.ascontiguousarray(u8.ravel(), dtype=np.uint8)
        grp_bit_off = np.empty((out_f, n_groups), dtype=np.uint32)
        needed = ctypes.c_size_t(0)
        rc = lib.glc_uni_bw16_huff_pack_bits(
            flat_u8.ctypes.data,
            code_u16.ctypes.data,
            len_u8.ctypes.data,
            out_f,
            in_f,
            None,
            0,
            ctypes.byref(needed),
            grp_bit_off.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"glc_uni_bw16_huff_pack_bits size query failed with rc={rc}")
        cap = int(needed.value) + 4
        stream_u8 = np.zeros(cap, dtype=np.uint8)
        written = ctypes.c_size_t(0)
        rc = lib.glc_uni_bw16_huff_pack_bits(
            flat_u8.ctypes.data,
            code_u16.ctypes.data,
            len_u8.ctypes.data,
            out_f,
            in_f,
            stream_u8.ctypes.data,
            cap,
            ctypes.byref(written),
            grp_bit_off.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"glc_uni_bw16_huff_pack_bits failed with rc={rc}")
        # Keep +4 guard bytes for safe 24-bit peek on CPU/GPU
        return np.ascontiguousarray(stream_u8[: int(written.value) + 4]), grp_bit_off, lut

    # Pure-Python fallback
    code_arr = np.zeros(256, dtype=np.uint32)
    len_arr = np.zeros(256, dtype=np.uint32)
    for sym, (cv, cl) in codes.items():
        code_arr[sym] = cv
        len_arr[sym] = cl
    flat_u8 = u8.ravel()
    sym_lens = len_arr[flat_u8]
    grp_lens = sym_lens.reshape(out_f * n_groups, 64).sum(axis=1, dtype=np.uint64)
    offsets_1d = np.zeros(out_f * n_groups, dtype=np.uint64)
    if offsets_1d.size > 1:
        np.cumsum(grp_lens[:-1], out=offsets_1d[1:])
    total_bits = int(offsets_1d[-1] + grp_lens[-1]) if offsets_1d.size else 0
    if total_bits >= (1 << 32):
        raise ValueError("Huffman stream exceeds 32-bit bit-offset range for one tensor")
    grp_bit_off = offsets_1d.astype(np.uint32).reshape(out_f, n_groups)

    out_bytes = bytearray((total_bits + 7) // 8 + 4)
    acc = 0
    acc_bits = 0
    out_idx = 0
    c_list = code_arr.tolist()
    l_list = len_arr.tolist()
    for s in flat_u8.tolist():
        cl = l_list[s]
        acc = (acc << cl) | c_list[s]
        acc_bits += cl
        while acc_bits >= 8:
            acc_bits -= 8
            out_bytes[out_idx] = (acc >> acc_bits) & 0xFF
            out_idx += 1
    if acc_bits > 0:
        out_bytes[out_idx] = (acc << (8 - acc_bits)) & 0xFF
    return np.frombuffer(bytes(out_bytes), dtype=np.uint8).copy(), grp_bit_off, lut


def dequant_bw16_huff_f32_py(
    huff_stream: np.ndarray,
    grp_bit_off: np.ndarray,
    huff_lut: np.ndarray,
    cid: np.ndarray,
    scales: np.ndarray,
    delta: float,
    out_features: int,
    in_features: int,
) -> np.ndarray:
    """Exact pure-Python/NumPy dequantizer matching `glc_uni_bw16_huff_dequant_f32`."""
    stream = bytes(huff_stream)
    slen = len(stream)
    lut = huff_lut.tolist()
    goff = grp_bit_off.reshape(out_features, in_features // 64)
    cid_2d = cid.reshape(out_features, in_features // 16)
    sc_2d = scales.reshape(out_features, in_features // 64).astype(np.float32, copy=False)
    n_groups = in_features // 64
    out = np.empty((out_features, in_features), dtype=np.float32)

    for row in range(out_features):
        for g in range(n_groups):
            bpos = int(goff[row, g])
            gs = float(sc_2d[row, g]) * float(delta)
            base_blk = g * 4
            col = g * 64
            for sb in range(4):
                mask = int(RM14_MASKS_U16[int(cid_2d[row, base_blk + sb]) & 31])
                for j in range(16):
                    byte_pos = bpos >> 3
                    bit_off = bpos & 7
                    b0 = stream[byte_pos] if byte_pos < slen else 0
                    b1 = stream[byte_pos + 1] if byte_pos + 1 < slen else 0
                    b2 = stream[byte_pos + 2] if byte_pos + 2 < slen else 0
                    key = ((b0 << 16) | (b1 << 8) | b2) >> (12 - bit_off) & 0xFFF
                    entry = lut[key]
                    z_u8 = entry & 0xFF
                    z_val = z_u8 - 256 if z_u8 >= 128 else z_u8
                    bpos += entry >> 8
                    parity = float((mask >> j) & 1)
                    out[row, col + sb * 16 + j] = (2.0 * float(z_val) + parity) * gs
    return out


# ---------------------------------------------------------------------------
# GLC-UNI1 Archive Reader
# ---------------------------------------------------------------------------
@dataclass
class BW16DecodedTensor:
    name: str
    z_codes: np.ndarray          # int8[M, K]
    cid: np.ndarray              # uint8[M, K//16]
    scales_f16: np.ndarray       # float16[M, K//64]
    delta: float
    gsr_diag: np.ndarray | None  # float32[K]
    basis: str | None
    seed_in: int | None
    seed_out: int | None
    bias: np.ndarray | None = None


@dataclass
class BW16HuffPayload:
    name: str
    huff_stream: np.ndarray      # uint8[...] (empty when pack6_p0 is set)
    grp_bit_off: np.ndarray      # uint32[M, K//64] (empty when pack6_p0 is set)
    huff_lut: np.ndarray         # uint16[4096] (empty when pack6_p0 is set)
    cid: np.ndarray              # uint8[M, K//16]
    scales_f32: np.ndarray | None  # float32[M, K//64] (None in BiIP mode where shared ones are used)
    delta_kernel: float          # delta / COVOL in BiIP mode, else delta
    in_scale: np.ndarray         # float32[K]: di / s_in (BiIP) or 1 / s_in (QAT)
    out_scale: np.ndarray | None # float32[M]: do * sc_row (BiIP) or None (QAT)
    is_biip: bool
    out_features: int
    in_features: int
    bias: np.ndarray | None = None
    pack6_p0: np.ndarray | None = None       # uint32[M, K//16]
    pack6_p1: np.ndarray | None = None       # uint32[M, K//16]
    pack6_p2: np.ndarray | None = None       # uint32[M, K//16]
    esc_row_ptr: np.ndarray | None = None    # int32[M+1]
    esc_col: np.ndarray | None = None        # uint16[nnz]
    esc_z: np.ndarray | None = None          # int8[nnz]
    scales_f16: np.ndarray | None = None     # float16[M, K//64] when GEOREFINE_FACET_SCALES_F16=1


def pack_bw16_pack6(
    z_codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Bit-exact 6-bit SoA packer for BW16 z_codes with rare CSR escapes (|z| > 31)."""
    z = np.ascontiguousarray(z_codes, dtype=np.int8)
    M, K = int(z.shape[0]), int(z.shape[1])
    esc_mask = (z < -31) | (z > 31)
    q = (np.where(esc_mask, 0, z).astype(np.int32) + 32).reshape(M, K // 16, 16).astype(np.uint32)
    p0 = (
        q[..., 0]
        | (q[..., 1] << 6)
        | (q[..., 2] << 12)
        | (q[..., 3] << 18)
        | (q[..., 4] << 24)
        | ((q[..., 5] & 3) << 30)
    ).astype(np.uint32)
    p1 = (
        (q[..., 5] >> 2)
        | (q[..., 6] << 4)
        | (q[..., 7] << 10)
        | (q[..., 8] << 16)
        | (q[..., 9] << 22)
        | ((q[..., 10] & 15) << 28)
    ).astype(np.uint32)
    p2 = (
        (q[..., 10] >> 4)
        | (q[..., 11] << 2)
        | (q[..., 12] << 8)
        | (q[..., 13] << 14)
        | (q[..., 14] << 20)
        | (q[..., 15] << 26)
    ).astype(np.uint32)
    rows, cols = np.nonzero(esc_mask)
    if rows.size > 0:
        esc_counts = np.bincount(rows, minlength=M)
        esc_row_ptr = np.zeros(M + 1, dtype=np.int32)
        np.cumsum(esc_counts, out=esc_row_ptr[1:])
        esc_col = cols.astype(np.uint16)
        esc_z = z[rows, cols].astype(np.int8)
        return p0, p1, p2, esc_row_ptr, esc_col, esc_z
    return p0, p1, p2, None, None, None


class GLCUniArchiveReader:
    """Direct reader for `georefine.glc_uni.checkpoint.v1` (`glc_uni_index.json` + `.glcu`)."""

    def __init__(
        self,
        model_dir: Path | str,
        *,
        core_lib: ctypes.CDLL | None = None,
        verify_tensor_sha256: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.index_path = self.model_dir / GLC_UNI_INDEX_FILENAME
        if not self.index_path.is_file():
            raise FileNotFoundError(f"Missing {GLC_UNI_INDEX_FILENAME} in {self.model_dir}")
        self.manifest: dict[str, Any] = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.blob_path = self.model_dir / str(self.manifest["blob_file"])
        if not self.blob_path.is_file():
            raise FileNotFoundError(f"Missing GLC-UNI1 blob file: {self.blob_path}")
        self.tensors: dict[str, dict[str, Any]] = dict(self.manifest.get("tensors") or {})
        self.core_lib = core_lib if core_lib is not None else load_glc_uni_core_lib()
        self.verify_tensor_sha256 = bool(verify_tensor_sha256)

    def verify_manifest_identity(self) -> bool:
        """Verify `archive_identity_sha256` against canonical manifest JSON (fail-closed)."""
        expected = self.manifest.get("archive_identity_sha256")
        if not expected:
            return True
        bound = {k: v for k, v in self.manifest.items() if k != "archive_identity_sha256"}
        actual = hashlib.sha256(
            json.dumps(bound, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        if actual != expected:
            raise ValueError(f"GLC-UNI1 archive_identity_sha256 mismatch: {actual} != {expected}")
        return True

    def verify_shards_sha256(self) -> bool:
        """Verify streaming SHA-256 of every `.glcu` shard listed in `manifest['shard_sha256']` (fail-closed)."""
        shard_hashes = self.manifest.get("shard_sha256")
        if not isinstance(shard_hashes, Mapping) or not shard_hashes:
            return True
        for sname, expected in shard_hashes.items():
            sp = self.model_dir / str(sname)
            if not sp.is_file():
                raise FileNotFoundError(f"Missing GLC-UNI1 shard file: {sp}")
            h = hashlib.sha256()
            with sp.open("rb") as sf:
                while True:
                    chunk = sf.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    h.update(chunk)
            actual = h.hexdigest()
            if actual != str(expected):
                raise ValueError(f"GLC-UNI1 shard SHA-256 mismatch on {sname!r}: {actual} != {expected}")
        return True

    def _decode_plane(self, pb: bytes, coder_id: int, width_bits: int, n_expected: int) -> np.ndarray:
        if coder_id == 0:
            if width_bits == 8:
                arr = np.frombuffer(pb, dtype=np.uint8)
                if arr.size != n_expected:
                    raise ValueError(f"RAW plane size mismatch: {arr.size} != {n_expected}")
                return arr.copy()
            n = struct.unpack_from("<I", pb, 0)[0]
            if n != n_expected:
                raise ValueError(f"RAW bit-packed count mismatch: {n} != {n_expected}")
            return _unpack_bits_lsb(pb[4:], n, width_bits)
        if coder_id == 1:
            n = struct.unpack_from("<I", pb, 0)[0]
            if n != n_expected:
                raise ValueError(f"CONST plane count mismatch: {n} != {n_expected}")
            return np.full(n, pb[4], dtype=np.uint8)
        if coder_id == 2:
            if self.core_lib is not None:
                out = np.empty(n_expected, dtype=np.uint8)
                out_n = ctypes.c_size_t(0)
                rc = self.core_lib.glc_uni_palette4_decode(
                    pb, len(pb), out.ctypes.data, n_expected, ctypes.byref(out_n)
                )
                if rc != 0 or out_n.value != n_expected:
                    raise ValueError(f"glc_uni_palette4_decode failed: rc={rc}, out={out_n.value}/{n_expected}")
                return out
            return _palette4_decode_py(pb, n_expected)
        if coder_id == 3:
            if self.core_lib is not None:
                out = np.empty(n_expected, dtype=np.uint8)
                out_n = ctypes.c_size_t(0)
                rc = self.core_lib.glc_uni_rans16_decode(
                    pb, len(pb), out.ctypes.data, n_expected, ctypes.byref(out_n)
                )
                if rc != 0 or out_n.value != n_expected:
                    raise ValueError(f"glc_uni_rans16_decode failed: rc={rc}, out={out_n.value}/{n_expected}")
                return out
            return _rans16_decode_py(pb, n_expected)
        raise ValueError(f"Unsupported GLC-UNI1 coder_id={coder_id}")

    def shard_path_for(self, ent: Mapping[str, Any]) -> Path:
        sf = ent.get("shard_file")
        if sf:
            return self.model_dir / str(sf)
        return self.blob_path

    def _read_frame(self, fh: Any, ent: dict[str, Any]) -> tuple[int, dict[str, Any], bytes]:
        fh.seek(int(ent["offset"]))
        chunk = fh.read(int(ent["nbytes"]))
        if len(chunk) < 14:
            raise ValueError("Truncated GLC-UNI1 frame")
        magic, ver, flags, hdr_len = struct.unpack("<8sBBI", chunk[:14])
        if magic != GLC_UNI_MAGIC or ver != 1:
            raise ValueError(f"Invalid GLC-UNI1 header: magic={magic!r}, ver={ver}")
        hdr_bytes = chunk[14 : 14 + hdr_len]
        if flags & 2:
            hdr_bytes = zlib.decompress(hdr_bytes)
        meta = json.loads(hdr_bytes.decode("utf-8"))
        body = chunk[14 + hdr_len :]
        return flags, meta, body

    def decode_torch_tensor(self, name: str, *, fh: Any = None) -> torch.Tensor:
        """Decode a `kind='torch_tensor'` entry bit-exact to a CPU `torch.Tensor`."""
        ent = self.tensors[name]
        if ent.get("kind") != "torch_tensor":
            raise ValueError(f"Tensor {name!r} is kind={ent.get('kind')!r}, not 'torch_tensor'")

        shard_p = self.shard_path_for(ent)
        own_fh = fh is None or shard_p != self.blob_path
        if own_fh:
            fh = shard_p.open("rb")
        try:
            flags, meta, body = self._read_frame(fh, ent)
        finally:
            if own_fh:
                fh.close()

        dtype_name = str(ent.get("dtype", "bfloat16"))
        torch_dtype = getattr(torch, dtype_name)
        shape = tuple(int(d) for d in ent["shape"])

        if (flags & 1) or "planes" not in meta:
            raw_bytes = body
        else:
            spec = meta["spec"]
            spec_name = spec.get("name", "")
            n_rec = int(meta["layout"]["n_records"])
            pos = 0
            decoded: dict[str, np.ndarray] = {}
            for p in meta["planes"]:
                pb = body[pos : pos + int(p["nbytes"])]
                pos += int(p["nbytes"])
                decoded[p["name"]] = self._decode_plane(pb, int(p["coder_id"]), int(p["width_bits"]), n_rec)

            if spec_name == "bf16":
                # Chunked in-place assembly avoids ~20+ GiB of temporary copies on 1.27B-element tables.
                u16 = np.empty(n_rec, dtype=np.uint16)
                man = decoded.pop("man")
                exp = decoded.pop("exp")
                sgn = decoded.pop("sign")
                chunk_n = 16_777_216
                for start in range(0, n_rec, chunk_n):
                    end = min(start + chunk_n, n_rec)
                    c = man[start:end].astype(np.uint16)
                    c |= exp[start:end].astype(np.uint16) << 7
                    c |= sgn[start:end].astype(np.uint16) << 15
                    u16[start:end] = c
                del man, exp, sgn, decoded
                if self.verify_tensor_sha256:
                    expected_sha = meta.get("source_sha256") or ent.get("source_sha256")
                    if expected_sha:
                        actual_sha = hashlib.sha256(u16.view(np.uint8)).hexdigest()
                        if actual_sha != expected_sha:
                            raise ValueError(f"SHA-256 mismatch on {name!r}: {actual_sha} != {expected_sha}")
                return torch.from_numpy(u16).view(torch_dtype).reshape(shape)
            elif spec_name == "fp16":
                u16 = (
                    decoded["man::b0"].astype(np.uint16)
                    | (decoded["man::b1"].astype(np.uint16) << 8)
                    | (decoded["exp"].astype(np.uint16) << 10)
                    | (decoded["sign"].astype(np.uint16) << 15)
                )
                raw_bytes = u16.tobytes()
            else:
                # Generic bit_struct reassembly using spec["bit_fields"]
                rec_bits = int(spec.get("record_bits", 16))
                out_dtype = np.uint16 if rec_bits == 16 else (np.uint32 if rec_bits == 32 else np.uint8)
                acc = np.zeros(n_rec, dtype=out_dtype)
                for bf in spec.get("bit_fields", []):
                    fname = bf["name"]
                    boff = int(bf["bit_offset"])
                    bw = int(bf["bit_width"])
                    if fname in decoded:
                        acc |= decoded[fname].astype(out_dtype) << boff
                    else:
                        # Multi-byte field split as fname::b0, fname::b1, ...
                        cur_shift = boff
                        bidx = 0
                        while f"{fname}::b{bidx}" in decoded:
                            acc |= decoded[f"{fname}::b{bidx}"].astype(out_dtype) << cur_shift
                            cur_shift += 8
                            bidx += 1
                raw_bytes = acc.tobytes()

        if self.verify_tensor_sha256:
            expected_sha = meta.get("source_sha256") or ent.get("source_sha256")
            if expected_sha:
                actual_sha = hashlib.sha256(raw_bytes).hexdigest()
                if actual_sha != expected_sha:
                    raise ValueError(f"SHA-256 mismatch on {name!r}: {actual_sha} != {expected_sha}")

        buf = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
        return buf.view(torch_dtype).reshape(shape).contiguous()

    def decode_bw16_raw(self, name: str, *, fh: Any = None) -> BW16DecodedTensor:
        """Decode a `kind='bw16_gsr64'` entry to `(z_codes, cid, scales_f16, metadata)`."""
        ent = self.tensors[name]
        if ent.get("kind") != "bw16_gsr64":
            raise ValueError(f"Tensor {name!r} is kind={ent.get('kind')!r}, not 'bw16_gsr64'")

        shard_p = self.shard_path_for(ent)
        own_fh = fh is None or shard_p != self.blob_path
        if own_fh:
            fh = shard_p.open("rb")
        try:
            flags, meta, body = self._read_frame(fh, ent)
        finally:
            if own_fh:
                fh.close()

        M, K = int(ent["shape"][0]), int(ent["shape"][1])
        pos = 0
        planes: dict[str, np.ndarray] = {}
        for p in meta["planes"]:
            pb = body[pos : pos + int(p["nbytes"])]
            pos += int(p["nbytes"])
            base_name = p["name"].split("/")[0]
            p_shape = meta["layout"]["planes"][base_name]["shape"]
            n_exp = int(np.prod(p_shape))
            arr = self._decode_plane(pb, int(p["coder_id"]), int(p["width_bits"]), n_exp)
            if p.get("transform") == "zigzag":
                arr = ((arr >> 1) ^ (-(arr & 1).astype(np.int16))).astype(np.int8)
            planes[p["name"]] = arr

        z_codes = np.ascontiguousarray(planes["z_codes"].view(np.int8).reshape(M, K))
        cid = np.ascontiguousarray(planes["cid"].reshape(M, K // 16), dtype=np.uint8)
        sc_u16 = (
            planes["scales/sc_man::b0"].astype(np.uint16)
            | (planes["scales/sc_man::b1"].astype(np.uint16) << 8)
            | (planes["scales/sc_exp"].astype(np.uint16) << 10)
            | (planes["scales/sc_sign"].astype(np.uint16) << 15)
        )
        scales_f16 = np.ascontiguousarray(sc_u16.view(np.float16).reshape(M, K // 64))

        if self.verify_tensor_sha256:
            expected_sha = meta.get("source_sha256") or ent.get("source_sha256")
            if expected_sha:
                h = hashlib.sha256()
                h.update(z_codes.tobytes())
                h.update(cid.tobytes())
                h.update(sc_u16.tobytes())
                actual_sha = h.hexdigest()
                if actual_sha != expected_sha:
                    raise ValueError(f"SHA-256 mismatch on BW16 tensor {name!r}: {actual_sha} != {expected_sha}")

        gsr_diag = (
            np.asarray(ent["gsr_diag"], dtype=np.float32) if ent.get("gsr_diag") is not None else None
        )
        bias = np.asarray(ent["bias"], dtype=np.float32) if ent.get("bias") is not None else None
        return BW16DecodedTensor(
            name=name,
            z_codes=z_codes,
            cid=cid,
            scales_f16=scales_f16,
            delta=float(ent.get("delta", 1.0)),
            gsr_diag=gsr_diag,
            basis=ent.get("basis"),
            seed_in=int(ent["seed_in"]) if ent.get("seed_in") is not None else None,
            seed_out=int(ent["seed_out"]) if ent.get("seed_out") is not None else None,
            bias=bias,
        )

    def decode_bw16_to_huff(
        self, name: str, *, fh: Any = None, scales_f16: bool | None = None
    ) -> BW16HuffPayload:
        """Decode a `bw16_gsr64` entry and immediately pack into VRAM-ready `BW16HuffPayload`."""
        dec = self.decode_bw16_raw(name, fh=fh)
        M, K = int(dec.z_codes.shape[0]), int(dec.z_codes.shape[1])
        huff_stream, grp_bit_off, huff_lut = pack_bw16_huff_gsr64(dec.z_codes, core_lib=self.core_lib)

        inv_diag = (
            (1.0 / np.where(np.abs(dec.gsr_diag) < 1e-6, 1.0, dec.gsr_diag)).astype(np.float32)
            if dec.gsr_diag is not None
            else np.ones(K, dtype=np.float32)
        )

        use_f16_scales = _env_flag("GEOREFINE_FACET_SCALES_F16") if scales_f16 is None else bool(scales_f16)
        is_biip = dec.seed_in is not None and dec.seed_out is not None
        scales_f16_arr: np.ndarray | None = None
        if is_biip:
            di = make_biip_signs(dec.seed_in, K)  # type: ignore[arg-type]
            do = make_biip_signs(dec.seed_out, M)  # type: ignore[arg-type]
            in_scale = (di * inv_diag).astype(np.float32)
            # In BiIP_GSR64, scales[:, 0] = s_out * step belongs OUTSIDE H_ip_out.
            sc_row = dec.scales_f16[:, 0].astype(np.float32)
            out_scale = (do * sc_row).astype(np.float32)
            scales_f32: np.ndarray | None = None
            delta_kernel = float(dec.delta) / BW16_COVOL
        else:
            in_scale = inv_diag
            out_scale = None
            if use_f16_scales:
                scales_f32 = None
                scales_f16_arr = np.ascontiguousarray(dec.scales_f16, dtype=np.float16)
            else:
                scales_f32 = dec.scales_f16.astype(np.float32)
            delta_kernel = float(dec.delta)

        return BW16HuffPayload(
            name=name,
            huff_stream=huff_stream,
            grp_bit_off=grp_bit_off,
            huff_lut=huff_lut,
            cid=dec.cid,
            scales_f32=scales_f32,
            delta_kernel=delta_kernel,
            in_scale=in_scale,
            out_scale=out_scale,
            is_biip=is_biip,
            out_features=M,
            in_features=K,
            bias=dec.bias,
            scales_f16=scales_f16_arr,
        )

    def decode_bw16_to_pack6(
        self, name: str, *, fh: Any = None, scales_f16: bool | None = None
    ) -> BW16HuffPayload:
        """Decode a `bw16_gsr64` entry into bit-exact coalesced 6-bit SoA + rare CSR escape payload."""
        dec = self.decode_bw16_raw(name, fh=fh)
        M, K = int(dec.z_codes.shape[0]), int(dec.z_codes.shape[1])
        p0, p1, p2, esc_row_ptr, esc_col, esc_z = pack_bw16_pack6(dec.z_codes)

        inv_diag = (
            (1.0 / np.where(np.abs(dec.gsr_diag) < 1e-6, 1.0, dec.gsr_diag)).astype(np.float32)
            if dec.gsr_diag is not None
            else np.ones(K, dtype=np.float32)
        )
        use_f16_scales = _env_flag("GEOREFINE_FACET_SCALES_F16") if scales_f16 is None else bool(scales_f16)
        is_biip = dec.seed_in is not None and dec.seed_out is not None
        scales_f16_arr: np.ndarray | None = None
        if is_biip:
            di = make_biip_signs(dec.seed_in, K)  # type: ignore[arg-type]
            do = make_biip_signs(dec.seed_out, M)  # type: ignore[arg-type]
            in_scale = (di * inv_diag).astype(np.float32)
            sc_row = dec.scales_f16[:, 0].astype(np.float32)
            out_scale = (do * sc_row).astype(np.float32)
            scales_f32: np.ndarray | None = None
            delta_kernel = float(dec.delta) / BW16_COVOL
        else:
            in_scale = inv_diag
            out_scale = None
            if use_f16_scales:
                scales_f32 = None
                scales_f16_arr = np.ascontiguousarray(dec.scales_f16, dtype=np.float16)
            else:
                scales_f32 = dec.scales_f16.astype(np.float32)
            delta_kernel = float(dec.delta)

        return BW16HuffPayload(
            name=name,
            huff_stream=np.empty(0, dtype=np.uint8),
            grp_bit_off=np.empty(0, dtype=np.uint32),
            huff_lut=np.empty(0, dtype=np.uint16),
            cid=dec.cid,
            scales_f32=scales_f32,
            delta_kernel=delta_kernel,
            in_scale=in_scale,
            out_scale=out_scale,
            is_biip=is_biip,
            out_features=M,
            in_features=K,
            bias=dec.bias,
            pack6_p0=p0,
            pack6_p1=p1,
            pack6_p2=p2,
            esc_row_ptr=esc_row_ptr,
            esc_col=esc_col,
            esc_z=esc_z,
            scales_f16=scales_f16_arr,
        )

    def decode_bw16_pack6_group(self, name: str, *, fh: Any = None) -> dict[str, torch.Tensor]:
        """Decode a `kind='bw16_pack6_moe'` or `'bw16_pack6_linear'` GLC-UNI1 entry back to bit-exact Pack6 tensors."""
        from georefine_runtime.pack_qwen4_facet_to_glcu import decode_bw16_huff_z_codes
        from georefine_runtime.qwen4_facet_torch import pack_bw16_pack6_torch

        ent = self.tensors[name]
        kind = ent.get("kind")
        if kind not in ("bw16_pack6_moe", "bw16_pack6_linear"):
            raise ValueError(f"Tensor {name!r} is kind={kind!r}, not 'bw16_pack6_moe'/'bw16_pack6_linear'")

        shard_p = self.shard_path_for(ent)
        own_fh = fh is None or shard_p != self.blob_path
        if own_fh:
            fh = shard_p.open("rb")
        try:
            _, meta, body = self._read_frame(fh, ent)
        finally:
            if own_fh:
                fh.close()

        pos = 0
        sec_map: dict[str, tuple[dict[str, Any], bytes]] = {}
        for sec in meta["sections"]:
            nb = int(sec["nbytes"])
            sec_map[sec["name"]] = (sec, body[pos : pos + nb])
            pos += nb

        shape = [int(d) for d in meta["shape"]]
        is_moe = bool(meta.get("is_moe", kind == "bw16_pack6_moe"))
        z_coder = str(meta.get("z_coder", "bw16_huff"))
        if z_coder == "bw16_huff":
            hs = np.frombuffer(sec_map["huff_stream"][1], dtype=np.uint8)
            go_sec, go_b = sec_map["grp_bit_off_z"]
            go = np.frombuffer(zlib.decompress(go_b), dtype=np.uint32).reshape(go_sec["shape"])
            hl = np.frombuffer(sec_map["huff_lut"][1], dtype=np.uint16)
            total_rows = shape[0] * shape[1] if is_moe else shape[0]
            in_f = shape[2] if is_moe else shape[1]
            z_2d = decode_bw16_huff_z_codes(hs, go, hl, total_rows, in_f, core_lib=self.core_lib)
            z_all = np.ascontiguousarray(z_2d.reshape(shape), dtype=np.int8)
        elif z_coder == "zlib":
            z_all = np.ascontiguousarray(
                np.frombuffer(zlib.decompress(sec_map["z_codes_z"][1]), dtype=np.int8).reshape(shape)
            )
        else:
            raise ValueError(f"Unsupported bw16_pack6 z_coder={z_coder!r}")

        gs_np: np.ndarray | None = None
        if "group_scale_z" in sec_map:
            gs_sec, gs_b = sec_map["group_scale_z"]
            gs_np = np.ascontiguousarray(
                np.frombuffer(zlib.decompress(gs_b), dtype=np.float16).reshape(gs_sec["shape"])
            )
        rs_np: np.ndarray | None = None
        if "row_scale" in sec_map:
            rs_sec, rs_b = sec_map["row_scale"]
            rs_np = np.ascontiguousarray(np.frombuffer(rs_b, dtype=np.float32).reshape(rs_sec["shape"]))
        cid_np: np.ndarray | None = None
        if "cid_z" in sec_map:
            cid_sec, cid_b = sec_map["cid_z"]
            cid_np = np.ascontiguousarray(
                np.frombuffer(zlib.decompress(cid_b), dtype=np.uint8).reshape(cid_sec["shape"])
            )
        meta_arr = np.asarray(meta["meta"], dtype=np.int64)

        if self.verify_tensor_sha256:
            expected_sha = meta.get("source_sha256") or ent.get("source_sha256")
            if expected_sha:
                h = hashlib.sha256()
                h.update(z_all.tobytes())
                if gs_np is not None:
                    h.update(gs_np.tobytes())
                if rs_np is not None:
                    h.update(rs_np.tobytes())
                if cid_np is not None:
                    h.update(cid_np.tobytes())
                h.update(meta_arr.tobytes())
                actual_sha = h.hexdigest()
                if actual_sha != expected_sha:
                    raise ValueError(f"SHA-256 mismatch on {name!r}: {actual_sha} != {expected_sha}")

        if is_moe:
            from georefine_runtime.qwen4_facet_torch import pack_bw16_pack6_moe_torch

            fwht64 = bool(meta_arr[3]) if meta_arr.size > 3 else False
            return pack_bw16_pack6_moe_torch(
                z_all,
                gs_np,
                row_scale=rs_np,
                cid=cid_np,
                fwht64=fwht64,
                meta=meta_arr,
            )

        fwht64 = bool(meta_arr[2]) if meta_arr.size > 2 else False
        sc_2d = gs_np if gs_np is not None else (rs_np if rs_np is not None else 1.0)
        out_2d = pack_bw16_pack6_torch(z_all, sc_2d, cid=cid_np, fwht64=fwht64)
        out_2d["meta"] = torch.from_numpy(meta_arr.copy())
        return out_2d

    def get_mmap_ple_info(self, name: str) -> dict[str, Any]:
        """Return page-aligned `.glcu` file offsets for a `kind='mmap_q8_ple'` entry (0 GPU VRAM)."""
        ent = self.tensors[name]
        if ent.get("kind") != "mmap_q8_ple":
            raise ValueError(f"Tensor {name!r} is kind={ent.get('kind')!r}, not 'mmap_q8_ple'")
        shard_p = self.shard_path_for(ent)
        q8_off = int(ent["q8_file_offset"])
        sc_off = int(ent["scale_file_offset"])
        q8_nb = int(ent["q8_nbytes"])
        sc_nb = int(ent["scale_nbytes"])
        if self.verify_tensor_sha256:
            with shard_p.open("rb") as pf:
                # Validate self-describing GLC-UNI1 header at ent["offset"]
                frame_off = int(ent["offset"])
                pf.seek(frame_off)
                hdr14 = pf.read(14)
                if len(hdr14) < 14:
                    raise ValueError(f"Truncated mmap_q8_ple GLC-UNI1 header on {name!r}")
                magic, ver, flags, hdr_len = struct.unpack("<8sBBI", hdr14)
                if magic != GLC_UNI_MAGIC or ver != 1:
                    raise ValueError(f"Invalid mmap_q8_ple GLC-UNI1 magic on {name!r}: {magic!r}")
                hdr_bytes = pf.read(hdr_len)
                if flags & 2:
                    hdr_bytes = zlib.decompress(hdr_bytes)
                fmeta = json.loads(hdr_bytes.decode("utf-8"))
                if "q8_rel_offset" in fmeta and frame_off + int(fmeta["q8_rel_offset"]) != q8_off:
                    raise ValueError(f"mmap_q8_ple q8_file_offset mismatch on {name!r}")
                if "scale_rel_offset" in fmeta and frame_off + int(fmeta["scale_rel_offset"]) != sc_off:
                    raise ValueError(f"mmap_q8_ple scale_file_offset mismatch on {name!r}")
                expected_sha = ent.get("source_sha256")
                if expected_sha:
                    h = hashlib.sha256()
                    pf.seek(q8_off)
                    h.update(pf.read(q8_nb))
                    pf.seek(sc_off)
                    h.update(pf.read(sc_nb))
                    actual_sha = h.hexdigest()
                    if actual_sha != expected_sha:
                        raise ValueError(f"SHA-256 mismatch on mmap_q8_ple {name!r}: {actual_sha} != {expected_sha}")
        return {
            "shard_path": shard_p,
            "q8_file_offset": q8_off,
            "scale_file_offset": sc_off,
            "shape": [int(d) for d in ent["shape"]],
            "source_sha256": ent.get("source_sha256"),
        }


# ---------------------------------------------------------------------------
# Shared Per-Device Workspace & BiIP Unit-Scale Buffer
# ---------------------------------------------------------------------------
_SHARED_UNIT_SCALES: dict[str, torch.Tensor] = {}
_SHARED_SPLITK_BUF: dict[str, torch.Tensor] = {}
_SHARED_DEQUANT_BUF: dict[str, torch.Tensor] = {}


def _get_shared_dequant_buf(device: torch.device, numel: int) -> torch.Tensor:
    key = str(device)
    buf = _SHARED_DEQUANT_BUF.get(key)
    if buf is None or buf.numel() < numel:
        buf = torch.empty(numel, dtype=torch.bfloat16, device=device)
        _SHARED_DEQUANT_BUF[key] = buf
    return buf[:numel]


def _get_shared_unit_scales(device: torch.device, numel: int) -> torch.Tensor:
    key = str(device)
    buf = _SHARED_UNIT_SCALES.get(key)
    if buf is None or buf.numel() < numel:
        buf = torch.ones(numel, dtype=torch.float32, device=device)
        _SHARED_UNIT_SCALES[key] = buf
    return buf[:numel]


def _get_shared_splitk_buf(device: torch.device, numel: int) -> torch.Tensor:
    key = str(device)
    buf = _SHARED_SPLITK_BUF.get(key)
    if buf is None or buf.numel() < numel:
        buf = torch.empty(numel, dtype=torch.float32, device=device)
        _SHARED_SPLITK_BUF[key] = buf
    return buf[:numel]


# ---------------------------------------------------------------------------
# Multi-Backend BW16-Huff Sub-Projection & vLLM LinearMethod
# ---------------------------------------------------------------------------
class FacetBW16HuffSlot(nn.Module):
    """Holds one compressed BW16-Huff matrix on-device (zero dense BF16 allocation)."""

    def __init__(
        self,
        payload: BW16HuffPayload,
        device: torch.device | str = "cpu",
        *,
        scales_f16: bool | None = None,
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.out_features = int(payload.out_features)
        self.in_features = int(payload.in_features)
        self.delta_kernel = float(payload.delta_kernel)
        self.is_biip = bool(payload.is_biip)
        self.source_name = str(payload.name)
        self.is_pack6 = payload.pack6_p0 is not None
        use_f16_scales = _env_flag("GEOREFINE_FACET_SCALES_F16") if scales_f16 is None else bool(scales_f16)

        if self.is_pack6:
            assert payload.pack6_p0 is not None and payload.pack6_p1 is not None and payload.pack6_p2 is not None
            self.register_buffer("huff_stream", torch.empty(0, dtype=torch.uint8, device=dev), persistent=False)
            self.register_buffer("grp_bit_off", torch.empty(0, dtype=torch.int32, device=dev), persistent=False)
            self.register_buffer("huff_lut", torch.empty(0, dtype=torch.int16, device=dev), persistent=False)
            self.register_buffer(
                "pack6_p0",
                torch.from_numpy(np.ascontiguousarray(payload.pack6_p0, dtype=np.uint32)).view(torch.int32).to(device=dev),
                persistent=True,
            )
            self.register_buffer(
                "pack6_p1",
                torch.from_numpy(np.ascontiguousarray(payload.pack6_p1, dtype=np.uint32)).view(torch.int32).to(device=dev),
                persistent=True,
            )
            self.register_buffer(
                "pack6_p2",
                torch.from_numpy(np.ascontiguousarray(payload.pack6_p2, dtype=np.uint32)).view(torch.int32).to(device=dev),
                persistent=True,
            )
            if payload.esc_row_ptr is not None and payload.esc_col is not None and payload.esc_z is not None:
                self.register_buffer(
                    "esc_row_ptr",
                    torch.from_numpy(np.ascontiguousarray(payload.esc_row_ptr, dtype=np.int32)).to(device=dev),
                    persistent=True,
                )
                self.register_buffer(
                    "esc_col",
                    torch.from_numpy(np.ascontiguousarray(payload.esc_col, dtype=np.uint16)).view(torch.int16).to(device=dev),
                    persistent=True,
                )
                self.register_buffer(
                    "esc_z",
                    torch.from_numpy(np.ascontiguousarray(payload.esc_z, dtype=np.int8)).to(device=dev),
                    persistent=True,
                )
            else:
                self.register_buffer("esc_row_ptr", None, persistent=False)
                self.register_buffer("esc_col", None, persistent=False)
                self.register_buffer("esc_z", None, persistent=False)
        else:
            self.register_buffer("pack6_p0", None, persistent=False)
            self.register_buffer("pack6_p1", None, persistent=False)
            self.register_buffer("pack6_p2", None, persistent=False)
            self.register_buffer("esc_row_ptr", None, persistent=False)
            self.register_buffer("esc_col", None, persistent=False)
            self.register_buffer("esc_z", None, persistent=False)
            self.register_buffer(
                "huff_stream",
                torch.from_numpy(np.ascontiguousarray(payload.huff_stream, dtype=np.uint8)).to(device=dev),
                persistent=True,
            )
            self.register_buffer(
                "grp_bit_off",
                torch.from_numpy(np.ascontiguousarray(payload.grp_bit_off, dtype=np.uint32)).view(torch.int32).to(device=dev),
                persistent=True,
            )
            self.register_buffer(
                "huff_lut",
                torch.from_numpy(np.ascontiguousarray(payload.huff_lut, dtype=np.uint16)).view(torch.int16).to(device=dev),
                persistent=True,
            )
        self.register_buffer(
            "cid",
            torch.from_numpy(np.ascontiguousarray(payload.cid, dtype=np.uint8)).to(device=dev),
            persistent=True,
        )
        if payload.scales_f16 is not None and (use_f16_scales or payload.scales_f32 is None):
            self.register_buffer(
                "scales_f16",
                torch.from_numpy(np.ascontiguousarray(payload.scales_f16, dtype=np.float16)).to(device=dev),
                persistent=True,
            )
            self.register_buffer("scales_f32", None, persistent=False)
        elif payload.scales_f32 is not None:
            if use_f16_scales:
                self.register_buffer(
                    "scales_f16",
                    torch.from_numpy(np.ascontiguousarray(payload.scales_f32, dtype=np.float16)).to(device=dev),
                    persistent=True,
                )
                self.register_buffer("scales_f32", None, persistent=False)
            else:
                self.register_buffer(
                    "scales_f32",
                    torch.from_numpy(np.ascontiguousarray(payload.scales_f32, dtype=np.float32)).to(device=dev),
                    persistent=True,
                )
                self.register_buffer("scales_f16", None, persistent=False)
        elif payload.scales_f16 is not None:
            self.register_buffer(
                "scales_f32",
                torch.from_numpy(np.ascontiguousarray(payload.scales_f16, dtype=np.float32)).to(device=dev),
                persistent=True,
            )
            self.register_buffer("scales_f16", None, persistent=False)
        else:
            self.register_buffer("scales_f32", None, persistent=False)
            self.register_buffer("scales_f16", None, persistent=False)

        self.register_buffer(
            "in_scale",
            torch.from_numpy(np.ascontiguousarray(payload.in_scale, dtype=np.float32)).to(device=dev),
            persistent=True,
        )
        if payload.out_scale is not None:
            self.register_buffer(
                "out_scale",
                torch.from_numpy(np.ascontiguousarray(payload.out_scale, dtype=np.float32)).to(device=dev),
                persistent=True,
            )
        else:
            self.register_buffer("out_scale", None, persistent=False)

        if payload.bias is not None:
            self.register_buffer(
                "slot_bias",
                torch.from_numpy(np.ascontiguousarray(payload.bias, dtype=np.float32)).to(device=dev),
                persistent=True,
            )
        else:
            self.register_buffer("slot_bias", None, persistent=False)

        # Pre-cached BF16 scale views and Hadamard matrices for zero-allocation CUDA fast path
        self._in_scale_bf16 = self.in_scale.to(torch.bfloat16) if dev.type == "cuda" else None
        self._out_scale_bf16 = (
            self.out_scale.to(torch.bfloat16) if (dev.type == "cuda" and self.out_scale is not None) else None
        )
        self._slot_bias_bf16 = (
            self.slot_bias.to(torch.bfloat16) if (dev.type == "cuda" and self.slot_bias is not None) else None
        )
        if dev.type == "cuda":
            dev_str = str(dev)
            self._h_in_bf16 = (
                hadamard_64_sequency(dev_str, torch.bfloat16).T.contiguous()
                if self.is_biip
                else hadamard_64_sylvester(dev_str, torch.bfloat16)
            )
            self._h_out_t_bf16 = (
                hadamard_64_sequency(dev_str, torch.bfloat16).T.contiguous() if self.is_biip else None
            )
        else:
            self._h_in_bf16 = None
            self._h_out_t_bf16 = None

    def resident_bytes(self) -> int:
        total = self.cid.nbytes + self.in_scale.nbytes
        if self.is_pack6:
            total += self.pack6_p0.nbytes + self.pack6_p1.nbytes + self.pack6_p2.nbytes
            if self.esc_row_ptr is not None:
                total += self.esc_row_ptr.nbytes + self.esc_col.nbytes + self.esc_z.nbytes
        else:
            total += self.huff_stream.nbytes + self.grp_bit_off.nbytes + self.huff_lut.nbytes
        if self.scales_f32 is not None:
            total += self.scales_f32.nbytes
        if self.scales_f16 is not None:
            total += self.scales_f16.nbytes
        if self.out_scale is not None:
            total += self.out_scale.nbytes
        if self.slot_bias is not None:
            total += self.slot_bias.nbytes
        return int(total)

    def _scales_tensor_on(self, device: torch.device) -> torch.Tensor:
        if self.scales_f32 is not None:
            return self.scales_f32
        if self.scales_f16 is not None:
            return self.scales_f16.to(device=device, dtype=torch.float32).contiguous()
        return _get_shared_unit_scales(device, self.out_features * (self.in_features // 64))

    def _dequant_rotated_cpu(self) -> torch.Tensor:
        """Dequantize rotated-space BW16-Huff weights to float32[M, K] on CPU (C17 or Python)."""
        hs_np = self.huff_stream.detach().cpu().numpy()
        go_np = self.grp_bit_off.detach().cpu().view(torch.uint32).numpy()
        hl_np = self.huff_lut.detach().cpu().view(torch.uint16).numpy()
        cid_np = self.cid.detach().cpu().numpy()
        if self.scales_f32 is not None:
            sc_np = self.scales_f32.detach().cpu().numpy()
        elif self.scales_f16 is not None:
            sc_np = self.scales_f16.detach().cpu().to(torch.float32).numpy()
        else:
            sc_np = np.ones((self.out_features, self.in_features // 64), dtype=np.float32)

        core_lib = load_glc_uni_core_lib()
        if core_lib is not None:
            out_w = np.empty((self.out_features, self.in_features), dtype=np.float32)
            rc = core_lib.glc_uni_bw16_huff_dequant_f32(
                hs_np.ctypes.data,
                int(hs_np.size),
                go_np.ctypes.data,
                hl_np.ctypes.data,
                cid_np.ctypes.data,
                sc_np.ctypes.data,
                ctypes.c_float(self.delta_kernel),
                out_w.ctypes.data,
                self.out_features,
                self.in_features,
            )
            if rc != 0:
                raise RuntimeError(f"glc_uni_bw16_huff_dequant_f32 failed with rc={rc}")
            return torch.from_numpy(out_w)

        w_np = dequant_bw16_huff_f32_py(
            hs_np, go_np, hl_np, cid_np, sc_np, self.delta_kernel, self.out_features, self.in_features
        )
        return torch.from_numpy(w_np)

    def forward_2d(self, x_2d: torch.Tensor) -> torch.Tensor:
        """Execute compressed linear projection on `x_2d: [B, K]` -> `[B, M]` in `x_2d.dtype`."""
        B, K = int(x_2d.shape[0]), int(x_2d.shape[1])
        if K != self.in_features:
            raise ValueError(f"Input feature mismatch on {self.source_name!r}: got {K}, expected {self.in_features}")
        dev = x_2d.device
        orig_dtype = x_2d.dtype
        dev_str = str(dev)

        # Ultra-fast BF16 CUDA Pack6 path (zero fp32 casts, zero .to()/.T.contiguous() per token)
        cuda_lib = load_glc_uni_cuda_lib() if dev.type == "cuda" else None
        if (
            self.is_pack6
            and dev.type == "cuda"
            and cuda_lib is not None
            and hasattr(cuda_lib, "glc_uni_gpu_launch_bw16_pack6_bf16_gemv")
        ):
            x_bf16_in = (x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)).contiguous()
            stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
            use_fused_fwht = hasattr(cuda_lib, "glc_uni_gpu_launch_scale_fwht64_bf16")
            if use_fused_fwht:
                x_rot_bf16 = torch.empty((B, self.in_features), dtype=torch.bfloat16, device=dev)
                rc_pre = cuda_lib.glc_uni_gpu_launch_scale_fwht64_bf16(
                    ctypes.c_void_p(x_bf16_in.data_ptr()),
                    ctypes.c_void_p(self._in_scale_bf16.data_ptr()),
                    None,
                    None,
                    ctypes.c_void_p(x_rot_bf16.data_ptr()),
                    B,
                    self.in_features,
                    1 if self.is_biip else 0,
                    stream_ptr,
                )
                if rc_pre != 0:
                    raise RuntimeError(f"CUDA FWHT64 pre-transform failed rc={rc_pre} on {self.source_name!r}")
            else:
                x_rot_bf16 = apply_block64_mat(x_bf16_in * self._in_scale_bf16, self._h_in_bf16).contiguous()
            _scales_f32_tmp: torch.Tensor | None = None
            if self.scales_f32 is not None:
                scales_ptr = ctypes.c_void_p(self.scales_f32.data_ptr())
            elif self.scales_f16 is not None:
                _scales_f32_tmp = self.scales_f16.to(torch.float32).contiguous()
                scales_ptr = ctypes.c_void_p(_scales_f32_tmp.data_ptr())
            else:
                scales_ptr = None
            er_p = ctypes.c_void_p(self.esc_row_ptr.data_ptr()) if self.esc_row_ptr is not None else None
            ec_p = ctypes.c_void_p(self.esc_col.data_ptr()) if self.esc_col is not None else None
            ez_p = ctypes.c_void_p(self.esc_z.data_ptr()) if self.esc_z is not None else None
            if B <= 16 or not hasattr(cuda_lib, "glc_uni_gpu_launch_bw16_pack6_dequant_bf16"):
                u_bf16 = torch.empty((B, self.out_features), dtype=torch.bfloat16, device=dev)
                rc = cuda_lib.glc_uni_gpu_launch_bw16_pack6_bf16_gemv(
                    ctypes.c_void_p(self.pack6_p0.data_ptr()),
                    ctypes.c_void_p(self.pack6_p1.data_ptr()),
                    ctypes.c_void_p(self.pack6_p2.data_ptr()),
                    ctypes.c_void_p(self.cid.data_ptr()),
                    scales_ptr,
                    ctypes.c_float(self.delta_kernel),
                    er_p,
                    ec_p,
                    ez_p,
                    ctypes.c_void_p(x_rot_bf16.data_ptr()),
                    ctypes.c_void_p(u_bf16.data_ptr()),
                    B,
                    self.out_features,
                    self.in_features,
                    stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"CUDA BW16-Pack6 GEMV failed with rc={rc} on {self.source_name!r}")
            else:
                w_dq = _get_shared_dequant_buf(dev, self.out_features * self.in_features).view(
                    self.out_features, self.in_features
                )
                rc = cuda_lib.glc_uni_gpu_launch_bw16_pack6_dequant_bf16(
                    ctypes.c_void_p(self.pack6_p0.data_ptr()),
                    ctypes.c_void_p(self.pack6_p1.data_ptr()),
                    ctypes.c_void_p(self.pack6_p2.data_ptr()),
                    ctypes.c_void_p(self.cid.data_ptr()),
                    scales_ptr,
                    ctypes.c_float(self.delta_kernel),
                    er_p,
                    ec_p,
                    ez_p,
                    ctypes.c_void_p(w_dq.data_ptr()),
                    self.out_features,
                    self.in_features,
                    stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"CUDA BW16-Pack6 dequant failed with rc={rc} on {self.source_name!r}")
                u_bf16 = F.linear(x_rot_bf16, w_dq)
            if self.is_biip:
                if use_fused_fwht:
                    y_bf16 = torch.empty((B, self.out_features), dtype=torch.bfloat16, device=dev)
                    ps_p = ctypes.c_void_p(self._out_scale_bf16.data_ptr()) if self._out_scale_bf16 is not None else None
                    bs_p = ctypes.c_void_p(self._slot_bias_bf16.data_ptr()) if self._slot_bias_bf16 is not None else None
                    rc_post = cuda_lib.glc_uni_gpu_launch_scale_fwht64_bf16(
                        ctypes.c_void_p(u_bf16.data_ptr()),
                        None,
                        ps_p,
                        bs_p,
                        ctypes.c_void_p(y_bf16.data_ptr()),
                        B,
                        self.out_features,
                        1,
                        stream_ptr,
                    )
                    if rc_post != 0:
                        raise RuntimeError(f"CUDA FWHT64 post-transform failed rc={rc_post} on {self.source_name!r}")
                else:
                    y_bf16 = apply_block64_mat(u_bf16, self._h_out_t_bf16)
                    if self._out_scale_bf16 is not None:
                        y_bf16 = y_bf16 * self._out_scale_bf16
                    if self._slot_bias_bf16 is not None:
                        y_bf16 = y_bf16 + self._slot_bias_bf16
            else:
                y_bf16 = u_bf16
                if self._slot_bias_bf16 is not None:
                    y_bf16 = y_bf16 + self._slot_bias_bf16
            return y_bf16 if orig_dtype == torch.bfloat16 else y_bf16.to(orig_dtype)

        # 1. Input pre-transform: x_rot = (x * in_scale) @ H_in_mat
        xf = x_2d.float() * self.in_scale.to(device=dev, dtype=torch.float32)
        if self.is_biip:
            h_in = hadamard_64_sequency(dev_str, torch.float32).T.contiguous()
        else:
            h_in = hadamard_64_sylvester(dev_str, torch.float32)
        x_rot = apply_block64_mat(xf, h_in)

        # 2. Core BW16-Huff GEMV/GEMM dispatch (CUDA/HIP -> C17 CPU -> MPS/PyTorch fallback)
        if dev.type == "cuda" and cuda_lib is not None:
            x_bf16 = x_rot.to(torch.bfloat16).contiguous()
            u_bf16 = torch.empty((B, self.out_features), dtype=torch.bfloat16, device=dev)
            scales_dev = self._scales_tensor_on(dev)
            stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
            hs_len = int(self.huff_stream.numel())
            if B <= 4:
                splitk_buf = _get_shared_splitk_buf(dev, B * self.out_features * BW16_SPLIT_K)
                rc = cuda_lib.glc_uni_gpu_launch_bw16_huff_splitk_lowrank_bf16_gemv(
                    ctypes.c_void_p(self.huff_stream.data_ptr()),
                    hs_len,
                    ctypes.c_void_p(self.grp_bit_off.data_ptr()),
                    ctypes.c_void_p(self.huff_lut.data_ptr()),
                    ctypes.c_void_p(self.cid.data_ptr()),
                    ctypes.c_void_p(scales_dev.data_ptr()),
                    ctypes.c_float(self.delta_kernel),
                    None,
                    None,
                    0,
                    ctypes.c_float(0.0),
                    ctypes.c_void_p(x_bf16.data_ptr()),
                    ctypes.c_void_p(u_bf16.data_ptr()),
                    ctypes.c_void_p(splitk_buf.data_ptr()),
                    None,
                    B,
                    self.out_features,
                    self.in_features,
                    stream_ptr,
                )
            else:
                rc = cuda_lib.glc_uni_gpu_launch_bw16_huff_tiled_bf16_gemm(
                    ctypes.c_void_p(self.huff_stream.data_ptr()),
                    hs_len,
                    ctypes.c_void_p(self.grp_bit_off.data_ptr()),
                    ctypes.c_void_p(self.huff_lut.data_ptr()),
                    ctypes.c_void_p(self.cid.data_ptr()),
                    ctypes.c_void_p(scales_dev.data_ptr()),
                    ctypes.c_float(self.delta_kernel),
                    ctypes.c_void_p(x_bf16.data_ptr()),
                    ctypes.c_void_p(u_bf16.data_ptr()),
                    B,
                    self.out_features,
                    self.in_features,
                    stream_ptr,
                )
            if rc != 0:
                raise RuntimeError(f"CUDA BW16-Huff kernel failed with rc={rc} on {self.source_name!r}")
            u = u_bf16.float()
        elif dev.type == "cpu" and load_glc_uni_core_lib() is not None:
            core_lib = load_glc_uni_core_lib()
            assert core_lib is not None
            x_np = np.ascontiguousarray(x_rot.detach().numpy(), dtype=np.float32)
            y_np = np.empty((B, self.out_features), dtype=np.float32)
            hs_np = self.huff_stream.detach().numpy()
            go_np = self.grp_bit_off.detach().view(torch.uint32).numpy()
            hl_np = self.huff_lut.detach().view(torch.uint16).numpy()
            cid_np = self.cid.detach().numpy()
            sc_t = self._scales_tensor_on(dev)
            sc_np = sc_t.detach().numpy()
            rc = core_lib.glc_uni_fused_gemv_bw16_huff_gsr64(
                hs_np.ctypes.data,
                int(hs_np.size),
                go_np.ctypes.data,
                hl_np.ctypes.data,
                cid_np.ctypes.data,
                sc_np.ctypes.data,
                ctypes.c_float(self.delta_kernel),
                x_np.ctypes.data,
                y_np.ctypes.data,
                B,
                self.out_features,
                self.in_features,
            )
            if rc != 0:
                raise RuntimeError(f"glc_uni_fused_gemv_bw16_huff_gsr64 failed with rc={rc}")
            u = torch.from_numpy(y_np)
        else:
            # Apple Silicon MPS / Metal or pure-PyTorch fallback (never fails)
            w_rot = self._dequant_rotated_cpu().to(device=dev, dtype=torch.float32)
            u = F.linear(x_rot, w_rot)

        # 3. Output post-transform (BiIP mode): y = (u @ H_ip.T) * out_scale
        if self.is_biip:
            h_out_t = hadamard_64_sequency(dev_str, torch.float32).T.contiguous()
            y = apply_block64_mat(u, h_out_t)
            if self.out_scale is not None:
                y = y * self.out_scale.to(device=dev, dtype=torch.float32)
        else:
            y = u

        if self.slot_bias is not None:
            y = y + self.slot_bias.to(device=dev, dtype=torch.float32)
        return y.to(orig_dtype)


class FacetBW16HuffLinearMethod(LinearMethodBase):
    """vLLM `LinearMethodBase` for compressed BW16-Huff layers (single or fused projections)."""

    def __init__(self, quant_config: "GeoRefineFacetBW16VLLMConfig", prefix: str = "") -> None:
        self.quant_config = quant_config
        self.prefix = str(prefix)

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
        """ADR-0004 zero-dense parameter creation: registers metadata & empty slot list only."""
        del input_size, output_size, extra_weight_attrs
        layer.facet_bw16_in_features = int(input_size_per_partition)
        layer.facet_bw16_output_partition_sizes = [int(s) for s in output_partition_sizes]
        layer.facet_bw16_out_features = int(sum(output_partition_sizes))
        layer.facet_bw16_params_dtype = params_dtype
        layer.facet_bw16_prefix = self.prefix
        layer.facet_bw16_slots = nn.ModuleList()

    def bind_payloads(
        self,
        layer: nn.Module,
        payloads: Sequence[BW16HuffPayload],
        *,
        device: torch.device | str | None = None,
    ) -> None:
        """Attach one or more compressed `BW16HuffPayload` slots directly to `layer`."""
        if not payloads:
            raise ValueError(f"FacetBW16HuffLinearMethod.bind_payloads requires >=1 payload for {self.prefix!r}")
        dev = torch.device(device) if device is not None else torch.device("cpu")
        slots = nn.ModuleList([FacetBW16HuffSlot(p, device=dev) for p in payloads])
        expected_out = getattr(layer, "facet_bw16_out_features", None)
        actual_out = sum(s.out_features for s in slots)
        if expected_out is not None and actual_out != expected_out:
            raise ValueError(
                f"BW16-Huff output size mismatch on {self.prefix!r}: got {actual_out}, expected {expected_out}"
            )
        layer.facet_bw16_slots = slots
        layer.facet_bw16_out_features = actual_out
        layer.facet_bw16_in_features = int(payloads[0].in_features)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        slots: nn.ModuleList = getattr(layer, "facet_bw16_slots", None)  # type: ignore[assignment]
        if slots is None or len(slots) == 0:
            raise RuntimeError(f"FacetBW16HuffLinearMethod layer {self.prefix!r} has no bound BW16-Huff slots")

        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if len(slots) == 1:
            out_2d = slots[0].forward_2d(x_2d)
        else:
            out_parts = [slot.forward_2d(x_2d) for slot in slots]
            out_2d = torch.cat(out_parts, dim=-1)

        if bias is not None:
            out_2d = out_2d + bias.to(device=out_2d.device, dtype=out_2d.dtype)
        return out_2d.reshape(*orig_shape[:-1], out_2d.shape[-1])


# ---------------------------------------------------------------------------
# vLLM FusedMoE Quantized Method (`FacetBW16FusedMoEMethod` — Zero Dense BF16)
# ---------------------------------------------------------------------------
class FacetBW16FusedMoEMethod(FusedMoEMethodBase):
    """vLLM `FusedMoEMethodBase` keeping routed MoE experts packed in BW16-Pack6 (0 dense BF16 allocation).

    Prevents vLLM 0.36+ from falling back to `UnquantizedFusedMoEMethod` on Qwen3/3.5/4 MoE layers
    (which would allocate ~64+ GiB of unquantized BF16 experts and OOM on 48 GB GPUs).
    """

    def __init__(
        self,
        quant_config: "GeoRefineFacetBW16VLLMConfig",
        prefix: str = "",
        moe: Any = None,
    ) -> None:
        if moe is not None:
            try:
                super().__init__(moe)  # type: ignore[call-arg]
            except TypeError:
                super().__init__()
        else:
            try:
                super().__init__()
            except TypeError:
                super().__init__(None)  # type: ignore[call-arg]
        self.quant_config = quant_config
        self.prefix = str(prefix)
        self.moe = moe

    @property
    def is_monolithic(self) -> bool:
        return True

    def get_fused_moe_quant_config(self, layer: nn.Module) -> Any:
        return None

    def maybe_make_prepare_finalize(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return None

    def create_weights(
        self,
        layer: nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        """Zero-dense BF16 parameter creation: registers 0-byte placeholders and metadata only."""
        del extra_weight_attrs
        layer.facet_bw16_num_experts = int(num_experts)
        layer.facet_bw16_hidden_size = int(hidden_size)
        layer.facet_bw16_intermediate_size = int(intermediate_size_per_partition)
        layer.facet_bw16_params_dtype = params_dtype
        layer.facet_bw16_prefix = self.prefix
        layer.facet_bw16_moe_bound = False
        # Register 0-element placeholders so attribute/dtype checks succeed with 0 bytes VRAM
        layer.register_parameter(
            "w13_weight",
            nn.Parameter(torch.empty(0, dtype=params_dtype), requires_grad=False),
        )
        layer.register_parameter(
            "w2_weight",
            nn.Parameter(torch.empty(0, dtype=params_dtype), requires_grad=False),
        )

    def bind_packed_experts(
        self,
        layer: nn.Module,
        gu_packed: Mapping[str, torch.Tensor],
        gu_meta: tuple[int, int, int, bool, bool],
        dn_packed: Mapping[str, torch.Tensor],
        dn_meta: tuple[int, int, int, bool, bool],
        *,
        top_k: int = 8,
        device: torch.device | str | None = None,
        scales_f16: bool | None = None,
    ) -> int:
        """Bind compressed BW16-Pack6 expert weights onto `layer` and return resident bytes."""
        from georefine_runtime.qwen4_facet_torch import FacetBW16MoE

        experts_mod = FacetBW16MoE(
            gate=None,
            shared_expert=None,
            shared_expert_gate=None,
            gu_packed=gu_packed,
            gu_meta=gu_meta,
            dn_packed=dn_packed,
            dn_meta=dn_meta,
            top_k=int(top_k),
            device=device,
            scales_f16=scales_f16,
        )
        layer._facet_bw16_experts = experts_mod  # type: ignore[attr-defined]
        layer.facet_bw16_moe_bound = True
        return int(experts_mod.resident_bytes())

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        return None

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        router_logits: torch.Tensor | None = None,
        top_k: int | None = None,
        renormalize: bool = True,
        use_grouped_topk: bool = False,
        topk_group: int | None = None,
        num_expert_group: int | None = None,
        global_num_experts: int = -1,
        expert_map: torch.Tensor | None = None,
        custom_routing_function: Any = None,
        scoring_func: str = "softmax",
        e_score_correction_bias: torch.Tensor | None = None,
        apply_router_weight_on_input: bool = False,
        activation: str = "silu",
        topk_weights: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        shared_experts: Any = None,
        shared_experts_input: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del use_grouped_topk, topk_group, num_expert_group, global_num_experts, apply_router_weight_on_input, activation, kwargs
        experts_mod = getattr(layer, "_facet_bw16_experts", None)
        if experts_mod is None:
            raise RuntimeError(
                f"FacetBW16FusedMoEMethod layer {self.prefix!r} has no bound BW16-Pack6 experts"
            )

        if topk_weights is None or topk_ids is None:
            if router_logits is None:
                raise RuntimeError(
                    f"FacetBW16FusedMoEMethod layer {self.prefix!r} requires router_logits or (topk_weights, topk_ids)"
                )
            eff_top_k = int(top_k if top_k is not None else getattr(experts_mod, "top_k", 8))
            if callable(custom_routing_function):
                topk_weights, topk_ids = custom_routing_function(
                    hidden_states=x,
                    gating_output=router_logits,
                    topk=eff_top_k,
                    renormalize=renormalize,
                )
            else:
                logits_f32 = router_logits.float()
                if scoring_func == "sigmoid":
                    scores = torch.sigmoid(logits_f32)
                else:
                    scores = F.softmax(logits_f32, dim=-1)
                if e_score_correction_bias is not None:
                    sel_scores = scores + e_score_correction_bias.to(device=scores.device, dtype=torch.float32)
                    _, topk_ids = torch.topk(sel_scores, k=eff_top_k, dim=-1)
                    topk_weights = scores.gather(dim=-1, index=topk_ids)
                else:
                    topk_weights, topk_ids = torch.topk(scores, k=eff_top_k, dim=-1)
                if renormalize:
                    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        if expert_map is not None:
            mapped = expert_map[topk_ids]
            valid = mapped >= 0
            topk_weights = torch.where(valid, topk_weights, torch.zeros_like(topk_weights))
            topk_ids = torch.where(valid, mapped, torch.zeros_like(mapped))

        out = experts_mod.forward_with_routing(x, topk_weights, topk_ids)
        if callable(shared_experts):
            shared_in = shared_experts_input if shared_experts_input is not None else x
            out = out + shared_experts(shared_in)
        return out

    def apply_monolithic(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del input_ids
        top_k = int(kwargs.pop("top_k", getattr(getattr(layer, "_facet_bw16_experts", None), "top_k", 8)))
        return self.apply(layer, x, router_logits, top_k=top_k, **kwargs)


# ---------------------------------------------------------------------------
# Low-VRAM Quantized lm_head (`GEOREFINE_FACET_LM_HEAD_QUANT=q8|q4`)
# ---------------------------------------------------------------------------
class FacetQuantizedLMHeadSlot(nn.Module):
    """Per-group-64 quantized `lm_head` (`q8` INT8 or `q4` packed uint8) with chunked dequant-matmul.

    Zero dense `(vocab_size, hidden_size)` BF16 peak allocation during both load-time quantization
    and forward logits projection.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        mode: str,
        *,
        group_size: int = LM_HEAD_QUANT_GROUP_SIZE,
        chunk_rows: int = LM_HEAD_QUANT_CHUNK_ROWS,
        device: torch.device | str | None = None,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        qmode = str(mode).strip().lower()
        if qmode in ("int8", "q8"):
            qmode = "q8"
        elif qmode in ("int4", "q4"):
            qmode = "q4"
        else:
            raise ValueError(f"Unsupported FacetQuantizedLMHeadSlot mode={mode!r}; expected 'q8' or 'q4'")
        if weight.ndim != 2:
            raise ValueError(f"lm_head weight must be 2-D, got shape {tuple(weight.shape)}")

        V, H = int(weight.shape[0]), int(weight.shape[1])
        if qmode == "q4" and (H % 2 != 0):
            raise ValueError(f"q4 lm_head requires even hidden_size, got {H}")
        g = int(group_size)
        if g <= 0:
            raise ValueError(f"group_size must be positive, got {g}")
        if H % g != 0:
            g = math.gcd(H, g)
            if qmode == "q4" and (g % 2 != 0):
                g = math.gcd(H, 2)
        n_groups = H // g

        self.mode = qmode
        self.vocab_size = V
        self.hidden_size = H
        self.group_size = g
        self.n_groups = n_groups
        self.chunk_rows = max(1, int(chunk_rows))

        dev = torch.device(device) if device is not None else weight.device
        quant_chunk = 16384

        with torch.no_grad():
            if qmode == "q8":
                q_weight_cpu = torch.empty((V, H), dtype=torch.int8, device="cpu")
                scales_cpu = torch.empty((V, n_groups), dtype=torch.float16, device="cpu")
                for r0 in range(0, V, quant_chunk):
                    r1 = min(r0 + quant_chunk, V)
                    blk = weight[r0:r1].detach().cpu().float().view(r1 - r0, n_groups, g)
                    sc = (blk.abs().amax(dim=-1).clamp(min=1e-8) / 127.0).to(torch.float16)
                    q = (blk / sc.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).reshape(r1 - r0, H)
                    q_weight_cpu[r0:r1] = q
                    scales_cpu[r0:r1] = sc
                self.register_buffer("q_weight", q_weight_cpu.to(device=dev).contiguous(), persistent=True)
                self.register_buffer("q_packed", None, persistent=False)
                self.register_buffer("scales", scales_cpu.to(device=dev).contiguous(), persistent=True)
                self.register_buffer("zeros", None, persistent=False)
            else:
                q_packed_cpu = torch.empty((V, H // 2), dtype=torch.uint8, device="cpu")
                scales_cpu = torch.empty((V, n_groups), dtype=torch.float16, device="cpu")
                zeros_cpu = torch.empty((V, n_groups), dtype=torch.float16, device="cpu")
                for r0 in range(0, V, quant_chunk):
                    r1 = min(r0 + quant_chunk, V)
                    blk = weight[r0:r1].detach().cpu().float().view(r1 - r0, n_groups, g)
                    wmin = blk.amin(dim=-1)
                    wmax = blk.amax(dim=-1)
                    sc = ((wmax - wmin).clamp(min=1e-8) / 15.0).to(torch.float16)
                    zp = wmin.to(torch.float16)
                    q_u8 = (
                        ((blk - zp.float().unsqueeze(-1)) / sc.float().unsqueeze(-1))
                        .round()
                        .clamp(0, 15)
                        .to(torch.uint8)
                        .reshape(r1 - r0, H // 2, 2)
                    )
                    q_packed_cpu[r0:r1] = (q_u8[..., 0] & 0x0F) | ((q_u8[..., 1] & 0x0F) << 4)
                    scales_cpu[r0:r1] = sc
                    zeros_cpu[r0:r1] = zp
                self.register_buffer("q_weight", None, persistent=False)
                self.register_buffer("q_packed", q_packed_cpu.to(device=dev).contiguous(), persistent=True)
                self.register_buffer("scales", scales_cpu.to(device=dev).contiguous(), persistent=True)
                self.register_buffer("zeros", zeros_cpu.to(device=dev).contiguous(), persistent=True)

            if bias is not None:
                self.register_buffer("slot_bias", bias.detach().to(device=dev).contiguous(), persistent=True)
            else:
                self.register_buffer("slot_bias", None, persistent=False)

    @classmethod
    def estimate_resident_bytes(
        cls,
        vocab_size: int,
        hidden_size: int,
        mode: str,
        group_size: int = LM_HEAD_QUANT_GROUP_SIZE,
    ) -> int:
        qmode = str(mode).strip().lower()
        n_groups = int(hidden_size) // int(group_size)
        if qmode in ("q8", "int8"):
            return int(vocab_size) * int(hidden_size) * 1 + int(vocab_size) * n_groups * 2
        if qmode in ("q4", "int4"):
            return int(vocab_size) * (int(hidden_size) // 2) * 1 + 2 * int(vocab_size) * n_groups * 2
        raise ValueError(f"Unsupported mode={mode!r}")

    def resident_bytes(self) -> int:
        total = 0
        if self.q_weight is not None:
            total += self.q_weight.nbytes
        if self.q_packed is not None:
            total += self.q_packed.nbytes
        if self.scales is not None:
            total += self.scales.nbytes
        if self.zeros is not None:
            total += self.zeros.nbytes
        if self.slot_bias is not None:
            total += self.slot_bias.nbytes
        return int(total)

    def forward(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        dev = x.device
        x_2d = x.reshape(-1, orig_shape[-1])
        B = int(x_2d.shape[0])
        work_dtype = orig_dtype if orig_dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.float32
        x_work = x_2d if x_2d.dtype == work_dtype else x_2d.to(work_dtype)
        out_2d = torch.empty((B, self.vocab_size), dtype=work_dtype, device=dev)
        eff_bias = bias if bias is not None else self.slot_bias
        if B > 0:
            for r0 in range(0, self.vocab_size, self.chunk_rows):
                r1 = min(r0 + self.chunk_rows, self.vocab_size)
                rows = r1 - r0
                sc_c = self.scales[r0:r1].to(device=dev, dtype=work_dtype).unsqueeze(-1)
                if self.mode == "q8":
                    assert self.q_weight is not None
                    w_chunk = (
                        self.q_weight[r0:r1].to(device=dev, dtype=work_dtype).view(rows, self.n_groups, self.group_size)
                        * sc_c
                    ).reshape(rows, self.hidden_size)
                else:
                    assert self.q_packed is not None and self.zeros is not None
                    pk = self.q_packed[r0:r1].to(device=dev)
                    lo = (pk & 0x0F).to(work_dtype)
                    hi = (pk >> 4).to(work_dtype)
                    zp_c = self.zeros[r0:r1].to(device=dev, dtype=work_dtype).unsqueeze(-1)
                    q_unp = torch.stack((lo, hi), dim=-1).view(rows, self.n_groups, self.group_size)
                    w_chunk = (q_unp * sc_c + zp_c).reshape(rows, self.hidden_size)
                b_chunk = eff_bias[r0:r1].to(device=dev, dtype=work_dtype) if eff_bias is not None else None
                out_2d[:, r0:r1] = F.linear(x_work, w_chunk, b_chunk)
        out = out_2d.reshape(*orig_shape[:-1], self.vocab_size)
        return out if out.dtype == orig_dtype else out.to(orig_dtype)


class FacetQuantizedLMHeadMethod:
    """vLLM-compatible `quant_method` wrapper around `FacetQuantizedLMHeadSlot`."""

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        return None

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        slot: FacetQuantizedLMHeadSlot = layer._facet_lm_head_slot  # type: ignore[attr-defined]
        return slot(x, bias=bias)


# ---------------------------------------------------------------------------
# vLLM QuantizationConfig (`georefine_facet_bw16`)
# ---------------------------------------------------------------------------
class GeoRefineFacetBW16VLLMConfig(QuantizationConfig):
    """vLLM `QuantizationConfig` for Selenite-Facet `.glcu` (`bw16_gsr64` -> `bw16_huff`) and BW16-Pack6 MoE."""

    def __init__(
        self,
        *,
        bw16_prefixes: Sequence[str] | None = None,
        bw16_moe_prefixes: Sequence[str] | None = None,
        excluded_substrings: Sequence[str] = DEFAULT_EXCLUDED_BW16_SUBSTRINGS,
        verify_tensor_sha256: bool = False,
    ) -> None:
        super().__init__()
        self.bw16_prefixes: set[str] | None = set(bw16_prefixes) if bw16_prefixes is not None else None
        self.bw16_moe_prefixes: set[str] | None = set(bw16_moe_prefixes) if bw16_moe_prefixes is not None else None
        self.excluded_substrings: tuple[str, ...] = tuple(excluded_substrings)
        self.verify_tensor_sha256: bool = bool(verify_tensor_sha256)

    @classmethod
    def get_name(cls) -> str:
        return FACET_BW16_QUANT_NAME

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return [GLC_UNI_INDEX_FILENAME]

    @staticmethod
    def _expand_prefix_aliases(prefix: str) -> tuple[str, ...]:
        out = [prefix, _normalize_vllm_prefix(prefix)]
        if prefix.startswith("model.language_model."):
            out.append("model." + prefix[len("model.language_model.") :])
        elif prefix.startswith("language_model.model."):
            out.append("model." + prefix[len("language_model.model.") :])
        elif prefix.startswith("model.layers."):
            rest = prefix[len("model.") :]
            out.append("model.language_model." + rest)
            out.append("language_model.model." + rest)
        return tuple(dict.fromkeys(out))

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "GeoRefineFacetBW16VLLMConfig":
        bw16_prefixes: set[str] | None = None
        bw16_moe_prefixes: set[str] | None = None
        tensors = config.get("tensors")
        if isinstance(tensors, Mapping):
            bw16_prefixes = set()
            bw16_moe_prefixes = set()
            for tname, meta in tensors.items():
                if not isinstance(meta, Mapping):
                    continue
                kind = meta.get("kind")
                if kind in ("bw16_gsr64", "bw16_pack6_linear"):
                    p = _strip_weight_suffix(str(tname))
                    for alias in cls._expand_prefix_aliases(p):
                        bw16_prefixes.add(alias)
                    # Also register parent fused module prefixes (qkv_proj, gate_up_proj, in_proj_qkvz)
                    fused = _constituent_to_fused_prefix(p)
                    if fused is not None:
                        for alias in cls._expand_prefix_aliases(fused):
                            bw16_prefixes.add(alias)
                elif kind == "bw16_pack6_moe":
                    p = _strip_weight_suffix(str(tname))
                    for alias in cls._expand_prefix_aliases(p):
                        bw16_moe_prefixes.add(alias)
                    for leaf_suf in (".gate_up_proj", ".down_proj", ".w13_weight", ".w2_weight"):
                        if p.endswith(leaf_suf):
                            parent = p[: -len(leaf_suf)]
                            for alias in cls._expand_prefix_aliases(parent):
                                bw16_moe_prefixes.add(alias)
                            break
        return cls(
            bw16_prefixes=sorted(bw16_prefixes) if bw16_prefixes is not None else None,
            bw16_moe_prefixes=sorted(bw16_moe_prefixes) if bw16_moe_prefixes is not None else None,
            verify_tensor_sha256=bool(config.get("verify_tensor_sha256", False)),
        )

    def _is_bw16_layer(self, prefix: str) -> bool:
        if any(ex in prefix for ex in self.excluded_substrings):
            return False
        if self.bw16_prefixes is not None:
            for alias in self._expand_prefix_aliases(prefix):
                if alias in self.bw16_prefixes:
                    return True
            return False
        # Heuristic fallback when initialized without glc_uni_index.json
        leaf = prefix.rsplit(".", 1)[-1]
        return leaf in (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "qkv_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "gate_up_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_qkvz",
            "out_proj",
        )

    def _is_bw16_moe_layer(self, layer: nn.Module, prefix: str) -> bool:
        if any(ex in prefix for ex in self.excluded_substrings):
            return False
        if self.bw16_moe_prefixes is not None:
            for alias in self._expand_prefix_aliases(prefix):
                if alias in self.bw16_moe_prefixes:
                    return True
            if not self.bw16_moe_prefixes:
                # Manifest exists but had no bw16_pack6_moe entries (e.g. dense model)
                return False
            return False
        # Heuristic fallback when initialized without glc_uni_index.json (e.g. safetensors BW16-Pack6)
        if _is_fused_moe_layer(layer):
            return True
        return prefix.endswith((".experts", ".mlp.experts")) or ".mlp.experts." in prefix

    def get_quant_method(self, layer: nn.Module, prefix: str) -> QuantizeMethodBase | None:
        if _is_fused_moe_layer(layer):
            if self._is_bw16_moe_layer(layer, prefix):
                return FacetBW16FusedMoEMethod(
                    self,
                    prefix=prefix,
                    moe=getattr(layer, "moe_config", None),
                )
            return None
        is_linear = isinstance(layer, nn.Linear) or (
            _VLLMLinearBase is not None and isinstance(layer, _VLLMLinearBase)
        )
        if not is_linear:
            return None
        if self._is_bw16_layer(prefix):
            return FacetBW16HuffLinearMethod(self, prefix=prefix)
        return UnquantizedLinearMethod()

    def get_scaled_act_names(self) -> list[str]:
        return []


# ---------------------------------------------------------------------------
# Prefix Normalization & Direct vLLM `.glcu` Model Loader
# ---------------------------------------------------------------------------
def _strip_weight_suffix(name: str) -> str:
    return name[: -len(".weight")] if name.endswith(".weight") else name


def _normalize_vllm_prefix(prefix: str) -> str:
    """Normalize between HF (`model.language_model.layers...`) and vLLM (`language_model.model.layers...`)."""
    if prefix.startswith("model.language_model."):
        return "language_model.model." + prefix[len("model.language_model.") :]
    if prefix.startswith("language_model.model."):
        return "model.language_model." + prefix[len("language_model.model.") :]
    if prefix == "lm_head":
        return "language_model.lm_head"
    if prefix == "language_model.lm_head":
        return "lm_head"
    if prefix.startswith("model.visual."):
        return "visual." + prefix[len("model.visual.") :]
    if prefix.startswith("visual."):
        return "model.visual." + prefix[len("visual.") :]
    return prefix


def _constituent_to_fused_prefix(prefix: str) -> str | None:
    if "." not in prefix:
        return None
    parent, leaf = prefix.rsplit(".", 1)
    for fused_leaf, constituents in DEFAULT_FUSED_PROJECTION_MAP.items():
        if leaf in constituents:
            return f"{parent}.{fused_leaf}"
    return None


def _resolve_target_module(named_mods: Mapping[str, nn.Module], hf_prefix: str) -> tuple[str, nn.Module] | None:
    if hf_prefix in named_mods:
        return hf_prefix, named_mods[hf_prefix]
    alt = _normalize_vllm_prefix(hf_prefix)
    if alt in named_mods:
        return alt, named_mods[alt]
    return None


def _infer_model_device(model: nn.Module, explicit_device: torch.device | str | None = None) -> torch.device:
    if explicit_device is not None:
        return torch.device(explicit_device)
    first_non_meta: torch.device | None = None
    for p in model.parameters():
        if p.device.type != "meta":
            if p.device.type != "cpu":
                return p.device
            if first_non_meta is None:
                first_non_meta = p.device
    for b in model.buffers():
        if b.device.type != "meta":
            if b.device.type != "cpu":
                return b.device
            if first_non_meta is None:
                first_non_meta = b.device
    if first_non_meta is not None:
        return first_non_meta
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_facet_glcu_weights_into_vllm_model(
    model: nn.Module,
    model_dir: Path | str,
    *,
    device: torch.device | str | None = None,
    verify_manifest: bool = True,
    verify_tensor_sha256: bool = False,
) -> dict[str, Any]:
    """Stream all tensors from a `.glcu` archive directly into a vLLM / PyTorch model."""
    # Opt-in fast path for vLLM MTP speculative draft head (e.g. Qwen3_5MTP) from sidecar safetensors
    if "MTP" in type(model).__name__:
        mtp_sf = os.environ.get("GEOREFINE_FACET_MTP_SAFETENSORS", "").strip()
        if mtp_sf and Path(mtp_sf).is_file():
            from safetensors import safe_open

            def _iter_mtp_weights():
                with safe_open(mtp_sf, framework="pt", device="cpu") as sf:
                    for k in sorted(sf.keys()):
                        if k.startswith("mtp.") or ".mtp." in k:
                            yield k, sf.get_tensor(k)

            load_weights_fn = getattr(model, "load_weights", None)
            if callable(load_weights_fn):
                loaded = load_weights_fn(_iter_mtp_weights())
                n_loaded = len(loaded) if hasattr(loaded, "__len__") else 0
                # Shrink CPU-allocated placeholder embed_tokens/lm_head to 0-byte tensors before
                # vLLM's `device_loading_context` runs `p.data.to(cuda)`; vLLM immediately rebinds
                # them to the target model's shared embed_tokens/lm_head after `load_model`.
                if os.environ.get("GEOREFINE_FACET_CPU_EMBED", "0").strip().lower() in ("1", "true", "yes"):
                    for mname, mod in model.named_modules():
                        if mname.endswith(("embed_tokens", "lm_head")) and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
                            if mod.weight.device.type == "cpu" and mod.weight.numel() > 0:
                                mod.weight = nn.Parameter(torch.empty(0, dtype=mod.weight.dtype, device="cpu"), requires_grad=False)
                print(f"[GeoRefineFacetGLCU] loaded {n_loaded} MTP weights from {mtp_sf}", flush=True)
                return {
                    "schema": "georefine.facet_bw16_vllm_load_receipt.v1",
                    "model_dir": str(model_dir),
                    "mtp_safetensors": mtp_sf,
                    "mtp_loaded": n_loaded,
                }

    reader = GLCUniArchiveReader(model_dir, verify_tensor_sha256=verify_tensor_sha256)
    if verify_manifest:
        reader.verify_manifest_identity()

    target_dev = _infer_model_device(model, device)
    named_mods = dict(model.named_modules())

    # 1. Group BW16 tensors by target module (handling fused qkv_proj, gate_up_proj, in_proj_qkvz,
    #    plus Qwen4 unified `.glcu` kinds: bw16_pack6_moe, bw16_pack6_linear, mmap_q8_ple)
    bw16_groups: dict[str, list[tuple[int, str]]] = {}
    bw16_unmatched: list[str] = []
    torch_tensor_names: list[str] = []
    bw16_pack6_moe_names: list[str] = []
    bw16_pack6_linear_names: list[str] = []
    mmap_ple_names: list[str] = []

    for tname, ent in reader.tensors.items():
        kind = ent.get("kind")
        if kind == "bw16_gsr64":
            hf_pref = _strip_weight_suffix(tname)
            direct = _resolve_target_module(named_mods, hf_pref)
            if direct is not None:
                mod_name, _ = direct
                bw16_groups.setdefault(mod_name, []).append((0, tname))
                continue
            fused_hf = _constituent_to_fused_prefix(hf_pref)
            fused_res = _resolve_target_module(named_mods, fused_hf) if fused_hf is not None else None
            if fused_res is not None:
                mod_name, _ = fused_res
                fused_leaf = mod_name.rsplit(".", 1)[-1]
                leaf = hf_pref.rsplit(".", 1)[-1]
                order = DEFAULT_FUSED_PROJECTION_MAP[fused_leaf].index(leaf)
                bw16_groups.setdefault(mod_name, []).append((order, tname))
            else:
                bw16_unmatched.append(tname)
        elif kind == "torch_tensor":
            torch_tensor_names.append(tname)
        elif kind == "bw16_pack6_moe":
            bw16_pack6_moe_names.append(tname)
        elif kind == "bw16_pack6_linear":
            bw16_pack6_linear_names.append(tname)
        elif kind == "mmap_q8_ple":
            mmap_ple_names.append(tname)

    bw16_loaded = 0
    bw16_resident_bytes = 0
    dense_loaded = 0
    skipped_uninstantiated = 0
    cpu_embed_offloaded = False
    lm_head_quant_mode = _get_lm_head_quant_mode()
    lm_head_resident_bytes = 0

    # Optional opt-in CPU-pinned embedding offload (default-OFF) to free ~2.37 GiB VRAM on 24 GiB cards
    # BEFORE streaming the 400 BW16 matrices. Stored off-parameter (`_cpu_embed_weight`) so vLLM's
    # `device_loading_context` never copies the 2.37 GiB table back onto GPU during post-load processing.
    cpu_embed_mods: dict[str, nn.Module] = {}
    if _env_flag("GEOREFINE_FACET_CPU_EMBED"):
        for mname, mod in named_mods.items():
            if mname.endswith("embed_tokens") and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
                if mod.weight.numel() > 0:
                    with torch.no_grad():
                        w_cpu = torch.empty(mod.weight.shape, dtype=mod.weight.dtype, device="cpu")
                        if target_dev.type == "cuda" and torch.cuda.is_available():
                            w_cpu = w_cpu.pin_memory()
                        mod._cpu_embed_weight = w_cpu  # type: ignore[attr-defined]
                        mod.weight = nn.Parameter(torch.empty(0, dtype=mod.weight.dtype, device="cpu"), requires_grad=False)

                    def _cpu_embed_forward(input_ids: torch.Tensor, _m: nn.Module = mod) -> torch.Tensor:
                        out_dev = input_ids.device
                        w_pin: torch.Tensor = _m._cpu_embed_weight  # type: ignore[attr-defined]
                        if (
                            out_dev.type == "cuda"
                            and w_pin.dtype == torch.bfloat16
                            and (w_pin.shape[1] & 7) == 0
                        ):
                            clib = load_glc_uni_cuda_lib()
                            if clib is not None and hasattr(clib, "glc_uni_gpu_launch_uva_embed_bf16"):
                                flat_ids = (
                                    input_ids.reshape(-1)
                                    if input_ids.dtype == torch.int64
                                    else input_ids.reshape(-1).to(torch.int64)
                                ).contiguous()
                                n_tok = int(flat_ids.numel())
                                hidden = int(w_pin.shape[1])
                                vocab = int(w_pin.shape[0])
                                out = torch.empty((*input_ids.shape, hidden), dtype=torch.bfloat16, device=out_dev)
                                if n_tok > 0:
                                    sp = ctypes.c_void_p(int(torch.cuda.current_stream(out_dev).cuda_stream))
                                    rc = clib.glc_uni_gpu_launch_uva_embed_bf16(
                                        ctypes.c_void_p(w_pin.data_ptr()),
                                        ctypes.c_void_p(flat_ids.data_ptr()),
                                        ctypes.c_void_p(out.data_ptr()),
                                        n_tok,
                                        hidden,
                                        vocab,
                                        sp,
                                    )
                                    if rc != 0:
                                        raise RuntimeError(f"glc_uni_gpu_launch_uva_embed_bf16 failed rc={rc}")
                                return out
                        return F.embedding(input_ids.to("cpu", non_blocking=False), w_pin).to(
                            out_dev, non_blocking=True
                        )

                    mod.forward = _cpu_embed_forward  # type: ignore[method-assign]
                    mod.resident_bytes = lambda: 0  # type: ignore[attr-defined]
                    cpu_embed_mods[mname] = mod
                    cpu_embed_offloaded = True
        if cpu_embed_offloaded and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Optional opt-in per-group-64 quantized lm_head (`GEOREFINE_FACET_LM_HEAD_QUANT=q8|q4`, default-OFF)
    # Works on all devices (CUDA, MPS, CPU) with chunked dequant-matmul (zero dense BF16 peak allocation).
    quant_lm_head_mods: dict[str, nn.Module] = {}
    if lm_head_quant_mode in ("q8", "q4"):
        for mname, mod in named_mods.items():
            if mname.endswith("lm_head") and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
                if mod.weight.numel() > 0:
                    with torch.no_grad():
                        mod.weight = nn.Parameter(
                            torch.empty(0, dtype=mod.weight.dtype, device="cpu"), requires_grad=False
                        )
                    mod.quant_method = FacetQuantizedLMHeadMethod()  # type: ignore[assignment]

                    def _quant_lm_head_forward(
                        x: torch.Tensor, _m: nn.Module = mod
                    ) -> torch.Tensor:
                        bias = getattr(_m, "bias", None)
                        return _m._facet_lm_head_slot(x, bias=bias)  # type: ignore[attr-defined]

                    mod.forward = _quant_lm_head_forward  # type: ignore[method-assign]
                    quant_lm_head_mods[mname] = mod
        if quant_lm_head_mods and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Optional opt-in per-row INT8 lm_head (legacy CUDA fast path, default-OFF)
    int8_lm_head_mods: dict[str, nn.Module] = {}
    if (
        not quant_lm_head_mods
        and target_dev.type == "cuda"
        and os.environ.get("GEOREFINE_FACET_INT8_LM_HEAD", "0").strip().lower() in ("1", "true", "yes")
        and load_glc_uni_cuda_lib() is not None
        and hasattr(load_glc_uni_cuda_lib(), "glc_uni_gpu_launch_int8_rowwise_bf16_gemv")
    ):
        class _FacetINT8LMHeadMethod:
            def process_weights_after_loading(self_m: Any, layer: nn.Module) -> None:
                return None

            def apply(
                self_m: Any,
                layer: nn.Module,
                x: torch.Tensor,
                bias: torch.Tensor | None = None,
            ) -> torch.Tensor:
                w_i8: torch.Tensor = layer._int8_lm_head_weight  # type: ignore[attr-defined]
                sc: torch.Tensor = layer._int8_lm_head_scale  # type: ignore[attr-defined]
                orig_shape = x.shape
                orig_dtype = x.dtype
                x_2d = (x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)).reshape(-1, orig_shape[-1]).contiguous()
                B = int(x_2d.shape[0])
                V, H = int(w_i8.shape[0]), int(w_i8.shape[1])
                y_2d = torch.empty((B, V), dtype=torch.bfloat16, device=x_2d.device)
                if B > 0:
                    clib = load_glc_uni_cuda_lib()
                    assert clib is not None
                    sp = ctypes.c_void_p(int(torch.cuda.current_stream(x_2d.device).cuda_stream))
                    b_bf16 = None
                    if bias is not None:
                        b_bf16 = bias if bias.dtype == torch.bfloat16 else bias.to(torch.bfloat16)
                        b_bf16 = b_bf16.contiguous()
                    rc = clib.glc_uni_gpu_launch_int8_rowwise_bf16_gemv(
                        ctypes.c_void_p(w_i8.data_ptr()),
                        ctypes.c_void_p(sc.data_ptr()),
                        ctypes.c_void_p(b_bf16.data_ptr()) if b_bf16 is not None else None,
                        ctypes.c_void_p(x_2d.data_ptr()),
                        ctypes.c_void_p(y_2d.data_ptr()),
                        B,
                        V,
                        H,
                        sp,
                    )
                    if rc != 0:
                        raise RuntimeError(f"glc_uni_gpu_launch_int8_rowwise_bf16_gemv failed rc={rc}")
                out = y_2d.reshape(*orig_shape[:-1], V)
                return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)

        for mname, mod in named_mods.items():
            if mname.endswith("lm_head") and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
                if mod.weight.numel() > 0:
                    with torch.no_grad():
                        mod.weight = nn.Parameter(
                            torch.empty(0, dtype=mod.weight.dtype, device="cpu"), requires_grad=False
                        )
                    mod.quant_method = _FacetINT8LMHeadMethod()  # type: ignore[assignment]
                    int8_lm_head_mods[mname] = mod
        if int8_lm_head_mods and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Decode & Huffman-pack BW16 matrices in parallel across CPU cores, then bind to VRAM slots.
    import time as _time
    from concurrent.futures import ThreadPoolExecutor

    # Scale worker count safely with both CPU cores and available host RAM (~12 GiB per concurrent MoE layer decode)
    _cpu_n = os.cpu_count() or 8
    _avail_gib = 128.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as _mf:
            for _line in _mf:
                if _line.startswith("MemAvailable:"):
                    _avail_gib = int(_line.split()[1]) / (1024.0 * 1024.0)
                    break
    except OSError:
        pass
    _ram_cap = max(2, int(_avail_gib // 12.0))
    _default_workers = max(1, min(16, _ram_cap, max(4, _cpu_n // 2)))
    _raw_workers = os.environ.get("GEOREFINE_FACET_LOAD_WORKERS", "").strip()
    try:
        n_workers = max(1, min(32, int(_raw_workers))) if _raw_workers else _default_workers
    except ValueError:
        n_workers = _default_workers
    _t_load0 = _time.monotonic()
    _total_bw16 = sum(len(v) for v in bw16_groups.values())
    _next_log = 50

    def _maybe_log_progress() -> None:
        nonlocal _next_log
        if bw16_loaded >= _next_log or bw16_loaded == _total_bw16:
            vram_gib = (
                torch.cuda.memory_allocated(target_dev) / (1024**3)
                if target_dev.type == "cuda" and torch.cuda.is_available()
                else 0.0
            )
            print(
                f"[GeoRefineFacetGLCU] loaded {bw16_loaded}/{_total_bw16} BW16 matrices "
                f"({bw16_resident_bytes / (1024**3):.2f} GiB packed, {vram_gib:.2f} GiB VRAM, "
                f"{_time.monotonic() - _t_load0:.1f}s)",
                flush=True,
            )
            while _next_log <= bw16_loaded:
                _next_log += 50

    use_pack6 = (
        target_dev.type == "cuda"
        and os.environ.get("GEOREFINE_FACET_PACK6", "0").strip().lower() in ("1", "true", "yes")
        and load_glc_uni_cuda_lib() is not None
        and hasattr(load_glc_uni_cuda_lib(), "glc_uni_gpu_launch_bw16_pack6_bf16_gemv")
    )

    def _decode_group(mod_entries: tuple[str, list[tuple[int, str]]]) -> tuple[str, list[BW16HuffPayload]]:
        mname, entries = mod_entries
        ordered = sorted(entries, key=lambda item: item[0])
        with reader.blob_path.open("rb") as local_fh:
            if use_pack6:
                payloads = [reader.decode_bw16_to_pack6(tn, fh=local_fh) for _, tn in ordered]
            else:
                payloads = [reader.decode_bw16_to_huff(tn, fh=local_fh) for _, tn in ordered]
        return mname, payloads

    ordered_groups = [(m, bw16_groups[m]) for m in sorted(bw16_groups)]
    if n_workers > 1 and len(ordered_groups) > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for mod_name, payloads in ex.map(_decode_group, ordered_groups):
                mod = named_mods[mod_name]
                qm = getattr(mod, "quant_method", None)
                if not isinstance(qm, FacetBW16HuffLinearMethod):
                    qm = FacetBW16HuffLinearMethod(GeoRefineFacetBW16VLLMConfig(), prefix=mod_name)
                    mod.quant_method = qm
                qm.bind_payloads(mod, payloads, device=target_dev)
                bw16_loaded += len(payloads)
                bw16_resident_bytes += sum(s.resident_bytes() for s in mod.facet_bw16_slots)
                _maybe_log_progress()
    else:
        with reader.blob_path.open("rb") as fh:
            for mod_name, entries in ordered_groups:
                ordered = sorted(entries, key=lambda item: item[0])
                payloads = [reader.decode_bw16_to_huff(tn, fh=fh) for _, tn in ordered]
                mod = named_mods[mod_name]
                qm = getattr(mod, "quant_method", None)
                if not isinstance(qm, FacetBW16HuffLinearMethod):
                    qm = FacetBW16HuffLinearMethod(GeoRefineFacetBW16VLLMConfig(), prefix=mod_name)
                    mod.quant_method = qm
                qm.bind_payloads(mod, payloads, device=target_dev)
                bw16_loaded += len(payloads)
                bw16_resident_bytes += sum(s.resident_bytes() for s in mod.facet_bw16_slots)
                _maybe_log_progress()

    shard_handles: dict[Path, Any] = {}

    def _get_shard_fh(shard_p: Path) -> Any:
        h = shard_handles.get(shard_p)
        if h is None:
            h = shard_p.open("rb")
            shard_handles[shard_p] = h
        return h

    try:
        # Stream non-BW16 `torch_tensor` weights via `model.load_weights` if present, else direct copy
        has_visual = any(k.startswith(("visual.", "model.visual.")) for k in named_mods)
        has_mtp = any(k.startswith(("mtp.", "model.mtp.")) for k in named_mods)

        def _iter_torch_weights():
            nonlocal dense_loaded, skipped_uninstantiated, lm_head_resident_bytes
            for tn in sorted(torch_tensor_names):
                if (tn.startswith("model.visual.") or tn.startswith("visual.")) and not has_visual:
                    skipped_uninstantiated += 1
                    continue
                if (tn.startswith("mtp.") or tn.startswith("model.mtp.")) and not has_mtp:
                    skipped_uninstantiated += 1
                    continue
                if callable(load_weights_fn) and (".rotary_emb." in tn or tn.startswith("rotary_emb.")):
                    skipped_uninstantiated += 1
                    continue
                ent = reader.tensors[tn]
                sfh = _get_shard_fh(reader.shard_path_for(ent))
                t = reader.decode_torch_tensor(tn, fh=sfh)
                dense_loaded += 1
                if cpu_embed_mods and tn.endswith("embed_tokens.weight"):
                    for _em in cpu_embed_mods.values():
                        with torch.no_grad():
                            _em._cpu_embed_weight.copy_(t.to(dtype=_em._cpu_embed_weight.dtype))  # type: ignore[attr-defined]
                    continue
                if quant_lm_head_mods and tn.endswith("lm_head.weight"):
                    slot = FacetQuantizedLMHeadSlot(t, mode=lm_head_quant_mode, device=target_dev)
                    lm_head_resident_bytes += slot.resident_bytes()
                    for _lm in quant_lm_head_mods.values():
                        _lm._facet_lm_head_slot = slot  # type: ignore[attr-defined]
                        _lm.resident_bytes = slot.resident_bytes  # type: ignore[attr-defined]
                    print(
                        f"[GeoRefineFacetGLCU] quantized {tn} ({slot.vocab_size}x{slot.hidden_size}) -> "
                        f"per-group-{slot.group_size} {slot.mode.upper()} "
                        f"({slot.resident_bytes() / (1024**3):.2f} GiB VRAM)",
                        flush=True,
                    )
                    continue
                if int8_lm_head_mods and tn.endswith("lm_head.weight"):
                    V, H = int(t.shape[0]), int(t.shape[1])
                    w_i8_cpu = torch.empty((V, H), dtype=torch.int8, device="cpu")
                    sc_cpu = torch.empty((V,), dtype=torch.float32, device="cpu")
                    chunk_rows = 16384
                    with torch.no_grad():
                        for r0 in range(0, V, chunk_rows):
                            r1 = min(r0 + chunk_rows, V)
                            blk = t[r0:r1].float()
                            rmax = blk.abs().amax(dim=1).clamp(min=1e-8)
                            sc = rmax / 127.0
                            w_i8_cpu[r0:r1] = (blk / sc.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
                            sc_cpu[r0:r1] = sc
                        w_i8_gpu = w_i8_cpu.to(device=target_dev, non_blocking=False).contiguous()
                        sc_gpu = sc_cpu.to(device=target_dev, non_blocking=False).contiguous()
                    for _lm in int8_lm_head_mods.values():
                        _lm._int8_lm_head_weight = w_i8_gpu  # type: ignore[attr-defined]
                        _lm._int8_lm_head_scale = sc_gpu  # type: ignore[attr-defined]
                    print(
                        f"[GeoRefineFacetGLCU] quantized {tn} ({V}x{H}) -> per-row INT8 "
                        f"({(w_i8_gpu.nbytes + sc_gpu.nbytes) / (1024**3):.2f} GiB VRAM)",
                        flush=True,
                    )
                    continue
                yield tn, t

        load_weights_fn = getattr(model, "load_weights", None)
        if callable(load_weights_fn):
            load_weights_fn(_iter_torch_weights())
        else:
            named_params = dict(model.named_parameters())
            named_bufs = dict(model.named_buffers())
            for tn, t in _iter_torch_weights():
                _cands = [tn, _normalize_vllm_prefix(tn)]
                if tn.startswith("model.language_model."):
                    _cands.append("model." + tn[len("model.language_model."):])
                elif tn.startswith("language_model.model."):
                    _cands.append("model." + tn[len("language_model.model."):])
                cand_names = tuple(dict.fromkeys(_cands))
                bound = False
                for cn in cand_names:
                    if cn in named_params:
                        p_target = named_params[cn]
                        with torch.no_grad():
                            if p_target.is_meta:
                                parent_n, _, leaf_n = cn.rpartition(".")
                                parent_m = named_mods[parent_n] if parent_n else model
                                new_p = nn.Parameter(
                                    t.to(device=target_dev, dtype=t.dtype),
                                    requires_grad=p_target.requires_grad,
                                )
                                setattr(parent_m, leaf_n, new_p)
                                named_params[cn] = new_p
                            else:
                                p_target.data.copy_(t.to(device=p_target.device, dtype=p_target.dtype))
                        bound = True
                        break
                    if cn in named_bufs:
                        b_target = named_bufs[cn]
                        with torch.no_grad():
                            if b_target.is_meta:
                                parent_n, _, leaf_n = cn.rpartition(".")
                                parent_m = named_mods[parent_n] if parent_n else model
                                new_b = t.to(device=target_dev, dtype=t.dtype)
                                parent_m.register_buffer(
                                    leaf_n,
                                    new_b,
                                    persistent=(leaf_n not in getattr(parent_m, "_non_persistent_buffers_set", set())),
                                )
                                named_bufs[cn] = new_b
                            else:
                                b_target.data.copy_(t.to(device=b_target.device, dtype=b_target.dtype))
                        bound = True
                        break
                if not bound:
                    skipped_uninstantiated += 1
    finally:
        for _sh in shard_handles.values():
            try:
                _sh.close()
            except Exception:
                pass

    # Bind 0-GiB OS-mmap Q8 PLE tables directly from `.glcu` (if present)
    ple_tables_mapped = 0
    moe_layers_bound = 0
    if mmap_ple_names or bw16_pack6_moe_names or bw16_pack6_linear_names:
        from georefine_runtime.qwen4_facet_torch import (
            FacetBW16Linear,
            FacetBW16MoE,
            MmapQ8PLEEmbeddingTorch,
            _normalize_safetensors_key_candidates,
            _resolve_layers_list,
        )

        layers_list = _resolve_layers_list(model)
        use_scales_f16 = _env_flag("GEOREFINE_FACET_SCALES_F16")

        if mmap_ple_names and layers_list is not None:
            for pname in sorted(mmap_ple_names):
                pinfo = reader.get_mmap_ple_info(pname)
                V_ple, D_ple = pinfo["shape"][0], pinfo["shape"][1]
                layer_target: int | None = None
                if "layers." in pname:
                    try:
                        layer_target = int(pname.split("layers.")[1].split(".")[0])
                    except ValueError:
                        layer_target = None
                for lidx, layer in enumerate(layers_list):
                    if layer_target is not None and lidx != layer_target:
                        continue
                    ple_mod = getattr(layer, "ple", None)
                    if ple_mod is not None and hasattr(ple_mod, "ple_embedding"):
                        ple_mod.ple_embedding.ngram_embedding = MmapQ8PLEEmbeddingTorch.from_glcu(
                            pinfo["shard_path"],
                            pinfo["q8_file_offset"],
                            pinfo["scale_file_offset"],
                            V_ple,
                            D_ple,
                            tensor_name=pname,
                        )
                        ple_tables_mapped += 1

        if bw16_pack6_moe_names and layers_list is not None:
            cfg_path = reader.model_dir / "config.json"
            cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
            text_cfg = cfg_dict.get("text_config", cfg_dict) if isinstance(cfg_dict, dict) else {}
            resolved_top_k = int(text_cfg.get("num_experts_per_tok", cfg_dict.get("num_experts_per_tok", 8)))

            moe_layer_names: dict[int, dict[str, str]] = {}
            for mname in sorted(bw16_pack6_moe_names):
                if "layers." not in mname:
                    continue
                lidx = int(mname.split("layers.")[1].split(".")[0])
                if ".mlp.experts.gate_up_proj" in mname:
                    moe_layer_names.setdefault(lidx, {})["gu"] = mname
                elif ".mlp.experts.down_proj" in mname:
                    moe_layer_names.setdefault(lidx, {})["dn"] = mname

            valid_moe_layers = [
                (lidx, pair["gu"], pair["dn"])
                for lidx, pair in sorted(moe_layer_names.items())
                if "gu" in pair and "dn" in pair and lidx < len(layers_list)
            ]

            def _decode_moe_layer(item: tuple[int, str, str]) -> tuple[int, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
                lidx_i, gu_name, dn_name = item
                gu_d = reader.decode_bw16_pack6_group(gu_name)
                dn_d = reader.decode_bw16_pack6_group(dn_name)
                return lidx_i, gu_d, dn_d

            def _bind_moe_layer(lidx_i: int, gu_d: dict[str, torch.Tensor], dn_d: dict[str, torch.Tensor]) -> None:
                nonlocal bw16_resident_bytes, moe_layers_bound
                gu_m = [int(v) for v in gu_d["meta"].tolist()]
                dn_m = [int(v) for v in dn_d["meta"].tolist()]
                gu_meta_t = (gu_m[0], gu_m[1], gu_m[2], bool(gu_m[3]), bool(gu_m[4]))
                dn_meta_t = (dn_m[0], dn_m[1], dn_m[2], bool(dn_m[3]), bool(dn_m[4]))
                old_mlp = layers_list[lidx_i].mlp
                experts_mod = getattr(old_mlp, "experts", None)
                routed_mod = getattr(experts_mod, "routed_experts", None) if experts_mod is not None else None
                target_experts_mod = None
                experts_qm = None
                for _cand_em in (routed_mod, experts_mod):
                    if _cand_em is None:
                        continue
                    _cand_qm = getattr(_cand_em, "quant_method", None)
                    if _cand_qm is not None and hasattr(_cand_qm, "bind_packed_experts"):
                        target_experts_mod = _cand_em
                        experts_qm = _cand_qm
                        break
                if target_experts_mod is not None and experts_qm is not None:
                    bw16_resident_bytes += int(
                        experts_qm.bind_packed_experts(
                            target_experts_mod,
                            gu_d,
                            gu_meta_t,
                            dn_d,
                            dn_meta_t,
                            top_k=resolved_top_k,
                            device=target_dev,
                            scales_f16=use_scales_f16,
                        )
                    )
                    moe_layers_bound += 1
                    return
                new_mlp = FacetBW16MoE(
                    gate=getattr(old_mlp, "gate"),
                    shared_expert=getattr(old_mlp, "shared_expert", None),
                    shared_expert_gate=getattr(old_mlp, "shared_expert_gate", None),
                    gu_packed=gu_d,
                    gu_meta=gu_meta_t,
                    dn_packed=dn_d,
                    dn_meta=dn_meta_t,
                    top_k=resolved_top_k,
                    device=target_dev,
                    scales_f16=use_scales_f16,
                )
                layers_list[lidx_i].mlp = new_mlp
                bw16_resident_bytes += new_mlp.resident_bytes()
                moe_layers_bound += 1

            if n_workers > 1 and len(valid_moe_layers) > 1:
                from concurrent.futures import FIRST_COMPLETED, wait as _wait_futures

                _max_inflight = min(n_workers, len(valid_moe_layers))
                _pending: set[Any] = set()
                _it = iter(valid_moe_layers)
                with ThreadPoolExecutor(max_workers=_max_inflight) as ex:
                    for _ in range(_max_inflight):
                        _nxt = next(_it, None)
                        if _nxt is not None:
                            _pending.add(ex.submit(_decode_moe_layer, _nxt))
                    while _pending:
                        _done, _pending = _wait_futures(_pending, return_when=FIRST_COMPLETED)
                        for _fut in _done:
                            lidx_i, gu_d, dn_d = _fut.result()
                            _bind_moe_layer(lidx_i, gu_d, dn_d)
                            del gu_d, dn_d
                            _nxt = next(_it, None)
                            if _nxt is not None:
                                _pending.add(ex.submit(_decode_moe_layer, _nxt))
            else:
                for item in valid_moe_layers:
                    lidx_i, gu_d, dn_d = _decode_moe_layer(item)
                    _bind_moe_layer(lidx_i, gu_d, dn_d)

        sorted_pack6_linears = sorted(bw16_pack6_linear_names)
        if sorted_pack6_linears:
            def _decode_pack6_lin(lname_i: str) -> tuple[str, dict[str, torch.Tensor]]:
                return lname_i, reader.decode_bw16_pack6_group(lname_i)

            def _bind_pack6_lin(lname_i: str, parts: dict[str, torch.Tensor]) -> None:
                nonlocal bw16_resident_bytes, bw16_loaded
                from georefine_runtime.qwen4_facet_torch import parse_bw16_pack6_linear_meta

                meta_vals = [int(v) for v in parts["meta"].tolist()] if "meta" in parts else []
                fwht64, fwht64_seq = parse_bw16_pack6_linear_meta(meta_vals)
                mod_prefix = _strip_weight_suffix(lname_i)
                target_mod_name = None
                for cand in _normalize_safetensors_key_candidates(mod_prefix):
                    if cand in named_mods:
                        target_mod_name = cand
                        break
                if target_mod_name is None:
                    return
                parent_name, _, leaf_name = target_mod_name.rpartition(".")
                parent_mod = named_mods[parent_name] if parent_name else model
                old_lin = getattr(parent_mod, leaf_name)
                new_lin = FacetBW16Linear(
                    parts["p0"],
                    parts["p1"],
                    parts["p2"],
                    group_scale=parts.get("group_scale"),
                    row_scale=parts.get("row_scale"),
                    cid=parts.get("cid"),
                    esc_row_ptr=parts.get("esc_row_ptr"),
                    esc_col=parts.get("esc_col"),
                    esc_z=parts.get("esc_z"),
                    bias=getattr(old_lin, "bias", None),
                    fwht64=fwht64,
                    fwht64_sequency=fwht64_seq,
                    device=target_dev,
                    scales_f16=use_scales_f16,
                )
                setattr(parent_mod, leaf_name, new_lin)
                bw16_resident_bytes += new_lin.resident_bytes()
                bw16_loaded += 1

            if n_workers > 1 and len(sorted_pack6_linears) > 1:
                with ThreadPoolExecutor(max_workers=min(n_workers, len(sorted_pack6_linears))) as ex:
                    for lname_i, parts in ex.map(_decode_pack6_lin, sorted_pack6_linears):
                        _bind_pack6_lin(lname_i, parts)
            else:
                for lname_i in sorted_pack6_linears:
                    _, parts = _decode_pack6_lin(lname_i)
                    _bind_pack6_lin(lname_i, parts)

    return {
        "schema": "georefine.vllm_facet_glcu_load_receipt.v1",
        "model_dir": str(reader.model_dir),
        "blob_file": str(reader.manifest["blob_file"]),
        "bw16_loaded": bw16_loaded,
        "bw16_modules_bound": len(bw16_groups),
        "bw16_unmatched": bw16_unmatched,
        "bw16_resident_bytes": bw16_resident_bytes,
        "moe_layers_bound": moe_layers_bound,
        "ple_tables_mapped": ple_tables_mapped,
        "ple_gpu_bytes": 0,
        "dense_loaded": dense_loaded,
        "skipped_uninstantiated": skipped_uninstantiated,
        "device": str(target_dev),
        "cpu_embed_offloaded": cpu_embed_offloaded,
        "lm_head_quant_mode": lm_head_quant_mode,
        "lm_head_resident_bytes": lm_head_resident_bytes,
        "scales_f16": _env_flag("GEOREFINE_FACET_SCALES_F16"),
    }


class GeoRefineFacetGLCUModelLoader(BaseModelLoader):
    """Native vLLM `BaseModelLoader` for BOTH `.glcu` and `safetensors + BW16-Pack6 + PLE` Facet checkpoints."""

    LOAD_FORMAT: str = FACET_GLCU_LOAD_FORMAT

    def __init__(self, load_config: Any = None, *, device: torch.device | str | None = None) -> None:
        super().__init__(load_config)
        self.device = device
        self.last_load_receipt: dict[str, Any] | None = None
        self._resolved_local_dir: Path | None = None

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
    def detect_format(cls, model_path_or_config: Any) -> str | None:
        ref = cls._extract_model_ref(model_path_or_config)
        if not ref:
            return None
        p = Path(ref)
        if not p.is_dir():
            return None
        if (p / GLC_UNI_INDEX_FILENAME).is_file():
            return "glcu"
        try:
            from georefine_runtime.qwen4_facet_torch import detect_facet_repo_format

            return detect_facet_repo_format(p)
        except ImportError:
            return None

    @classmethod
    def is_facet_glcu_model(cls, model_path_or_config: Any) -> bool:
        return cls.detect_format(model_path_or_config) is not None

    @classmethod
    def is_facet_model(cls, model_path_or_config: Any) -> bool:
        return cls.detect_format(model_path_or_config) is not None

    def _resolve_model_dir(self, model_config: Any) -> Path:
        if self._resolved_local_dir is not None and self._resolved_local_dir.is_dir():
            return self._resolved_local_dir
        ref = self._extract_model_ref(model_config)
        if not ref:
            raise ValueError("GeoRefineFacetGLCUModelLoader requires model_config.model")
        p = Path(ref)
        if p.is_dir():
            self._resolved_local_dir = p
            return p
        try:
            from huggingface_hub import snapshot_download

            downloaded = Path(snapshot_download(repo_id=ref))
            self._resolved_local_dir = downloaded
            return downloaded
        except ImportError as exc:
            raise FileNotFoundError(
                f"Expected local Selenite-Facet directory (.glcu or safetensors+BW16-Pack6): {ref}"
            ) from exc

    def download_model(self, model_config: Any) -> None:
        p = self._resolve_model_dir(model_config)
        if self.detect_format(p) is None:
            raise FileNotFoundError(
                f"Directory {p} is neither a .glcu archive ({GLC_UNI_INDEX_FILENAME}) "
                f"nor a BW16-Pack6 safetensors Facet checkpoint"
            )

    def create_model(self, vllm_config: Any, model_config: Any, prefix: str = "") -> nn.Module:
        # Ensure vLLM 0.36+ never falls back to UnquantizedFusedMoEMethod when `--load-format georefine_facet`
        # is used without an explicit `--quantization georefine_facet_bw16` flag.
        if vllm_config is not None and getattr(vllm_config, "quant_config", None) is None:
            ref = self._extract_model_ref(model_config)
            idx_path = Path(ref) / GLC_UNI_INDEX_FILENAME if ref and Path(ref).is_dir() else None
            if idx_path is not None and idx_path.is_file():
                try:
                    manifest = json.loads(idx_path.read_text(encoding="utf-8"))
                    vllm_config.quant_config = GeoRefineFacetBW16VLLMConfig.from_config(manifest)
                except Exception:
                    vllm_config.quant_config = GeoRefineFacetBW16VLLMConfig()
            else:
                vllm_config.quant_config = GeoRefineFacetBW16VLLMConfig()

        use_cpu_embed = _env_flag("GEOREFINE_FACET_CPU_EMBED")
        use_int8_lm_head = _env_flag("GEOREFINE_FACET_INT8_LM_HEAD")
        use_quant_lm_head = _get_lm_head_quant_mode() != "none"
        if use_cpu_embed or use_int8_lm_head or use_quant_lm_head:
            # Prevent VocabParallelEmbedding and/or ParallelLMHead from allocating
            # 2.37 GiB BF16 on GPU before CPU-pinned UVA offload / quantized lm_head binds.
            try:
                vpe_mod = importlib.import_module("vllm.model_executor.layers.vocab_parallel_embedding")
                uem_cls = getattr(vpe_mod, "UnquantizedEmbeddingMethod", None)
                orig_cw = getattr(uem_cls, "create_weights", None) if uem_cls is not None else None
            except Exception:
                uem_cls, orig_cw = None, None

            if uem_cls is not None and callable(orig_cw):
                is_mtp_arch = any("MTP" in str(a) for a in (getattr(model_config, "architectures", None) or ()))

                def _cpu_embed_create_weights(self_m: Any, layer: Any, *args: Any, **kwargs: Any) -> Any:
                    lname = type(layer).__name__
                    if (use_cpu_embed and lname == "VocabParallelEmbedding") or (
                        (use_int8_lm_head or use_quant_lm_head or (use_cpu_embed and is_mtp_arch))
                        and lname == "ParallelLMHead"
                    ):
                        with torch.device("cpu"):
                            return orig_cw(self_m, layer, *args, **kwargs)
                    return orig_cw(self_m, layer, *args, **kwargs)

                uem_cls.create_weights = _cpu_embed_create_weights
                try:
                    return super().create_model(vllm_config, model_config, prefix=prefix)
                finally:
                    uem_cls.create_weights = orig_cw
        return super().create_model(vllm_config, model_config, prefix=prefix)

    def load_weights(self, model: nn.Module, model_config: Any) -> None:
        p = self._resolve_model_dir(model_config)
        fmt = self.detect_format(p)
        if fmt == "safetensors_bw16_pack6":
            from georefine_runtime.qwen4_facet_torch import (
                load_facet_safetensors_weights_into_model,
            )

            self.last_load_receipt = load_facet_safetensors_weights_into_model(
                model,
                p,
                device=self.device,
            )
            return
        self.last_load_receipt = load_facet_glcu_weights_into_vllm_model(
            model,
            p,
            device=self.device,
            verify_manifest=True,
            verify_tensor_sha256=False,
        )


GeoRefineFacetModelLoader = GeoRefineFacetGLCUModelLoader


def register_facet_bw16_vllm_plugin() -> dict[str, Any]:
    """Idempotently register `georefine_facet_bw16` / `georefine_facet` quant configs and loaders in vLLM."""
    registered: dict[str, Any] = {}
    try:
        qmod = importlib.import_module("vllm.model_executor.layers.quantization")
    except ImportError:
        return registered

    register_fn = getattr(qmod, "register_quantization_config", None)
    q_methods = getattr(qmod, "QUANTIZATION_METHODS", None)
    custom_methods = getattr(qmod, "_CUSTOM_QUANTIZATION_METHODS", None)

    for qname in (GeoRefineFacetBW16VLLMConfig.get_name(), FACET_QUANT_NAME):
        if callable(register_fn):
            existing = None
            if isinstance(custom_methods, dict) and qname in custom_methods:
                existing = custom_methods[qname]
            elif isinstance(q_methods, dict) and qname in q_methods:
                existing = q_methods[qname]
            if existing is None:
                register_fn(qname)(GeoRefineFacetBW16VLLMConfig)
            elif existing is not GeoRefineFacetBW16VLLMConfig:
                raise ValueError(f"Quantization plugin collision for {qname!r}: {existing!r}")
            registered[qname] = GeoRefineFacetBW16VLLMConfig
        elif isinstance(q_methods, dict):
            q_methods[qname] = GeoRefineFacetBW16VLLMConfig
            registered[qname] = GeoRefineFacetBW16VLLMConfig

    try:
        ml_mod = importlib.import_module("vllm.model_executor.model_loader")
    except ImportError:
        return registered

    loader_register_fn = getattr(ml_mod, "register_model_loader", None)
    if callable(loader_register_fn):
        for lfmt in (FACET_GLCU_LOAD_FORMAT, FACET_LOAD_FORMAT):
            try:
                loader_register_fn(lfmt)(GeoRefineFacetGLCUModelLoader)
            except ValueError:
                pass
            registered[lfmt] = GeoRefineFacetGLCUModelLoader

    orig_get_loader = getattr(ml_mod, "get_model_loader", None)
    if callable(orig_get_loader) and not getattr(orig_get_loader, "_georefine_facet_wrapped", False):

        @functools.wraps(orig_get_loader)
        def _facet_get_model_loader(load_config: Any, *args: Any, **kwargs: Any) -> Any:
            fmt = str(getattr(load_config, "load_format", "") or "").strip().lower()
            if fmt in (FACET_GLCU_LOAD_FORMAT, FACET_LOAD_FORMAT):
                return GeoRefineFacetGLCUModelLoader(load_config)
            if fmt in ("", "auto", "georefine_packed"):
                mc = kwargs.get("model_config") or (args[0] if args else None)
                if mc is None:
                    mc = getattr(load_config, "model_config", None) or getattr(load_config, "model", None)
                if mc is not None and GeoRefineFacetGLCUModelLoader.is_facet_model(mc):
                    return GeoRefineFacetGLCUModelLoader(load_config)
            return orig_get_loader(load_config, *args, **kwargs)

        _facet_get_model_loader._georefine_facet_wrapped = True  # type: ignore[attr-defined]
        ml_mod.get_model_loader = _facet_get_model_loader
        registered[FACET_GLCU_LOAD_FORMAT] = GeoRefineFacetGLCUModelLoader
        registered[FACET_LOAD_FORMAT] = GeoRefineFacetGLCUModelLoader

    return registered


__all__ = [
    "BW16_COVOL",
    "BW16_HUFF_LMAX",
    "BW16_SPLIT_K",
    "BW16DecodedTensor",
    "BW16HuffPayload",
    "DEFAULT_EXCLUDED_BW16_SUBSTRINGS",
    "DEFAULT_FUSED_PROJECTION_MAP",
    "FACET_BW16_QUANT_NAME",
    "FACET_GLCU_LOAD_FORMAT",
    "GLC_UNI_INDEX_FILENAME",
    "GLC_UNI_MAGIC",
    "GLCUniArchiveReader",
    "FacetBW16FusedMoEMethod",
    "FacetBW16HuffLinearMethod",
    "FacetBW16HuffSlot",
    "FacetQuantizedLMHeadMethod",
    "FacetQuantizedLMHeadSlot",
    "GeoRefineFacetBW16VLLMConfig",
    "GeoRefineFacetGLCUModelLoader",
    "RM14_MASKS_U16",
    "VLLM_AVAILABLE",
    "VLLM_MODEL_LOADER_AVAILABLE",
    "apply_block64_mat",
    "dequant_bw16_huff_f32_py",
    "hadamard_64_sequency",
    "hadamard_64_sylvester",
    "load_facet_glcu_weights_into_vllm_model",
    "load_glc_uni_core_lib",
    "load_glc_uni_cuda_lib",
    "make_biip_signs",
    "pack_bw16_huff_gsr64",
    "register_facet_bw16_vllm_plugin",
]
