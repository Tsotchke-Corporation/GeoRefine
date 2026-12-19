"""NVIDIA CUDA (+ CPU/MPS fallback) PyTorch runtime for Qwen4 Facet (`safetensors + BW16-Pack6 + PLE`).

Supports direct compressed loading and inference of `Selenite-Qwen4-35B-A3B-Facet` (and
`Selenite-Qwen4-35B-A3B-Abliterated-Facet`) checkpoints on NVIDIA GPUs (as well as CPU and
Apple Silicon MPS) without dense BF16 expert materialization:

  - `detect_facet_repo_format(model_dir)`:
      Auto-detects `.glcu` (`glc_uni_index.json`) vs `safetensors + BW16-Pack6 + PLE`
      (`fn_ple_store/ple_manifest.json` or BW16-Pack6 safetensors keys).
  - `MmapQ8PLEEmbeddingTorch`:
      Zero-GPU-RAM (`0.0 GiB` VRAM) OS-mmap-backed 8-bit per-row PLE N-gram table.
  - `FacetBW16Linear`:
      2D BW16-Pack6 linear layer with CUDA `libglc_uni_cuda` dispatch (when available and
      compatible) and vectorized PyTorch fallback on CUDA/MPS/CPU, supporting `fwht64`,
      per-group-64 `group_scale` (respecting `GEOREFINE_FACET_SCALES_F16=1`), optional
      RM(1,4) `cid` parity, and CSR tail escapes (`|z| > 31`).
  - `FacetBW16MoE`:
      Drop-in Qwen4 MoE block keeping all routed experts packed in BW16-Pack6 on GPU and
      evaluating only the `top_k` active experts per token (~32.1 GiB total VRAM on 35B-A3B).
  - `load_facet_safetensors_weights_into_model` & `load_facet_model`:
      Unified loaders supporting both `.glcu` and `safetensors + BW16-Pack6 + PLE` repos
      with Low-VRAM flags (`GEOREFINE_FACET_CPU_EMBED`, `GEOREFINE_FACET_LM_HEAD_QUANT`,
      `GEOREFINE_FACET_SCALES_F16`).
"""
from __future__ import annotations

import ctypes
import functools
import json
import mmap
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False

from georefine_runtime.vllm_facet_bw16_plugin import (
    GLC_UNI_INDEX_FILENAME,
    RM14_MASKS_U16,
    FacetQuantizedLMHeadMethod,
    FacetQuantizedLMHeadSlot,
    _env_flag,
    _get_lm_head_quant_mode,
    _infer_model_device,
    apply_block64_mat,
    hadamard_64_sequency,
    hadamard_64_sylvester,
    load_facet_glcu_weights_into_vllm_model,
    load_glc_uni_cuda_lib,
)

BW16_PACK6_SUFFIXES: tuple[str, ...] = (
    ".p0",
    ".p1",
    ".p2",
    ".group_scale",
    ".row_scale",
    ".cid",
    ".esc_row_ptr",
    ".esc_expert_offset",
    ".esc_col",
    ".esc_z",
    ".meta",
)

# Alternate naming aliases supported for detection/compatibility
_ALT_BW16_PACK6_MARKERS: tuple[str, ...] = (
    ".bw16_pack6",
    ".bw16_scales",
    ".bw16_esc_col",
    ".bw16_esc_z",
)


def _parse_safetensors_header(fpath: str | Path) -> Tuple[int, Dict[str, Any]]:
    with open(fpath, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + hdr_len, hdr


def _find_ple_manifest(mdir: Path) -> Path | None:
    for rel in ("fn_ple_store/ple_manifest.json", "ple_store/ple_manifest.json", "ple_manifest.json"):
        p = mdir / rel
        if p.is_file():
            return p
    return None


def _is_bw16_pack6_key_set(keys: Sequence[str]) -> bool:
    has_p0 = False
    has_p1 = False
    has_p2 = False
    for k in keys:
        if k.endswith(".p0"):
            has_p0 = True
        elif k.endswith(".p1"):
            has_p1 = True
        elif k.endswith(".p2"):
            has_p2 = True
        elif any(k.endswith(m) for m in _ALT_BW16_PACK6_MARKERS):
            return True
        if has_p0 and has_p1 and has_p2:
            return True
    return False


def detect_facet_repo_format(model_path_or_config: Any) -> str | None:
    """Detect Selenite-Facet checkpoint format: `'glcu'`, `'safetensors_bw16_pack6'`, or `None`."""
    ref: str | None = None
    if isinstance(model_path_or_config, (str, os.PathLike)):
        ref = os.fspath(model_path_or_config) or None
    elif isinstance(model_path_or_config, Mapping):
        val = model_path_or_config.get("model")
        ref = os.fspath(val) if isinstance(val, (str, os.PathLike)) else None
    elif model_path_or_config is not None:
        val = getattr(model_path_or_config, "model", None)
        ref = os.fspath(val) if isinstance(val, (str, os.PathLike)) else None

    if not ref:
        return None
    p = Path(ref)
    if not p.is_dir():
        return None

    # 1. GLC-UNI1 (.glcu) archive (e.g. Selenite-Qwen3.8-27B-Facet)
    if (p / GLC_UNI_INDEX_FILENAME).is_file():
        return "glcu"

    # 2. Qwen4 Facet safetensors + BW16-Pack6 + PLE
    if _find_ple_manifest(p) is not None:
        return "safetensors_bw16_pack6"

    idx_path = p / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            wmap = idx.get("weight_map")
            if isinstance(wmap, Mapping) and _is_bw16_pack6_key_set(list(wmap.keys())):
                return "safetensors_bw16_pack6"
        except Exception:
            pass

    for sf_path in sorted(p.glob("*.safetensors")):
        try:
            _, hdr = _parse_safetensors_header(sf_path)
            if _is_bw16_pack6_key_set([k for k in hdr.keys() if k != "__metadata__"]):
                return "safetensors_bw16_pack6"
        except Exception:
            continue

    return None


# ---------------------------------------------------------------------------
# 0-GiB GPU OS-mmap 8-bit Per-Row PLE N-gram Embedding (PyTorch / CUDA / CPU)
# ---------------------------------------------------------------------------
class MmapQ8PLEEmbeddingTorch(nn.Module):
    """Zero-GPU-RAM OS-mmap-backed 8-bit per-row PLE N-gram embedding table for PyTorch.

    Reads only the few rows needed per token (`int8[D]` + `float16` scale) directly from
    the OS page-cached `fn_ple_store/*.safetensors` file on NVMe SSD, keeping GPU VRAM
    resident bytes at exactly `0`.
    """

    supports_prefetch: bool = False

    def dequantize(
        self,
        x: torch.Tensor,
        dtype: torch.dtype | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        del args, kwargs
        return x.to(dtype=dtype) if dtype is not None and x.dtype != dtype else x

    def __init__(
        self,
        ple_file: str | Path,
        tensor_name: str,
        num_rows: int,
        dims: int,
        *,
        q8_base: int | None = None,
        sc_base: int | None = None,
    ) -> None:
        super().__init__()
        self._fpath = str(ple_file)
        self._tensor_name = str(tensor_name)
        self._num_rows = int(num_rows)
        self._dims = int(dims)
        self._fh = open(self._fpath, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        if q8_base is not None and sc_base is not None:
            self._q8_base = int(q8_base)
            self._sc_base = int(sc_base)
        else:
            data_start, hdr = _parse_safetensors_header(self._fpath)
            q8_key = f"{self._tensor_name}.q8"
            sc_key = f"{self._tensor_name}.scale"
            if q8_key not in hdr or sc_key not in hdr:
                self.close()
                raise KeyError(f"Missing {q8_key!r} or {sc_key!r} in PLE file {self._fpath}")
            self._q8_base = data_start + int(hdr[q8_key]["data_offsets"][0])
            self._sc_base = data_start + int(hdr[sc_key]["data_offsets"][0])
        self._q8_view: np.ndarray | None = np.frombuffer(
            self._mm, dtype=np.int8, count=self._num_rows * self._dims, offset=self._q8_base
        ).reshape(self._num_rows, self._dims)
        self._sc_view: np.ndarray | None = np.frombuffer(
            self._mm, dtype=np.float16, count=self._num_rows, offset=self._sc_base
        )

    @classmethod
    def from_glcu(
        cls,
        glcu_file: str | Path,
        q8_file_offset: int,
        scale_file_offset: int,
        num_rows: int,
        dims: int,
        *,
        tensor_name: str = "ple.ngram_embedding",
    ) -> "MmapQ8PLEEmbeddingTorch":
        """Open a 4096-byte page-aligned raw Q8 PLE table directly inside a `.glcu` file (0 GPU VRAM)."""
        return cls(
            glcu_file,
            tensor_name,
            num_rows,
            dims,
            q8_base=int(q8_file_offset),
            sc_base=int(scale_file_offset),
        )

    @property
    def weight(self) -> torch.Tensor:
        """0-byte CPU stub so transformers' `.weight.device`/`.weight.dtype` checks work cleanly."""
        stub = getattr(self, "_weight_stub", None)
        if stub is None:
            stub = torch.empty(0, dtype=torch.bfloat16, device="cpu")
            self._weight_stub = stub
        return stub

    def resident_bytes(self) -> int:
        """GPU VRAM bytes resident on-device (always 0 — backed by host OS mmap)."""
        return 0

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        out_dev = indices.device
        idx_np = indices.detach().to("cpu", dtype=torch.int64).numpy()
        orig_shape = idx_np.shape
        flat = idx_np.reshape(-1)
        D = self._dims
        q8_view = self._q8_view
        sc_view = self._sc_view
        if self._mm is None or q8_view is None or sc_view is None:
            raise RuntimeError("MmapQ8PLEEmbeddingTorch has been closed")
        flat_clamped = np.clip(flat, 0, self._num_rows - 1)
        out = q8_view[flat_clamped].astype(np.float32) * sc_view[flat_clamped].astype(np.float32)[:, None]
        out_t = torch.from_numpy(out.reshape(*orig_shape, D)).to(dtype=torch.bfloat16)
        return out_t.to(device=out_dev, non_blocking=True) if out_dev.type != "cpu" else out_t

    def close(self) -> None:
        # Release NumPy buffer views before closing mmap to avoid BufferError.
        self._q8_view = None
        self._sc_view = None
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# BW16-Pack6 Bit-Exact Pack / Unpack Helpers (PyTorch CUDA/MPS/CPU)
# ---------------------------------------------------------------------------
def pack_bw16_pack6_torch(
    z_codes: np.ndarray | torch.Tensor,
    scale: float | np.ndarray | torch.Tensor = 1.0,
    *,
    cid: np.ndarray | torch.Tensor | None = None,
    fwht64: bool = False,
    fwht64_sequency: bool = False,
) -> dict[str, torch.Tensor]:
    """Pack `int8[N, K]` codes into exact BW16-Pack6 safetensors dict (parity with Metal/CUDA)."""
    z_np = (
        z_codes.detach().cpu().numpy().astype(np.int8, copy=False)
        if isinstance(z_codes, torch.Tensor)
        else np.ascontiguousarray(z_codes, dtype=np.int8)
    )
    if z_np.ndim != 2:
        raise ValueError(f"Expected 2D z_codes, got shape {z_np.shape}")
    N, K = int(z_np.shape[0]), int(z_np.shape[1])
    if K % 16 != 0:
        raise ValueError(f"BW16-Pack6 requires K divisible by 16, got K={K}")

    esc_mask = (z_np < -31) | (z_np > 31)
    # Bit-planar 2-bit Pack6 (exact parity with fn_moe.metal & Selenite-Qwen4-35B-A3B-Facet):
    # q == 0 is the escape sentinel; q in [1..63] encodes z = q - 32 in [-31..+31].
    q = np.where(esc_mask, 0, z_np.astype(np.int32) + 32).reshape(N, K // 16, 16).astype(np.uint32)
    shifts = np.arange(0, 32, 2, dtype=np.uint32)
    p0 = np.bitwise_or.reduce((q & np.uint32(3)) << shifts, axis=-1).astype(np.uint32)
    p1 = np.bitwise_or.reduce(((q >> np.uint32(2)) & np.uint32(3)) << shifts, axis=-1).astype(np.uint32)
    p2 = np.bitwise_or.reduce(((q >> np.uint32(4)) & np.uint32(3)) << shifts, axis=-1).astype(np.uint32)

    rows, cols = np.nonzero(esc_mask)
    esc_row_ptr = np.zeros(N + 1, dtype=np.uint32)
    if rows.size > 0:
        counts = np.bincount(rows, minlength=N).astype(np.uint32)
        np.cumsum(counts, out=esc_row_ptr[1:])
        esc_col = np.ascontiguousarray(cols, dtype=np.uint16)
        esc_z = np.ascontiguousarray(z_np[rows, cols], dtype=np.int8)
    else:
        esc_col = np.zeros(1, dtype=np.uint16)
        esc_z = np.zeros(1, dtype=np.int8)

    sc_np = (
        scale.detach().cpu().float().numpy()
        if isinstance(scale, torch.Tensor)
        else np.asarray(scale, dtype=np.float32)
    )
    out: dict[str, torch.Tensor] = {
        "p0": torch.from_numpy(np.ascontiguousarray(p0)).view(torch.int32),
        "p1": torch.from_numpy(np.ascontiguousarray(p1)).view(torch.int32),
        "p2": torch.from_numpy(np.ascontiguousarray(p2)).view(torch.int32),
        "esc_row_ptr": torch.from_numpy(np.ascontiguousarray(esc_row_ptr)).view(torch.int32),
        "esc_col": torch.from_numpy(np.ascontiguousarray(esc_col)).view(torch.int16),
        "esc_z": torch.from_numpy(np.ascontiguousarray(esc_z)),
    }
    if sc_np.ndim == 2:
        out["group_scale"] = torch.from_numpy(np.ascontiguousarray(sc_np, dtype=np.float16))
        out["row_scale"] = torch.ones((N,), dtype=torch.float32)
        has_gsr64 = 1
    elif sc_np.ndim == 1:
        out["row_scale"] = torch.from_numpy(np.ascontiguousarray(sc_np, dtype=np.float32))
        has_gsr64 = 0
    else:
        out["row_scale"] = torch.full((N,), float(sc_np), dtype=torch.float32)
        has_gsr64 = 0

    if cid is not None:
        cid_np = (
            cid.detach().cpu().numpy().astype(np.uint8, copy=False)
            if isinstance(cid, torch.Tensor)
            else np.ascontiguousarray(cid, dtype=np.uint8)
        )
        out["cid"] = torch.from_numpy(np.array(cid_np, dtype=np.uint8, copy=True))

    n_escapes = int(esc_row_ptr[-1])
    out["meta"] = torch.tensor(
        [N, K, int(bool(fwht64)), has_gsr64, n_escapes, int(bool(fwht64_sequency))],
        dtype=torch.int64,
    )
    return out


def parse_bw16_pack6_linear_meta(meta_vals: list[int] | tuple[int, ...]) -> tuple[bool, bool]:
    """Return `(fwht64, fwht64_sequency)` from a 2D BW16-Pack6 linear `meta` tensor.

    Shipped checkpoints store 5-int `[N, K, fwht64, has_gsr64, n_escapes]`, where
    `meta[4]` is the escape count (not a boolean sequency flag). New 6-int
    `[N, K, fwht64, has_gsr64, n_escapes, fwht64_sequency]` stores the optional
    sequency-ordered BiIP flag at `meta[5]`.
    """
    fwht64 = bool(meta_vals[2]) if len(meta_vals) > 2 else False
    fwht64_seq = bool(meta_vals[5]) if len(meta_vals) > 5 else False
    return fwht64, fwht64_seq


def pack_bw16_pack6_moe_torch(
    z_all: np.ndarray | torch.Tensor,
    group_scale: np.ndarray | torch.Tensor | None = None,
    *,
    row_scale: np.ndarray | torch.Tensor | None = None,
    cid: np.ndarray | torch.Tensor | None = None,
    fwht64: bool = False,
    meta: np.ndarray | torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Vectorized bit-exact Pack6 packer for a 3D MoE tensor `(E, N, K)` (eliminates per-expert Python loop)."""
    z_np = (
        z_all.detach().cpu().numpy().astype(np.int8, copy=False)
        if isinstance(z_all, torch.Tensor)
        else np.ascontiguousarray(z_all, dtype=np.int8)
    )
    if z_np.ndim != 3:
        raise ValueError(f"Expected 3D z_all (E, N, K), got shape {z_np.shape}")
    E, N, K = int(z_np.shape[0]), int(z_np.shape[1]), int(z_np.shape[2])
    if K % 16 != 0:
        raise ValueError(f"BW16-Pack6 requires K divisible by 16, got K={K}")

    esc_mask = (z_np < -31) | (z_np > 31)
    q = np.where(esc_mask, 0, z_np.astype(np.int32) + 32).reshape(E, N, K // 16, 16).astype(np.uint32)
    shifts = np.arange(0, 32, 2, dtype=np.uint32)
    p0 = np.ascontiguousarray(np.bitwise_or.reduce((q & np.uint32(3)) << shifts, axis=-1), dtype=np.uint32)
    p1 = np.ascontiguousarray(np.bitwise_or.reduce(((q >> np.uint32(2)) & np.uint32(3)) << shifts, axis=-1), dtype=np.uint32)
    p2 = np.ascontiguousarray(np.bitwise_or.reduce(((q >> np.uint32(4)) & np.uint32(3)) << shifts, axis=-1), dtype=np.uint32)

    exp_idx, rows, cols = np.nonzero(esc_mask)
    esc_row_ptr = np.zeros((E, N + 1), dtype=np.uint32)
    esc_expert_offset = np.zeros(E + 1, dtype=np.int64)
    if exp_idx.size > 0:
        flat_row = exp_idx * N + rows
        row_counts = np.bincount(flat_row, minlength=E * N).astype(np.uint32).reshape(E, N)
        np.cumsum(row_counts, axis=1, out=esc_row_ptr[:, 1:])
        exp_counts = esc_row_ptr[:, -1].astype(np.int64)
        np.cumsum(exp_counts, out=esc_expert_offset[1:])
        esc_col = np.ascontiguousarray(cols, dtype=np.uint16)
        esc_z = np.ascontiguousarray(z_np[exp_idx, rows, cols], dtype=np.int8)
    else:
        esc_col = np.zeros(1, dtype=np.uint16)
        esc_z = np.zeros(1, dtype=np.int8)

    out: dict[str, torch.Tensor] = {
        "p0": torch.from_numpy(p0).view(torch.int32),
        "p1": torch.from_numpy(p1).view(torch.int32),
        "p2": torch.from_numpy(p2).view(torch.int32),
        "esc_row_ptr": torch.from_numpy(esc_row_ptr).view(torch.int32),
        "esc_expert_offset": torch.from_numpy(esc_expert_offset),
        "esc_col": torch.from_numpy(esc_col).view(torch.int16),
        "esc_z": torch.from_numpy(esc_z),
    }
    if group_scale is not None:
        gs_np = (
            group_scale.detach().cpu().numpy().astype(np.float16, copy=False)
            if isinstance(group_scale, torch.Tensor)
            else np.ascontiguousarray(group_scale, dtype=np.float16)
        )
        out["group_scale"] = torch.from_numpy(np.array(gs_np, dtype=np.float16, copy=True))
    if row_scale is not None:
        rs_np = (
            row_scale.detach().cpu().numpy().astype(np.float32, copy=False)
            if isinstance(row_scale, torch.Tensor)
            else np.ascontiguousarray(row_scale, dtype=np.float32)
        )
        out["row_scale"] = torch.from_numpy(np.array(rs_np, dtype=np.float32, copy=True))
    if cid is not None:
        cid_np = (
            cid.detach().cpu().numpy().astype(np.uint8, copy=False)
            if isinstance(cid, torch.Tensor)
            else np.ascontiguousarray(cid, dtype=np.uint8)
        )
        out["cid"] = torch.from_numpy(np.array(cid_np, dtype=np.uint8, copy=True))
    if meta is not None:
        meta_np = (
            meta.detach().cpu().to(torch.int64).numpy()
            if isinstance(meta, torch.Tensor)
            else np.asarray(meta, dtype=np.int64)
        )
        out["meta"] = torch.from_numpy(meta_np.copy())
    else:
        has_gsr64 = 1 if group_scale is not None else 0
        out["meta"] = torch.tensor([E, N, K, int(bool(fwht64)), has_gsr64], dtype=torch.int64)
    return out


@functools.lru_cache(maxsize=16)
def _cached_pack6_shifts(device_str: str) -> torch.Tensor:
    return torch.arange(0, 32, 2, dtype=torch.int64, device=torch.device(device_str))


@functools.lru_cache(maxsize=16)
def _cached_rm14_masks(device_str: str) -> torch.Tensor:
    return torch.from_numpy(RM14_MASKS_U16.astype(np.int32)).to(device=torch.device(device_str))


@functools.lru_cache(maxsize=16)
def _cached_bit_pos16(device_str: str) -> torch.Tensor:
    return torch.arange(16, dtype=torch.int32, device=torch.device(device_str))


def _as_u32_i64(t: torch.Tensor) -> torch.Tensor:
    """View int32/uint32 packed bitplane as non-negative int64 for portable bitwise shifts."""
    if t.dtype == torch.int32:
        return t.to(torch.int64) & 0xFFFFFFFF
    return t.to(torch.int64) & 0xFFFFFFFF


def unpack_bw16_pack6_to_tensor(
    p0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    *,
    group_scale: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
    cid: torch.Tensor | None = None,
    esc_row_ptr: torch.Tensor | None = None,
    esc_col: torch.Tensor | None = None,
    esc_z: torch.Tensor | None = None,
    esc_row_idx: torch.Tensor | None = None,
    delta: float = 1.0,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Vectorized bit-exact, zero-CPU-sync unpack of one 2D BW16-Pack6 matrix `(N, K)` on any PyTorch device."""
    N, n_blk16 = int(p0.shape[0]), int(p0.shape[1])
    K = n_blk16 * 16
    dev = p0.device
    dev_str = str(dev)

    w0 = _as_u32_i64(p0)
    w1 = _as_u32_i64(p1)
    w2 = _as_u32_i64(p2)

    # Bit-planar 2-bit Pack6 unpack (exact parity with fn_moe.metal & Selenite-Qwen4-35B-A3B-Facet):
    shifts = _cached_pack6_shifts(dev_str)
    b0 = (w0.unsqueeze(-1) >> shifts) & 3
    b1 = (w1.unsqueeze(-1) >> shifts) & 3
    b2 = (w2.unsqueeze(-1) >> shifts) & 3
    q = (b0 | (b1 << 2) | (b2 << 4)).reshape(N, K)
    z = torch.where(q == 0, torch.zeros_like(q), q - 32).to(torch.float32)

    # Apply sparse CSR tail escapes (|z| > 31) with ZERO GPU->CPU synchronization
    if esc_col is not None and esc_z is not None and esc_z.numel() > 0:
        if esc_row_idx is not None and esc_row_idx.numel() > 0:
            n_e = int(esc_row_idx.numel())
            col_idx = (esc_col[:n_e].to(device=dev, dtype=torch.int64) & 0xFFFF)
            z_vals = esc_z[:n_e].to(device=dev, dtype=torch.float32)
            z[esc_row_idx.to(device=dev, dtype=torch.int64), col_idx] = z_vals
        elif esc_row_ptr is not None:
            n_esc_buf = int(esc_z.numel())
            rptr_end = (_as_u32_i64(esc_row_ptr[1:])).to(device=dev).contiguous()
            ar = torch.arange(n_esc_buf, dtype=torch.int64, device=dev)
            row_idx = torch.searchsorted(rptr_end, ar, right=True)
            valid = row_idx < N
            row_safe = row_idx.clamp_max(N - 1)
            col_idx = (esc_col[:n_esc_buf].to(device=dev, dtype=torch.int64) & 0xFFFF).clamp_max(K - 1)
            z_vals = esc_z[:n_esc_buf].to(device=dev, dtype=torch.float32)
            z[row_safe, col_idx] = torch.where(valid, z_vals, z[row_safe, col_idx])

    if cid is not None:
        rm14 = _cached_rm14_masks(dev_str)
        masks = rm14[(cid.to(torch.int64) & 31)]  # (N, K//16)
        bit_pos = _cached_bit_pos16(dev_str)
        parity = ((masks.unsqueeze(-1) >> bit_pos) & 1).to(torch.float32).reshape(N, K)
        w = 2.0 * z + parity
    else:
        w = z

    if group_scale is not None:
        sc = group_scale.to(device=dev, dtype=torch.float32)
        if delta != 1.0:
            sc = sc * float(delta)
        w = (w.view(N, K // 64, 64) * sc.unsqueeze(-1)).reshape(N, K)
    elif row_scale is not None:
        sc = row_scale.to(device=dev, dtype=torch.float32)
        if delta != 1.0:
            sc = sc * float(delta)
        w = w * sc.unsqueeze(-1)
    elif delta != 1.0:
        w = w * float(delta)

    return w if out_dtype == torch.float32 else w.to(out_dtype)


def unpack_bw16_pack6_batched(
    p0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    *,
    group_scale: torch.Tensor | None = None,
    esc_row_ptr: torch.Tensor | None = None,
    esc_eoff: torch.Tensor | None = None,
    esc_col: torch.Tensor | None = None,
    esc_z: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    has_esc: bool = False,
    max_esc_per_expert: int | None = None,
    delta: float = 1.0,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Zero-CPU-sync batched unpack of `P` BW16-Pack6 matrices `(P, N, K//16) -> (P, N, K)`."""
    P, N, n_blk16 = int(p0.shape[0]), int(p0.shape[1]), int(p0.shape[2])
    K = n_blk16 * 16
    dev = p0.device
    dev_str = str(dev)

    w0 = _as_u32_i64(p0)
    w1 = _as_u32_i64(p1)
    w2 = _as_u32_i64(p2)

    shifts = _cached_pack6_shifts(dev_str)
    b0 = (w0.unsqueeze(-1) >> shifts) & 3
    b1 = (w1.unsqueeze(-1) >> shifts) & 3
    b2 = (w2.unsqueeze(-1) >> shifts) & 3
    q = (b0 | (b1 << 2) | (b2 << 4)).reshape(P, N, K)
    z = torch.where(q == 0, torch.zeros_like(q), q - 32).to(torch.float32)

    if (
        has_esc
        and esc_row_ptr is not None
        and esc_eoff is not None
        and esc_col is not None
        and esc_z is not None
        and expert_ids is not None
        and esc_z.numel() > 0
    ):
        # Compute per-selected-expert escape ranges purely on-device (zero .item() / .tolist() sync)
        starts = esc_eoff.index_select(0, expert_ids)  # (P,)
        ends = esc_eoff.index_select(0, expert_ids + 1)  # (P,)
        counts = (ends - starts).clamp_min(0)  # (P,)
        rptr_sel = _as_u32_i64(esc_row_ptr.index_select(0, expert_ids))  # (P, N+1)
        total_esc_buf = int(esc_z.numel())
        max_e = min(total_esc_buf, int(max_esc_per_expert)) if max_esc_per_expert is not None else total_esc_buf
        if max_e > 0:
            ar_p = torch.arange(max_e, dtype=torch.int64, device=dev).unsqueeze(0)  # (1, max_e)
            valid = ar_p < counts.unsqueeze(1)  # (P, max_e)
            g_pos = (starts.unsqueeze(1) + ar_p).clamp_max(total_esc_buf - 1)  # (P, max_e)
            row_idx = torch.searchsorted(rptr_sel[:, 1:].contiguous(), ar_p.expand(P, -1).contiguous(), right=True)
            valid = valid & (row_idx < N)
            row_safe = row_idx.clamp_max(N - 1)
            col_idx = (esc_col[g_pos].to(torch.int64) & 0xFFFF).clamp_max(K - 1)
            z_vals = esc_z[g_pos].to(torch.float32)
            p_idx = torch.arange(P, dtype=torch.int64, device=dev).unsqueeze(1).expand_as(row_safe)
            cur_vals = z[p_idx, row_safe, col_idx]
            z[p_idx, row_safe, col_idx] = torch.where(valid, z_vals, cur_vals)

    if group_scale is not None:
        sc = group_scale.to(device=dev, dtype=torch.float32)
        if delta != 1.0:
            sc = sc * float(delta)
        z = (z.view(P, N, K // 64, 64) * sc.unsqueeze(-1)).reshape(P, N, K)
    elif delta != 1.0:
        z = z * float(delta)

    return z if out_dtype == torch.float32 else z.to(out_dtype)


# ---------------------------------------------------------------------------
# Fused Triton JIT 2-bit-planar BW16-Pack6 + GSR-64 + CSR Escape GEMV Kernel
# ---------------------------------------------------------------------------
if TRITON_AVAILABLE:

    @triton.jit
    def _bw16_pack6_moe_gemv_kernel(
        x_ptr,
        p0_ptr,
        p1_ptr,
        p2_ptr,
        scale_ptr,
        rptr_ptr,
        eoff_ptr,
        ecol_ptr,
        ez_ptr,
        expert_ids_ptr,
        out_ptr,
        N: tl.constexpr,
        K: tl.constexpr,
        TOP_K: tl.constexpr,
        X_PER_PAIR: tl.constexpr,
        HAS_ESC: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        n_blk16: tl.constexpr = K // 16
        n_groups: tl.constexpr = K // 64
        BLOCK_W: tl.constexpr = BLOCK_G * 4

        pid_n = tl.program_id(0)
        pid_pair = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_n_i64 = offs_n.to(tl.int64)

        eid = tl.load(expert_ids_ptr + pid_pair).to(tl.int64)
        x_row_idx = pid_pair if X_PER_PAIR else (pid_pair // TOP_K)
        x_row_off = x_row_idx.to(tl.int64) * K

        p_base = eid * (N * n_blk16)
        sc_base = eid * (N * n_groups)
        rptr_base = eid * (N + 1)

        sh = (tl.arange(0, 16) * 2).to(tl.uint32)
        offs_w_rel = tl.arange(0, BLOCK_W).to(tl.int64)
        offs_g_rel = tl.arange(0, BLOCK_G).to(tl.int64)
        offs_x_rel = tl.arange(0, BLOCK_W * 16).to(tl.int64)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        # Coalesced 2D tile loads: BLOCK_W contiguous uint32 words per row (32 B = 1 exact L2 sector for BLOCK_G=2)
        for g_base in range(0, n_groups, BLOCK_G):
            offs_g = g_base + offs_g_rel
            offs_w = g_base * 4 + offs_w_rel
            p_ptrs = p_base + offs_n_i64[:, None] * n_blk16 + offs_w[None, :]
            w0 = tl.load(p0_ptr + p_ptrs, mask=mask_n[:, None], other=0).to(tl.uint32)
            w1 = tl.load(p1_ptr + p_ptrs, mask=mask_n[:, None], other=0).to(tl.uint32)
            w2 = tl.load(p2_ptr + p_ptrs, mask=mask_n[:, None], other=0).to(tl.uint32)

            gs = tl.load(
                scale_ptr + sc_base + offs_n_i64[:, None] * n_groups + offs_g[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)

            x_vec = tl.load(x_ptr + x_row_off + g_base * 64 + offs_x_rel).to(tl.float32)
            x_mat = tl.reshape(x_vec, (BLOCK_W, 16))

            b0 = (w0[:, :, None] >> sh[None, None, :]) & 3
            b1 = (w1[:, :, None] >> sh[None, None, :]) & 3
            b2 = (w2[:, :, None] >> sh[None, None, :]) & 3
            q = b0 | (b1 << 2) | (b2 << 4)
            z = tl.where(q == 0, 0.0, q.to(tl.float32) - 32.0)

            word_dot = tl.sum(z * x_mat[None, :, :], axis=2)
            grp_dot = tl.sum(tl.reshape(word_dot, (BLOCK_N, BLOCK_G, 4)), axis=2)
            acc += tl.sum(grp_dot * gs, axis=1)

        if HAS_ESC:
            esc_base = tl.load(eoff_ptr + eid).to(tl.int64)
            r_start = tl.load(rptr_ptr + rptr_base + offs_n_i64, mask=mask_n, other=0).to(tl.uint32).to(tl.int64)
            r_end = tl.load(rptr_ptr + rptr_base + offs_n_i64 + 1, mask=mask_n, other=0).to(tl.uint32).to(tl.int64)
            cur = r_start
            while tl.max((cur < r_end).to(tl.int32), axis=0) > 0:
                active = mask_n & (cur < r_end)
                e_pos = esc_base + cur
                col_raw = tl.load(ecol_ptr + e_pos, mask=active, other=0)
                col = (col_raw.to(tl.int32) & 0xFFFF).to(tl.int64)
                ez = tl.load(ez_ptr + e_pos, mask=active, other=0).to(tl.float32)
                x_val = tl.load(x_ptr + x_row_off + col, mask=active, other=0.0).to(tl.float32)
                g_idx = col >> 6
                gs_e = tl.load(scale_ptr + sc_base + offs_n_i64 * n_groups + g_idx, mask=active, other=0.0).to(
                    tl.float32
                )
                acc += tl.where(active, ez * gs_e * x_val, 0.0)
                cur = tl.where(active, cur + 1, cur)

        tl.store(out_ptr + pid_pair.to(tl.int64) * N + offs_n_i64, acc, mask=mask_n)


def triton_bw16_pack6_moe_gemv(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    p0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    group_scale: torch.Tensor,
    esc_row_ptr: torch.Tensor,
    esc_expert_offset: torch.Tensor,
    esc_col: torch.Tensor,
    esc_z: torch.Tensor,
    *,
    x_per_pair: bool = False,
    has_esc: bool = True,
    block_n: int = 16,
) -> torch.Tensor:
    """Launch fused Triton 2-bit-planar BW16-Pack6 + GSR-64 + CSR escape GEMV for all active experts in one grid."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not installed")
    x_c = x.contiguous()
    eids_flat = expert_ids.reshape(-1).contiguous()
    if expert_ids.ndim == 2:
        M, top_k = int(expert_ids.shape[0]), int(expert_ids.shape[1])
    else:
        M, top_k = int(expert_ids.shape[0]), 1
    N = int(p0.shape[-2])
    K = int(p0.shape[-1]) * 16
    n_groups = K // 64
    block_g = 2 if (n_groups % 2 == 0) else 1
    n_pairs = M * top_k
    out = torch.empty((n_pairs, N), dtype=torch.float32, device=x_c.device)
    grid = (triton.cdiv(N, block_n), n_pairs)
    _bw16_pack6_moe_gemv_kernel[grid](
        x_c,
        p0,
        p1,
        p2,
        group_scale,
        esc_row_ptr,
        esc_expert_offset,
        esc_col,
        esc_z,
        eids_flat,
        out,
        N=N,
        K=K,
        TOP_K=top_k,
        X_PER_PAIR=x_per_pair,
        HAS_ESC=has_esc,
        BLOCK_N=block_n,
        BLOCK_G=block_g,
        num_warps=4,
    )
    return out.view(M, top_k, N) if expert_ids.ndim == 2 else out


# ---------------------------------------------------------------------------
# FacetBW16Linear (2D BW16-Pack6 Linear Layer for CUDA / MPS / CPU)
# ---------------------------------------------------------------------------
class FacetBW16Linear(nn.Module):
    """2D BW16-Pack6 compressed linear layer (zero dense BF16 weight residency)."""

    def __init__(
        self,
        p0: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
        *,
        group_scale: torch.Tensor | None = None,
        row_scale: torch.Tensor | None = None,
        cid: torch.Tensor | None = None,
        esc_row_ptr: torch.Tensor | None = None,
        esc_col: torch.Tensor | None = None,
        esc_z: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        delta: float = 1.0,
        fwht64: bool = False,
        fwht64_sequency: bool = False,
        device: torch.device | str | None = None,
        scales_f16: bool | None = None,
    ) -> None:
        super().__init__()
        dev = torch.device(device) if device is not None else p0.device
        use_f16_scales = _env_flag("GEOREFINE_FACET_SCALES_F16") if scales_f16 is None else bool(scales_f16)

        self.out_features = int(p0.shape[0])
        self.in_features = int(p0.shape[1]) * 16
        self.delta = float(delta)
        self.fwht64 = bool(fwht64)
        self.fwht64_sequency = bool(fwht64_sequency)

        nb = dev.type == "cuda"

        def _norm_i32(t: torch.Tensor) -> torch.Tensor:
            if t.dtype == torch.uint32:
                return t.view(torch.int32).to(device=dev, non_blocking=nb).contiguous()
            return t.to(device=dev, dtype=torch.int32, non_blocking=nb).contiguous()

        self.register_buffer("p0", _norm_i32(p0), persistent=True)
        self.register_buffer("p1", _norm_i32(p1), persistent=True)
        self.register_buffer("p2", _norm_i32(p2), persistent=True)

        if group_scale is not None:
            sc_dtype = torch.float16 if use_f16_scales else torch.float32
            self.register_buffer(
                "group_scale", group_scale.to(device=dev, dtype=sc_dtype, non_blocking=nb).contiguous(), persistent=True
            )
        else:
            self.register_buffer("group_scale", None, persistent=False)

        if row_scale is not None:
            self.register_buffer(
                "row_scale", row_scale.to(device=dev, dtype=torch.float32, non_blocking=nb).contiguous(), persistent=True
            )
        else:
            self.register_buffer("row_scale", None, persistent=False)

        if cid is not None:
            self.register_buffer(
                "cid", cid.to(device=dev, dtype=torch.uint8, non_blocking=nb).contiguous(), persistent=True
            )
        else:
            self.register_buffer("cid", None, persistent=False)

        has_esc = esc_row_ptr is not None and esc_col is not None and esc_z is not None and int(esc_z.numel()) > 0
        if has_esc:
            assert esc_row_ptr is not None and esc_col is not None and esc_z is not None
            self.register_buffer("esc_row_ptr", _norm_i32(esc_row_ptr), persistent=True)
            ec = esc_col.view(torch.int16) if esc_col.dtype == torch.uint16 else esc_col.to(torch.int16)
            self.register_buffer("esc_col", ec.to(device=dev, non_blocking=nb).contiguous(), persistent=True)
            self.register_buffer(
                "esc_z", esc_z.to(device=dev, dtype=torch.int8, non_blocking=nb).contiguous(), persistent=True
            )
        else:
            self.register_buffer("esc_row_ptr", None, persistent=False)
            self.register_buffer("esc_col", None, persistent=False)
            self.register_buffer("esc_z", None, persistent=False)

        if bias is not None:
            self.register_buffer("slot_bias", bias.to(device=dev, non_blocking=nb).contiguous(), persistent=True)
        else:
            self.register_buffer("slot_bias", None, persistent=False)

        # Pre-cached constant buffers to avoid per-forward allocations on the hot decode path
        if self.fwht64:
            h_mat = (
                hadamard_64_sequency(str(dev), torch.float32).T.contiguous()
                if self.fwht64_sequency
                else hadamard_64_sylvester(str(dev), torch.float32).contiguous()
            )
            self.register_buffer("_h64_mat", h_mat, persistent=False)
        else:
            self.register_buffer("_h64_mat", None, persistent=False)
        self._triton_eoff: torch.Tensor | None = None
        self._triton_dummy_rptr: torch.Tensor | None = None
        self._triton_dummy_ecol: torch.Tensor | None = None
        self._triton_dummy_ez: torch.Tensor | None = None

    def resident_bytes(self) -> int:
        total = self.p0.nbytes + self.p1.nbytes + self.p2.nbytes
        for buf in (self.group_scale, self.row_scale, self.cid, self.esc_row_ptr, self.esc_col, self.esc_z, self.slot_bias):
            if buf is not None:
                total += buf.nbytes
        return int(total)

    def forward(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        dev = x.device
        x_2d = x.reshape(-1, orig_shape[-1])
        B = int(x_2d.shape[0])

        # Apply FWHT-64 input pre-transform if enabled
        if self.fwht64:
            mat = self._h64_mat
            if mat is None or mat.device != dev:
                mat = (
                    hadamard_64_sequency(str(dev), torch.float32).T.contiguous()
                    if self.fwht64_sequency
                    else hadamard_64_sylvester(str(dev), torch.float32)
                )
            x_work = apply_block64_mat(x_2d.float(), mat)
        else:
            x_work = x_2d.float()

        # Fast fused Triton 2-bit-planar BW16-Pack6 GEMV on CUDA (zero HBM weight materialization)
        cuda_lib = load_glc_uni_cuda_lib() if dev.type == "cuda" else None
        if (
            TRITON_AVAILABLE
            and dev.type == "cuda"
            and not _env_flag("GEOREFINE_FACET_DISABLE_TRITON")
            and self.cid is None
            and self.group_scale is not None
            and 0 < B <= 16
            and (self.in_features % 64 == 0)
        ):
            eids = torch.zeros((B,), dtype=torch.int32, device=dev)
            if self._triton_eoff is None or self._triton_eoff.device != dev:
                self._triton_eoff = torch.zeros((2,), dtype=torch.int64, device=dev)
            has_esc = self.esc_row_ptr is not None and self.esc_col is not None and self.esc_z is not None
            if has_esc:
                rptr = self.esc_row_ptr
                ecol = self.esc_col
                ez = self.esc_z
            else:
                if self._triton_dummy_rptr is None or self._triton_dummy_rptr.device != dev:
                    self._triton_dummy_rptr = torch.zeros((self.out_features + 1,), dtype=torch.int32, device=dev)
                    self._triton_dummy_ecol = torch.zeros((1,), dtype=torch.int16, device=dev)
                    self._triton_dummy_ez = torch.zeros((1,), dtype=torch.int8, device=dev)
                rptr = self._triton_dummy_rptr
                ecol = self._triton_dummy_ecol
                ez = self._triton_dummy_ez
            assert rptr is not None and ecol is not None and ez is not None
            y = triton_bw16_pack6_moe_gemv(
                x_work,
                eids,
                self.p0.unsqueeze(0),
                self.p1.unsqueeze(0),
                self.p2.unsqueeze(0),
                self.group_scale.unsqueeze(0),
                rptr.unsqueeze(0),
                self._triton_eoff,
                ecol,
                ez,
                x_per_pair=True,
                has_esc=has_esc,
            )
            if self.delta != 1.0:
                y = y * float(self.delta)
        # Fast native CUDA BW16-Pack6 kernel when cid is present and libglc_uni_cuda is loaded
        elif (
            self.cid is not None
            and dev.type == "cuda"
            and cuda_lib is not None
            and (
                (B <= 16 and hasattr(cuda_lib, "glc_uni_gpu_launch_bw16_pack6_bf16_gemv"))
                or (B > 16 and hasattr(cuda_lib, "glc_uni_gpu_launch_bw16_pack6_dequant_bf16"))
            )
        ):
            x_bf16 = x_work.to(torch.bfloat16).contiguous()
            sc_tmp = self.group_scale.to(torch.float32).contiguous() if self.group_scale is not None else None
            sc_p = ctypes.c_void_p(sc_tmp.data_ptr()) if sc_tmp is not None else None
            er_p = ctypes.c_void_p(self.esc_row_ptr.data_ptr()) if self.esc_row_ptr is not None else None
            ec_p = ctypes.c_void_p(self.esc_col.data_ptr()) if self.esc_col is not None else None
            ez_p = ctypes.c_void_p(self.esc_z.data_ptr()) if self.esc_z is not None else None
            sp = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
            if B <= 16 and hasattr(cuda_lib, "glc_uni_gpu_launch_bw16_pack6_bf16_gemv"):
                u_bf16 = torch.empty((B, self.out_features), dtype=torch.bfloat16, device=dev)
                rc = cuda_lib.glc_uni_gpu_launch_bw16_pack6_bf16_gemv(
                    ctypes.c_void_p(self.p0.data_ptr()),
                    ctypes.c_void_p(self.p1.data_ptr()),
                    ctypes.c_void_p(self.p2.data_ptr()),
                    ctypes.c_void_p(self.cid.data_ptr()),
                    sc_p,
                    ctypes.c_float(self.delta),
                    er_p,
                    ec_p,
                    ez_p,
                    ctypes.c_void_p(x_bf16.data_ptr()),
                    ctypes.c_void_p(u_bf16.data_ptr()),
                    B,
                    self.out_features,
                    self.in_features,
                    sp,
                )
                if rc == 0:
                    y = u_bf16.float()
                else:
                    w = unpack_bw16_pack6_to_tensor(
                        self.p0, self.p1, self.p2,
                        group_scale=self.group_scale, row_scale=self.row_scale, cid=self.cid,
                        esc_row_ptr=self.esc_row_ptr, esc_col=self.esc_col, esc_z=self.esc_z,
                        delta=self.delta, out_dtype=torch.float32,
                    )
                    y = F.linear(x_work, w)
            else:
                w_bf16 = torch.empty((self.out_features, self.in_features), dtype=torch.bfloat16, device=dev)
                rc = cuda_lib.glc_uni_gpu_launch_bw16_pack6_dequant_bf16(
                    ctypes.c_void_p(self.p0.data_ptr()),
                    ctypes.c_void_p(self.p1.data_ptr()),
                    ctypes.c_void_p(self.p2.data_ptr()),
                    ctypes.c_void_p(self.cid.data_ptr()),
                    sc_p,
                    ctypes.c_float(self.delta),
                    er_p,
                    ec_p,
                    ez_p,
                    ctypes.c_void_p(w_bf16.data_ptr()),
                    self.out_features,
                    self.in_features,
                    sp,
                )
                if rc == 0:
                    y = F.linear(x_bf16, w_bf16).float()
                else:
                    w = unpack_bw16_pack6_to_tensor(
                        self.p0, self.p1, self.p2,
                        group_scale=self.group_scale, row_scale=self.row_scale, cid=self.cid,
                        esc_row_ptr=self.esc_row_ptr, esc_col=self.esc_col, esc_z=self.esc_z,
                        delta=self.delta, out_dtype=torch.float32,
                    )
                    y = F.linear(x_work, w)
        else:
            w = unpack_bw16_pack6_to_tensor(
                self.p0, self.p1, self.p2,
                group_scale=self.group_scale, row_scale=self.row_scale, cid=self.cid,
                esc_row_ptr=self.esc_row_ptr, esc_col=self.esc_col, esc_z=self.esc_z,
                delta=self.delta, out_dtype=torch.float32,
            )
            y = F.linear(x_work, w)

        eff_bias = bias if bias is not None else self.slot_bias
        if eff_bias is not None:
            y = y + eff_bias.to(device=dev, dtype=torch.float32)
        return y.reshape(*orig_shape[:-1], self.out_features).to(orig_dtype)


# ---------------------------------------------------------------------------
# FacetBW16MoE (Qwen4-35B-A3B Packed 256-Expert MoE Block for CUDA/MPS/CPU)
# ---------------------------------------------------------------------------
class FacetBW16MoE(nn.Module):
    """Drop-in Qwen4 MoE block keeping all routed experts packed in BW16-Pack6 on GPU."""

    def __init__(
        self,
        gate: nn.Module | None,
        shared_expert: nn.Module | None,
        shared_expert_gate: nn.Module | None,
        gu_packed: Mapping[str, torch.Tensor],
        gu_meta: Tuple[int, int, int, bool, bool],
        dn_packed: Mapping[str, torch.Tensor],
        dn_meta: Tuple[int, int, int, bool, bool],
        top_k: int,
        *,
        device: torch.device | str | None = None,
        scales_f16: bool | None = None,
    ) -> None:
        super().__init__()
        self.gate = gate
        self.shared_expert = shared_expert
        self.shared_expert_gate = shared_expert_gate
        self.top_k = int(top_k)

        dev = torch.device(device) if device is not None else gu_packed["p0"].device
        nb = dev.type == "cuda"
        use_f16_scales = _env_flag("GEOREFINE_FACET_SCALES_F16") if scales_f16 is None else bool(scales_f16)
        sc_dtype = torch.float16 if use_f16_scales else torch.float32

        def _norm_i32(t: torch.Tensor) -> torch.Tensor:
            if t.dtype == torch.uint32:
                return t.view(torch.int32).to(device=dev, non_blocking=nb).contiguous()
            return t.to(device=dev, dtype=torch.int32, non_blocking=nb).contiguous()

        def _norm_i16(t: torch.Tensor) -> torch.Tensor:
            if t.dtype == torch.uint16:
                return t.view(torch.int16).to(device=dev, non_blocking=nb).contiguous()
            return t.to(device=dev, dtype=torch.int16, non_blocking=nb).contiguous()

        self._gu_E, self._gu_N, self._gu_K, self._gu_fwht, self._gu_gsr64 = (
            int(gu_meta[0]), int(gu_meta[1]), int(gu_meta[2]), bool(gu_meta[3]), bool(gu_meta[4])
        )
        self._dn_E, self._dn_N, self._dn_K, self._dn_fwht, self._dn_gsr64 = (
            int(dn_meta[0]), int(dn_meta[1]), int(dn_meta[2]), bool(dn_meta[3]), bool(dn_meta[4])
        )

        self.register_buffer("gu_p0", _norm_i32(gu_packed["p0"]), persistent=True)
        self.register_buffer("gu_p1", _norm_i32(gu_packed["p1"]), persistent=True)
        self.register_buffer("gu_p2", _norm_i32(gu_packed["p2"]), persistent=True)
        self.register_buffer(
            "gu_scale", gu_packed["group_scale"].to(device=dev, dtype=sc_dtype, non_blocking=nb).contiguous(), persistent=True
        )
        self.register_buffer("gu_rptr", _norm_i32(gu_packed["esc_row_ptr"]), persistent=True)
        self.register_buffer("gu_ecol", _norm_i16(gu_packed["esc_col"]), persistent=True)
        self.register_buffer(
            "gu_ez", gu_packed["esc_z"].to(device=dev, dtype=torch.int8, non_blocking=nb).contiguous(), persistent=True
        )
        self.register_buffer(
            "gu_eoff_t", gu_packed["esc_expert_offset"].to(device=dev, dtype=torch.int64, non_blocking=nb).contiguous(), persistent=False
        )
        self._gu_eoff: list[int] = gu_packed["esc_expert_offset"].detach().cpu().to(torch.int64).tolist()
        self._gu_has_esc: bool = bool(self.gu_ez.numel() > 0 and self._gu_eoff[-1] > 0)
        self._gu_max_esc_per_expert: int = (
            max((self._gu_eoff[i + 1] - self._gu_eoff[i] for i in range(len(self._gu_eoff) - 1)), default=0)
            if self._gu_has_esc
            else 0
        )

        self.register_buffer("dn_p0", _norm_i32(dn_packed["p0"]), persistent=True)
        self.register_buffer("dn_p1", _norm_i32(dn_packed["p1"]), persistent=True)
        self.register_buffer("dn_p2", _norm_i32(dn_packed["p2"]), persistent=True)
        self.register_buffer(
            "dn_scale", dn_packed["group_scale"].to(device=dev, dtype=sc_dtype, non_blocking=nb).contiguous(), persistent=True
        )
        self.register_buffer("dn_rptr", _norm_i32(dn_packed["esc_row_ptr"]), persistent=True)
        self.register_buffer("dn_ecol", _norm_i16(dn_packed["esc_col"]), persistent=True)
        self.register_buffer(
            "dn_ez", dn_packed["esc_z"].to(device=dev, dtype=torch.int8, non_blocking=nb).contiguous(), persistent=True
        )
        self.register_buffer(
            "dn_eoff_t", dn_packed["esc_expert_offset"].to(device=dev, dtype=torch.int64, non_blocking=nb).contiguous(), persistent=False
        )
        self._dn_eoff: list[int] = dn_packed["esc_expert_offset"].detach().cpu().to(torch.int64).tolist()
        self._dn_has_esc: bool = bool(self.dn_ez.numel() > 0 and self._dn_eoff[-1] > 0)
        self._dn_max_esc_per_expert: int = (
            max((self._dn_eoff[i + 1] - self._dn_eoff[i] for i in range(len(self._dn_eoff) - 1)), default=0)
            if self._dn_has_esc
            else 0
        )
        if self._gu_fwht or self._dn_fwht:
            self.register_buffer("_h64_mat", hadamard_64_sylvester(str(dev), torch.float32).contiguous(), persistent=False)
        else:
            self.register_buffer("_h64_mat", None, persistent=False)

    def resident_bytes(self) -> int:
        total = 0
        for b in self.buffers():
            total += b.nbytes
        for p in self.parameters():
            total += p.nbytes
        return int(total)

    def _run_expert_proj(self, x_2d: torch.Tensor, is_gu: bool, eid: int) -> torch.Tensor:
        dev = x_2d.device
        fwht = self._gu_fwht if is_gu else self._dn_fwht
        if fwht:
            h_mat = self._h64_mat
            if h_mat is None or h_mat.device != dev:
                h_mat = hadamard_64_sylvester(str(dev), torch.float32)
            x_work = apply_block64_mat(x_2d.float(), h_mat)
        else:
            x_work = x_2d.float()

        if is_gu:
            s_e, e_e = self._gu_eoff[eid], self._gu_eoff[eid + 1]
            w = unpack_bw16_pack6_to_tensor(
                self.gu_p0[eid], self.gu_p1[eid], self.gu_p2[eid],
                group_scale=self.gu_scale[eid],
                esc_row_ptr=self.gu_rptr[eid],
                esc_col=self.gu_ecol[s_e:e_e] if e_e > s_e else None,
                esc_z=self.gu_ez[s_e:e_e] if e_e > s_e else None,
                out_dtype=torch.float32,
            )
        else:
            s_e, e_e = self._dn_eoff[eid], self._dn_eoff[eid + 1]
            w = unpack_bw16_pack6_to_tensor(
                self.dn_p0[eid], self.dn_p1[eid], self.dn_p2[eid],
                group_scale=self.dn_scale[eid],
                esc_row_ptr=self.dn_rptr[eid],
                esc_col=self.dn_ecol[s_e:e_e] if e_e > s_e else None,
                esc_z=self.dn_ez[s_e:e_e] if e_e > s_e else None,
                out_dtype=torch.float32,
            )
        return F.linear(x_work, w)

    def _forward_batched_zero_sync(
        self,
        x_2d: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_inds: torch.Tensor,
        *,
        chunk_tokens: int = 8,
    ) -> torch.Tensor:
        """100% zero-CPU-sync vectorized batched active-expert MoE forward (no .item() / .tolist() sync)."""
        M = int(x_2d.shape[0])
        top_k = int(topk_inds.shape[1])
        half_n = self._gu_N // 2
        dev = x_2d.device
        h_mat = self._h64_mat
        if (self._gu_fwht or self._dn_fwht) and (h_mat is None or h_mat.device != dev):
            h_mat = hadamard_64_sylvester(str(dev), torch.float32)

        x_f32 = x_2d.float()
        x_gu_all = apply_block64_mat(x_f32, h_mat) if (self._gu_fwht and h_mat is not None) else x_f32

        if M <= chunk_tokens:
            flat_eids = topk_inds.reshape(-1).to(torch.long)
            P = M * top_k
            w_gu = unpack_bw16_pack6_batched(
                self.gu_p0.index_select(0, flat_eids),
                self.gu_p1.index_select(0, flat_eids),
                self.gu_p2.index_select(0, flat_eids),
                group_scale=self.gu_scale.index_select(0, flat_eids),
                esc_row_ptr=self.gu_rptr,
                esc_eoff=self.gu_eoff_t,
                esc_col=self.gu_ecol,
                esc_z=self.gu_ez,
                expert_ids=flat_eids,
                has_esc=self._gu_has_esc,
                max_esc_per_expert=self._gu_max_esc_per_expert,
                out_dtype=torch.float32,
            )
            x_rep = x_gu_all.unsqueeze(1).expand(M, top_k, -1).reshape(P, 1, self._gu_K)
            gu_out = torch.bmm(x_rep, w_gu.transpose(1, 2)).squeeze(1)  # (P, 2*half_n)
            h = F.silu(gu_out[:, :half_n]) * gu_out[:, half_n:]
            h_dn = apply_block64_mat(h, h_mat) if (self._dn_fwht and h_mat is not None) else h
            w_dn = unpack_bw16_pack6_batched(
                self.dn_p0.index_select(0, flat_eids),
                self.dn_p1.index_select(0, flat_eids),
                self.dn_p2.index_select(0, flat_eids),
                group_scale=self.dn_scale.index_select(0, flat_eids),
                esc_row_ptr=self.dn_rptr,
                esc_eoff=self.dn_eoff_t,
                esc_col=self.dn_ecol,
                esc_z=self.dn_ez,
                expert_ids=flat_eids,
                has_esc=self._dn_has_esc,
                max_esc_per_expert=self._dn_max_esc_per_expert,
                out_dtype=torch.float32,
            )
            dn_out = torch.bmm(h_dn.unsqueeze(1), w_dn.transpose(1, 2)).squeeze(1).view(M, top_k, self._dn_N)
            return (dn_out * topk_scores.unsqueeze(-1)).sum(dim=1)

        # Chunked zero-sync dispatch for long prefills (bounds peak temporary VRAM)
        y_chunks: list[torch.Tensor] = []
        for s0 in range(0, M, chunk_tokens):
            s1 = min(s0 + chunk_tokens, M)
            y_chunks.append(
                self._forward_batched_zero_sync(
                    x_2d[s0:s1],
                    topk_scores[s0:s1],
                    topk_inds[s0:s1],
                    chunk_tokens=chunk_tokens,
                )
            )
        return torch.cat(y_chunks, dim=0)

    def forward_with_routing(
        self,
        x: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_inds: torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Evaluate routed BW16-Pack6 experts given precomputed `(topk_scores, topk_inds)` (zero CPU sync)."""
        orig_shape = x.shape
        target_dtype = orig_dtype = x.dtype if out_dtype is None else out_dtype
        x_2d = x.reshape(-1, orig_shape[-1])
        M = int(x_2d.shape[0])
        if M == 0:
            return torch.empty(orig_shape, dtype=target_dtype, device=x.device)
        top_k = int(topk_inds.shape[-1])
        half_n = self._gu_N // 2
        dev = x_2d.device
        scores_f32 = topk_scores.float().reshape(M, top_k)
        inds_2d = topk_inds.reshape(M, top_k)

        # Fused Triton JIT batched MoE path on CUDA (CUDA-Graph safe: zero CPU sync, zero HBM weight materialization).
        # Handles both decode (M=1..16) and long prefills (M>16) via bounded token chunks so prefill never
        # falls back to dense HBM weight unpacking while keeping peak scratch VRAM <4 MiB on 48 GB GPUs.
        if (
            TRITON_AVAILABLE
            and dev.type == "cuda"
            and not _env_flag("GEOREFINE_FACET_DISABLE_TRITON")
            and M > 0
            and (self._gu_K % 64 == 0)
            and (self._dn_K % 64 == 0)
        ):
            h_mat = self._h64_mat
            if (self._gu_fwht or self._dn_fwht) and (h_mat is None or h_mat.device != dev):
                h_mat = hadamard_64_sylvester(str(dev), torch.float32)
            try:
                triton_chunk = max(1, int(os.environ.get("GEOREFINE_FACET_TRITON_PREFILL_CHUNK", "64")))
            except ValueError:
                triton_chunk = 64

            def _run_triton_chunk(
                x_c: torch.Tensor, s_c: torch.Tensor, i_c: torch.Tensor
            ) -> torch.Tensor:
                m_c = int(x_c.shape[0])
                x_gu_in = apply_block64_mat(x_c.float(), h_mat) if (self._gu_fwht and h_mat is not None) else x_c.float()
                gu_out = triton_bw16_pack6_moe_gemv(
                    x_gu_in,
                    i_c,
                    self.gu_p0,
                    self.gu_p1,
                    self.gu_p2,
                    self.gu_scale,
                    self.gu_rptr,
                    self.gu_eoff_t,
                    self.gu_ecol,
                    self.gu_ez,
                    x_per_pair=False,
                    has_esc=self._gu_has_esc,
                )
                h = (F.silu(gu_out[..., :half_n]) * gu_out[..., half_n:]).reshape(m_c * top_k, half_n)
                h_dn_in = apply_block64_mat(h, h_mat) if (self._dn_fwht and h_mat is not None) else h
                dn_out = triton_bw16_pack6_moe_gemv(
                    h_dn_in,
                    i_c,
                    self.dn_p0,
                    self.dn_p1,
                    self.dn_p2,
                    self.dn_scale,
                    self.dn_rptr,
                    self.dn_eoff_t,
                    self.dn_ecol,
                    self.dn_ez,
                    x_per_pair=True,
                    has_esc=self._dn_has_esc,
                )
                return (dn_out * s_c.unsqueeze(-1)).sum(dim=1)

            if M <= triton_chunk:
                y = _run_triton_chunk(x_2d, scores_f32, inds_2d)
            else:
                y_parts = [
                    _run_triton_chunk(
                        x_2d[s0 : min(s0 + triton_chunk, M)],
                        scores_f32[s0 : min(s0 + triton_chunk, M)],
                        inds_2d[s0 : min(s0 + triton_chunk, M)],
                    )
                    for s0 in range(0, M, triton_chunk)
                ]
                y = torch.cat(y_parts, dim=0)
        else:
            y = self._forward_batched_zero_sync(x_2d, scores_f32, inds_2d)

        return y.reshape(*orig_shape).to(orig_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate is None:
            raise RuntimeError("FacetBW16MoE.forward requires `gate`; call `forward_with_routing` for external routing")
        orig_shape = x.shape
        orig_dtype = x.dtype
        x_2d = x.reshape(-1, orig_shape[-1])

        gate_out = self.gate(x_2d)
        if isinstance(gate_out, tuple) and len(gate_out) == 3:
            # transformers >=5.x Qwen4MoeTextTopKRouter returns (router_logits, routing_weights, selected_experts)
            _, topk_scores, topk_inds = gate_out
            topk_scores = topk_scores.float()
        else:
            logits = gate_out[0] if isinstance(gate_out, tuple) else gate_out
            gates = F.softmax(logits.float(), dim=-1)
            topk_scores, topk_inds = torch.topk(gates, k=self.top_k, dim=-1)
            topk_scores = topk_scores / topk_scores.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        y = self.forward_with_routing(x_2d, topk_scores, topk_inds, out_dtype=torch.float32)

        if self.shared_expert is not None:
            shared_y = self.shared_expert(x_2d).float()
            if self.shared_expert_gate is not None:
                shared_y = torch.sigmoid(self.shared_expert_gate(x_2d).float()) * shared_y
            y = y + shared_y

        return y.reshape(*orig_shape).to(orig_dtype)


# ---------------------------------------------------------------------------
# Safetensors + BW16-Pack6 + 0-GiB PLE Direct Loader
# ---------------------------------------------------------------------------
def _apply_low_vram_embed_offload(named_mods: Mapping[str, nn.Module], target_dev: torch.device) -> dict[str, nn.Module]:
    cpu_embed_mods: dict[str, nn.Module] = {}
    if not _env_flag("GEOREFINE_FACET_CPU_EMBED"):
        return cpu_embed_mods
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
                    return F.embedding(input_ids.to("cpu", non_blocking=False), w_pin).to(
                        out_dev, non_blocking=True
                    )

                mod.forward = _cpu_embed_forward  # type: ignore[method-assign]
                mod.resident_bytes = lambda: 0  # type: ignore[attr-defined]
                cpu_embed_mods[mname] = mod
    if cpu_embed_mods and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cpu_embed_mods


def _apply_low_vram_lm_head_quant(
    named_mods: Mapping[str, nn.Module], lm_head_quant_mode: str
) -> dict[str, nn.Module]:
    quant_lm_head_mods: dict[str, nn.Module] = {}
    if lm_head_quant_mode not in ("q8", "q4"):
        return quant_lm_head_mods
    for mname, mod in named_mods.items():
        if mname.endswith("lm_head") and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
            if mod.weight.numel() > 0:
                with torch.no_grad():
                    mod.weight = nn.Parameter(torch.empty(0, dtype=mod.weight.dtype, device="cpu"), requires_grad=False)
                mod.quant_method = FacetQuantizedLMHeadMethod()  # type: ignore[assignment]

                def _quant_lm_head_forward(x: torch.Tensor, _m: nn.Module = mod) -> torch.Tensor:
                    bias = getattr(_m, "bias", None)
                    return _m._facet_lm_head_slot(x, bias=bias)  # type: ignore[attr-defined]

                mod.forward = _quant_lm_head_forward  # type: ignore[method-assign]
                quant_lm_head_mods[mname] = mod
    if quant_lm_head_mods and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return quant_lm_head_mods


def _normalize_safetensors_key_candidates(k: str) -> tuple[str, ...]:
    cands = [k]
    if k.startswith("model.language_model."):
        stripped = k[len("model.language_model.") :]
        cands.append("language_model.model." + stripped)
        cands.append("model." + stripped)
        cands.append(stripped)
    elif k.startswith("language_model.model."):
        stripped = k[len("language_model.model.") :]
        cands.append("model.language_model." + stripped)
        cands.append("model." + stripped)
    elif k == "lm_head.weight":
        cands.append("language_model.lm_head.weight")
    elif k == "language_model.lm_head.weight":
        cands.append("lm_head.weight")
    elif k.startswith("model.visual."):
        cands.append("visual." + k[len("model.visual.") :])
    elif k.startswith("visual."):
        cands.append("model." + k)
    elif k == "model.visual":
        cands.append("visual")
    elif k == "visual":
        cands.append("model.visual")
    return tuple(dict.fromkeys(cands))


def _resolve_layers_list(model: nn.Module) -> nn.ModuleList | None:
    for path in (
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "layers"),
        ("layers",),
    ):
        cur: Any = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList):
            return cur
    return None


def load_facet_safetensors_weights_into_model(
    model: nn.Module,
    model_dir: Path | str,
    *,
    device: torch.device | str | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Stream a `safetensors + BW16-Pack6 + PLE` Facet checkpoint directly into a PyTorch/vLLM model."""
    from safetensors import safe_open

    t0 = time.perf_counter()
    mdir = Path(model_dir)
    target_dev = _infer_model_device(model, device)
    named_mods = dict(model.named_modules())
    lm_head_quant_mode = _get_lm_head_quant_mode()
    use_scales_f16 = _env_flag("GEOREFINE_FACET_SCALES_F16")

    cfg_path = mdir / "config.json"
    cfg_dict: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    text_cfg = cfg_dict.get("text_config", cfg_dict) if isinstance(cfg_dict, dict) else {}
    resolved_top_k = int(
        top_k
        if top_k is not None
        else text_cfg.get("num_experts_per_tok", cfg_dict.get("num_experts_per_tok", 8))
    )

    # 1. Opt-in Low-VRAM hooks before streaming weights
    cpu_embed_mods = _apply_low_vram_embed_offload(named_mods, target_dev)
    quant_lm_head_mods = _apply_low_vram_lm_head_quant(named_mods, lm_head_quant_mode)

    # 2. Bind 0-GiB GPU OS-mmap PLE tables if present
    ple_tables_mapped = 0
    ple_manifest_path = _find_ple_manifest(mdir)
    layers_list = _resolve_layers_list(model)
    if ple_manifest_path is not None and layers_list is not None:
        ple_dir = ple_manifest_path.parent
        ple_manifest = json.loads(ple_manifest_path.read_text(encoding="utf-8"))
        for entry in ple_manifest:
            tname = str(entry["tensor"])
            V, D = int(entry["shape"][0]), int(entry["shape"][1])
            ple_file = ple_dir / str(entry["file"])
            # Match specific layer index from tensor name if present, else bind all layers with .ple
            layer_target: int | None = None
            if "layers." in tname:
                try:
                    layer_target = int(tname.split("layers.")[1].split(".")[0])
                except ValueError:
                    layer_target = None
            for lidx, layer in enumerate(layers_list):
                if layer_target is not None and lidx != layer_target:
                    continue
                ple_mod = getattr(layer, "ple", None)
                if ple_mod is not None and hasattr(ple_mod, "ple_embedding"):
                    ple_mod.ple_embedding.ngram_embedding = MmapQ8PLEEmbeddingTorch(ple_file, tname, V, D)
                    ple_tables_mapped += 1

    # 3. Discover safetensors shards
    idx_path = mdir / "model.safetensors.index.json"
    by_shard: dict[str, list[str]] = {}
    if idx_path.is_file():
        weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        for k, sfn in weight_map.items():
            by_shard.setdefault(sfn, []).append(k)
    else:
        for sf_path in sorted(mdir.glob("*.safetensors")):
            with safe_open(str(sf_path), framework="pt", device="cpu") as sf:
                by_shard[sf_path.name] = list(sf.keys())

    has_visual = any(k.startswith(("visual.", "model.visual.")) for k in named_mods)
    has_mtp = any(k.startswith(("mtp.", "model.mtp.")) for k in named_mods)

    moe_gu: dict[int, dict[str, torch.Tensor]] = {}
    moe_dn: dict[int, dict[str, torch.Tensor]] = {}
    linear_bw16: dict[str, dict[str, torch.Tensor]] = {}

    named_params = dict(model.named_parameters())
    named_bufs = dict(model.named_buffers())
    dense_loaded = 0
    skipped_uninstantiated = 0
    lm_head_resident_bytes = 0
    bw16_resident_bytes = 0
    moe_layers_bound = 0

    def _try_bind_moe_layer(lidx: int) -> None:
        nonlocal bw16_resident_bytes, moe_layers_bound
        if layers_list is None or lidx >= len(layers_list):
            return
        gu_d = moe_gu.get(lidx)
        dn_d = moe_dn.get(lidx)
        if gu_d is None or dn_d is None:
            return
        req = ("p0", "p1", "p2", "group_scale", "esc_row_ptr", "esc_expert_offset", "esc_col", "esc_z", "meta")
        if not (all(r in gu_d for r in req) and all(r in dn_d for r in req)):
            return
        moe_gu.pop(lidx, None)
        moe_dn.pop(lidx, None)
        gu_m = [int(v) for v in gu_d["meta"].tolist()]
        dn_m = [int(v) for v in dn_d["meta"].tolist()]
        gu_meta_t = (gu_m[0], gu_m[1], gu_m[2], bool(gu_m[3]), bool(gu_m[4]))
        dn_meta_t = (dn_m[0], dn_m[1], dn_m[2], bool(dn_m[3]), bool(dn_m[4]))
        old_mlp = layers_list[lidx].mlp
        experts_mod = getattr(old_mlp, "experts", None)
        experts_qm = getattr(experts_mod, "quant_method", None) if experts_mod is not None else None
        if experts_qm is not None and hasattr(experts_qm, "bind_packed_experts"):
            bw16_resident_bytes += int(
                experts_qm.bind_packed_experts(
                    experts_mod,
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
        layers_list[lidx].mlp = new_mlp
        bw16_resident_bytes += new_mlp.resident_bytes()
        moe_layers_bound += 1

    def _read_shard_tensors(shard_item: tuple[str, list[str]]) -> tuple[list[tuple[str, torch.Tensor]], int]:
        sfn, keys = shard_item
        loaded: list[tuple[str, torch.Tensor]] = []
        skipped = 0
        with safe_open(str(mdir / sfn), framework="pt", device="cpu") as sf:
            for k in keys:
                if (k.startswith("model.visual.") or k.startswith("visual.")) and not has_visual:
                    skipped += 1
                    continue
                if (k.startswith("mtp.") or k.startswith("model.mtp.")) and not has_mtp:
                    skipped += 1
                    continue
                loaded.append((k, sf.get_tensor(k)))
        return loaded, skipped

    def _ingest_tensor(k: str, tensor: torch.Tensor) -> None:
        nonlocal dense_loaded, skipped_uninstantiated, lm_head_resident_bytes
        matched_suf: str | None = None
        for suf in BW16_PACK6_SUFFIXES:
            if k.endswith(suf):
                matched_suf = suf[1:]
                break
        if matched_suf is not None:
            base = k[: -(len(matched_suf) + 1)]
            if ".mlp.experts.gate_up_proj" in base and "layers." in base:
                lidx = int(base.split("layers.")[1].split(".")[0])
                moe_gu.setdefault(lidx, {})[matched_suf] = tensor
                _try_bind_moe_layer(lidx)
            elif ".mlp.experts.down_proj" in base and "layers." in base:
                lidx = int(base.split("layers.")[1].split(".")[0])
                moe_dn.setdefault(lidx, {})[matched_suf] = tensor
                _try_bind_moe_layer(lidx)
            else:
                linear_bw16.setdefault(base, {})[matched_suf] = tensor
            return

        t = tensor
        dense_loaded += 1

        if cpu_embed_mods and k.endswith("embed_tokens.weight"):
            for _em in cpu_embed_mods.values():
                with torch.no_grad():
                    _em._cpu_embed_weight.copy_(t.to(dtype=_em._cpu_embed_weight.dtype))  # type: ignore[attr-defined]
            return

        if quant_lm_head_mods and k.endswith("lm_head.weight"):
            slot = FacetQuantizedLMHeadSlot(t, mode=lm_head_quant_mode, device=target_dev)
            lm_head_resident_bytes += slot.resident_bytes()
            for _lm in quant_lm_head_mods.values():
                _lm._facet_lm_head_slot = slot  # type: ignore[attr-defined]
                _lm.resident_bytes = slot.resident_bytes  # type: ignore[attr-defined]
            return

        nb = target_dev.type == "cuda"
        bound = False
        for cn in _normalize_safetensors_key_candidates(k):
            if cn in named_params:
                p_target = named_params[cn]
                with torch.no_grad():
                    if p_target.is_meta:
                        parent_n, _, leaf_n = cn.rpartition(".")
                        parent_m = named_mods[parent_n] if parent_n else model
                        new_p = nn.Parameter(
                            t.to(device=target_dev, dtype=t.dtype, non_blocking=nb),
                            requires_grad=p_target.requires_grad,
                        )
                        setattr(parent_m, leaf_n, new_p)
                        named_params[cn] = new_p
                    else:
                        p_target.data.copy_(t.to(device=p_target.device, dtype=p_target.dtype, non_blocking=nb))
                bound = True
                break
            if cn in named_bufs:
                b_target = named_bufs[cn]
                with torch.no_grad():
                    if b_target.is_meta:
                        parent_n, _, leaf_n = cn.rpartition(".")
                        parent_m = named_mods[parent_n] if parent_n else model
                        new_b = t.to(device=target_dev, dtype=t.dtype, non_blocking=nb)
                        parent_m.register_buffer(
                            leaf_n,
                            new_b,
                            persistent=(leaf_n not in getattr(parent_m, "_non_persistent_buffers_set", set())),
                        )
                        named_bufs[cn] = new_b
                    else:
                        b_target.data.copy_(t.to(device=b_target.device, dtype=b_target.dtype, non_blocking=nb))
                bound = True
                break
        if not bound:
            skipped_uninstantiated += 1

    shard_items = sorted(by_shard.items())
    cpu_n = os.cpu_count() or 8
    avail_gib = 128.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as _mf:
            for _line in _mf:
                if _line.startswith("MemAvailable:"):
                    avail_gib = int(_line.split()[1]) / (1024.0 * 1024.0)
                    break
    except OSError:
        pass
    ram_cap = max(2, int(avail_gib // 12.0))
    default_workers = max(1, min(16, ram_cap, max(4, cpu_n // 2)))
    raw_workers = os.environ.get("GEOREFINE_FACET_LOAD_WORKERS", "").strip()
    try:
        n_workers = max(1, min(32, int(raw_workers))) if raw_workers else default_workers
    except ValueError:
        n_workers = default_workers
    if n_workers > 1 and len(shard_items) > 1:
        with ThreadPoolExecutor(max_workers=min(n_workers, len(shard_items))) as ex:
            for loaded_list, skipped in ex.map(_read_shard_tensors, shard_items):
                skipped_uninstantiated += skipped
                for k, tensor in loaded_list:
                    _ingest_tensor(k, tensor)
    else:
        for shard_item in shard_items:
            loaded_list, skipped = _read_shard_tensors(shard_item)
            skipped_uninstantiated += skipped
            for k, tensor in loaded_list:
                _ingest_tensor(k, tensor)

    # 4. Bind any remaining MoE blocks (if split across shards)
    if layers_list is not None:
        for lidx in sorted(list(moe_gu.keys())):
            _try_bind_moe_layer(lidx)

    # 5. Bind any standalone 2D BW16-Pack6 linear modules
    linear_layers_bound = 0
    for base, parts in sorted(linear_bw16.items()):
        if not ("p0" in parts and "p1" in parts and "p2" in parts):
            continue
        meta_vals = [int(v) for v in parts["meta"].tolist()] if "meta" in parts else []
        fwht64, fwht64_seq = parse_bw16_pack6_linear_meta(meta_vals)
        mod_prefix = base[:-len(".weight")] if base.endswith(".weight") else base
        target_mod_name = None
        for cand in _normalize_safetensors_key_candidates(mod_prefix):
            if cand in named_mods:
                target_mod_name = cand
                break
        if target_mod_name is None:
            continue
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
        linear_layers_bound += 1

    return {
        "schema": "georefine.facet_safetensors_load_receipt.v1",
        "model_dir": str(mdir),
        "format": "safetensors_bw16_pack6",
        "moe_layers_bound": moe_layers_bound,
        "linear_layers_bound": linear_layers_bound,
        "bw16_resident_bytes": bw16_resident_bytes,
        "ple_tables_mapped": ple_tables_mapped,
        "ple_gpu_bytes": 0,
        "dense_loaded": dense_loaded,
        "skipped_uninstantiated": skipped_uninstantiated,
        "device": str(target_dev),
        "cpu_embed_offloaded": bool(cpu_embed_mods),
        "lm_head_quant_mode": lm_head_quant_mode,
        "lm_head_resident_bytes": lm_head_resident_bytes,
        "scales_f16": use_scales_f16,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def load_facet_model(
    model_path_or_id: str | Path,
    *,
    model: nn.Module | None = None,
    device: torch.device | str | None = None,
    trust_remote_code: bool = True,
    verify_manifest: bool = True,
    verify_tensor_sha256: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Unified high-level loader for BOTH `.glcu` and `safetensors + BW16-Pack6 + PLE` Facet models."""
    p = Path(model_path_or_id)
    if not p.is_dir():
        try:
            from huggingface_hub import snapshot_download

            p = Path(snapshot_download(repo_id=str(model_path_or_id)))
        except ImportError as exc:
            raise FileNotFoundError(
                f"Model directory not found locally: {model_path_or_id!r} "
                f"(install `huggingface_hub` to download remote HF repos)"
            ) from exc

    fmt = detect_facet_repo_format(p)
    if fmt is None:
        raise ValueError(
            f"Directory {p} is neither a GLC-UNI1 (.glcu) archive nor a BW16-Pack6 safetensors Facet repo"
        )

    target_dev = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if model is None:
        try:
            from transformers import AutoConfig, AutoModelForCausalLM
        except ImportError as exc:
            raise ImportError(
                "Loading a model without passing `model=...` requires `transformers` "
                "(`pip install georefine-runtime[transformers]`)"
            ) from exc
        cfg = AutoConfig.from_pretrained(str(p), trust_remote_code=trust_remote_code)
        # Instantiate skeleton on meta device (0.00 GiB VRAM / 0.00 GiB CPU RAM!)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=trust_remote_code)
        model.eval()

    if fmt == "glcu":
        receipt = load_facet_glcu_weights_into_vllm_model(
            model,
            p,
            device=target_dev,
            verify_manifest=verify_manifest,
            verify_tensor_sha256=verify_tensor_sha256,
        )
    else:
        receipt = load_facet_safetensors_weights_into_model(model, p, device=target_dev)

    # Materialize any remaining non-persistent meta buffers (e.g. rotary_emb.inv_freq) and tied weights
    for _mod in model.modules():
        if hasattr(_mod, "rope_init_fn") and hasattr(_mod, "inv_freq") and getattr(_mod, "inv_freq").is_meta:
            inv_freq, attn_scale = _mod.rope_init_fn(_mod.config, device=target_dev)
            _mod.register_buffer("inv_freq", inv_freq, persistent=False)
            if hasattr(_mod, "original_inv_freq"):
                _mod.original_inv_freq = inv_freq
            if hasattr(_mod, "attention_scaling"):
                _mod.attention_scaling = attn_scale
        for _bn, _bt in list(_mod.named_buffers(recurse=False)):
            if _bt is not None and _bt.is_meta:
                _mod.register_buffer(
                    _bn,
                    torch.zeros(_bt.shape, dtype=_bt.dtype, device=target_dev),
                    persistent=(_bn not in getattr(_mod, "_non_persistent_buffers_set", set())),
                )
    if hasattr(model, "tie_weights"):
        try:
            model.tie_weights()
        except Exception:
            pass
    return model, receipt


__all__ = [
    "BW16_PACK6_SUFFIXES",
    "TRITON_AVAILABLE",
    "FacetBW16Linear",
    "FacetBW16MoE",
    "MmapQ8PLEEmbeddingTorch",
    "detect_facet_repo_format",
    "load_facet_model",
    "load_facet_safetensors_weights_into_model",
    "pack_bw16_pack6_moe_torch",
    "pack_bw16_pack6_torch",
    "triton_bw16_pack6_moe_gemv",
    "unpack_bw16_pack6_batched",
    "unpack_bw16_pack6_to_tensor",
]
