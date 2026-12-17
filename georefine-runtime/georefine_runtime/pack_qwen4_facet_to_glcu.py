"""Convert Qwen4-35B-A3B Facet (`safetensors + fn_ple_store`) into a unified `GLC-UNI1` (`.glcu`) archive.

Preserves 100% of checkpoint tensors bit-exact:
  - 40L routed MoE `BW16-Pack6` experts -> `kind="bw16_pack6_moe"` with BW16-Huff (LMAX=12) or zlib
    entropy coding on disk (shrinking 35B disk size from ~34.5 GB to ~26-28 GB while restoring
    bit-identical Pack6 bitplanes + CSR escapes in VRAM).
  - 128 Q8 PLE N-gram tables -> `kind="mmap_q8_ple"` stored 4096-byte page-aligned inside `.ple.glcu`
    (or main `.glcu`) for `0.0 GiB` GPU VRAM OS-mmap reads.
  - All lossless backbone, router, shared-expert, vision, 31 MTP head, and native `int64`/`float32`
    PLE offset / RoPE tensors -> `kind="torch_tensor"` with exact dtype & SHA-256 verification.

Usage:
    python -m georefine_runtime.pack_qwen4_facet_to_glcu \\
        --src /path/to/Selenite-Qwen4-35B-A3B-Facet \\
        --dst /path/to/Selenite-Qwen4-35B-A3B-Facet-GLCU \\
        --z-coder bw16_huff
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import shutil
import struct
import time
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from georefine_runtime.qwen4_facet_torch import (
    BW16_PACK6_SUFFIXES,
    _find_ple_manifest,
    _parse_safetensors_header,
)
from georefine_runtime.vllm_facet_bw16_plugin import (
    GLC_UNI_INDEX_FILENAME,
    GLC_UNI_MAGIC,
    load_glc_uni_core_lib,
    pack_bw16_huff_gsr64,
)

PAGE_SIZE = 4096

_PASSTHROUGH_META_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


def _make_glcu_frame(meta: dict[str, Any], body: bytes, *, raw_passthrough: bool = False) -> bytes:
    hdr_z = zlib.compress(json.dumps(meta, separators=(",", ":")).encode("utf-8"))
    flags = 3 if raw_passthrough else 2
    return struct.pack("<8sBBI", GLC_UNI_MAGIC, 1, flags, len(hdr_z)) + hdr_z + body


def unpack_pack6_to_exact_z_codes_np(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    esc_row_ptr: np.ndarray | None = None,
    esc_col: np.ndarray | None = None,
    esc_z: np.ndarray | None = None,
) -> np.ndarray:
    """Bit-exact integer unpack of 2D BW16-Pack6 bitplanes + CSR escapes back to `int8[N, K]`."""
    w0 = np.ascontiguousarray(p0).view(np.uint32)
    w1 = np.ascontiguousarray(p1).view(np.uint32)
    w2 = np.ascontiguousarray(p2).view(np.uint32)
    N, n_blk16 = int(w0.shape[0]), int(w0.shape[1])
    K = n_blk16 * 16

    # Bit-planar 2-bit Pack6 unpack (exact parity with fn_moe.metal & Selenite-Qwen4-35B-A3B-Facet):
    shifts = np.arange(0, 32, 2, dtype=np.uint32)
    b0 = (w0[..., None] >> shifts) & np.uint32(3)
    b1 = (w1[..., None] >> shifts) & np.uint32(3)
    b2 = (w2[..., None] >> shifts) & np.uint32(3)
    q = (b0 | (b1 << np.uint32(2)) | (b2 << np.uint32(4))).reshape(N, K).astype(np.int16)
    z = np.where(q == 0, 0, q - 32).astype(np.int8)
    if esc_row_ptr is not None and esc_col is not None and esc_z is not None:
        rptr = np.ascontiguousarray(esc_row_ptr).view(np.uint32)
        total_esc = int(rptr[-1])
        if total_esc > 0:
            ec = np.ascontiguousarray(esc_col).view(np.uint16)[:total_esc]
            ez = np.ascontiguousarray(esc_z, dtype=np.int8)[:total_esc]
            counts = np.diff(rptr).astype(np.int64)
            rows = np.repeat(np.arange(N, dtype=np.int64), counts)
            z[rows, ec] = ez
    return z


def decode_bw16_huff_z_codes_py(
    huff_stream: np.ndarray,
    grp_bit_off: np.ndarray,
    huff_lut: np.ndarray,
    total_rows: int,
    in_features: int,
) -> np.ndarray:
    """Bit-exact canonical LMAX=12 Huffman decoder returning `int8[total_rows, in_features]`."""
    stream = bytes(huff_stream)
    slen = len(stream)
    lut = huff_lut.tolist()
    n_groups = in_features // 64
    goff = grp_bit_off.reshape(total_rows, n_groups)
    out = np.empty((total_rows, in_features), dtype=np.int8)

    for r in range(total_rows):
        for g in range(n_groups):
            bpos = int(goff[r, g])
            col = g * 64
            for j in range(64):
                byte_pos = bpos >> 3
                bit_off = bpos & 7
                b0 = stream[byte_pos] if byte_pos < slen else 0
                b1 = stream[byte_pos + 1] if byte_pos + 1 < slen else 0
                b2 = stream[byte_pos + 2] if byte_pos + 2 < slen else 0
                key = ((b0 << 16) | (b1 << 8) | b2) >> (12 - bit_off) & 0xFFF
                entry = lut[key]
                z_u8 = entry & 0xFF
                out[r, col + j] = np.int8(z_u8 - 256 if z_u8 >= 128 else z_u8)
                bpos += entry >> 8
    return out


def encode_bw16_huff_z_codes(
    z_2d: np.ndarray,
    *,
    core_lib: ctypes.CDLL | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast C17 (`glc_uni_bw16_huff_encode_z_i8`) LMAX=12 Huffman encoder with exact Python fallback."""
    zc = np.ascontiguousarray(z_2d, dtype=np.int8)
    out_f, in_f = int(zc.shape[0]), int(zc.shape[1])
    lib = core_lib if core_lib is not None else load_glc_uni_core_lib()
    if lib is not None and hasattr(lib, "glc_uni_bw16_huff_encode_z_i8"):
        grp_bit_off = np.empty((out_f, in_f // 64), dtype=np.uint32)
        huff_lut = np.empty(4096, dtype=np.uint16)
        needed = ctypes.c_size_t(0)
        rc = lib.glc_uni_bw16_huff_encode_z_i8(
            zc.ctypes.data,
            out_f,
            in_f,
            None,
            0,
            ctypes.byref(needed),
            grp_bit_off.ctypes.data,
            huff_lut.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"glc_uni_bw16_huff_encode_z_i8 size query failed with rc={rc}")
        cap = int(needed.value) + 4
        stream_u8 = np.zeros(cap, dtype=np.uint8)
        written = ctypes.c_size_t(0)
        rc = lib.glc_uni_bw16_huff_encode_z_i8(
            zc.ctypes.data,
            out_f,
            in_f,
            stream_u8.ctypes.data,
            cap,
            ctypes.byref(written),
            grp_bit_off.ctypes.data,
            huff_lut.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"glc_uni_bw16_huff_encode_z_i8 failed with rc={rc}")
        return np.ascontiguousarray(stream_u8[: int(written.value) + 4]), grp_bit_off, huff_lut
    return pack_bw16_huff_gsr64(zc, core_lib=lib)


def decode_bw16_huff_z_codes(
    huff_stream: np.ndarray,
    grp_bit_off: np.ndarray,
    huff_lut: np.ndarray,
    total_rows: int,
    in_features: int,
    *,
    core_lib: ctypes.CDLL | None = None,
) -> np.ndarray:
    """Fast C17 (`glc_uni_bw16_huff_decode_z_i8`) Huffman decode with bit-exact Python fallback."""
    lib = core_lib if core_lib is not None else load_glc_uni_core_lib()
    if lib is not None and hasattr(lib, "glc_uni_bw16_huff_decode_z_i8"):
        hs = np.ascontiguousarray(huff_stream, dtype=np.uint8)
        go = np.ascontiguousarray(grp_bit_off, dtype=np.uint32)
        hl = np.ascontiguousarray(huff_lut, dtype=np.uint16)
        out = np.empty((total_rows, in_features), dtype=np.int8)
        rc = lib.glc_uni_bw16_huff_decode_z_i8(
            hs.ctypes.data,
            int(hs.size),
            go.ctypes.data,
            hl.ctypes.data,
            out.ctypes.data,
            int(total_rows),
            int(in_features),
        )
        if rc != 0:
            raise RuntimeError(f"glc_uni_bw16_huff_decode_z_i8 failed with rc={rc}")
        return out
    return decode_bw16_huff_z_codes_py(huff_stream, grp_bit_off, huff_lut, total_rows, in_features)


def _encode_bw16_pack6_group_frame(
    parts: Mapping[str, torch.Tensor],
    *,
    is_moe: bool,
    z_coder: str = "bw16_huff",
) -> tuple[bytes, dict[str, Any]]:
    """Encode a 3D MoE (`bw16_pack6_moe`) or 2D linear (`bw16_pack6_linear`) BW16-Pack6 group into GLC-UNI1."""
    p0_t = parts["p0"].detach().cpu().numpy()
    p1_t = parts["p1"].detach().cpu().numpy()
    p2_t = parts["p2"].detach().cpu().numpy()
    meta_arr = parts["meta"].detach().cpu().to(torch.int64).numpy()

    if is_moe:
        E, N, n_blk16 = int(p0_t.shape[0]), int(p0_t.shape[1]), int(p0_t.shape[2])
        K = n_blk16 * 16
        rptr_all = parts["esc_row_ptr"].detach().cpu().numpy()
        eoff = parts["esc_expert_offset"].detach().cpu().to(torch.int64).numpy().tolist()
        ecol_all = parts["esc_col"].detach().cpu().numpy()
        ez_all = parts["esc_z"].detach().cpu().numpy()
        z_list = []
        for e in range(E):
            s_e, e_e = int(eoff[e]), int(eoff[e + 1])
            z_e = unpack_pack6_to_exact_z_codes_np(
                p0_t[e],
                p1_t[e],
                p2_t[e],
                rptr_all[e],
                ecol_all[s_e:e_e] if e_e > s_e else None,
                ez_all[s_e:e_e] if e_e > s_e else None,
            )
            z_list.append(z_e)
        z_all = np.ascontiguousarray(np.stack(z_list, axis=0), dtype=np.int8)
        z_2d = z_all.reshape(E * N, K)
        shape_list = [E, N, K]
    else:
        N, n_blk16 = int(p0_t.shape[0]), int(p0_t.shape[1])
        K = n_blk16 * 16
        z_all = unpack_pack6_to_exact_z_codes_np(
            p0_t,
            p1_t,
            p2_t,
            parts["esc_row_ptr"].detach().cpu().numpy() if "esc_row_ptr" in parts else None,
            parts["esc_col"].detach().cpu().numpy() if "esc_col" in parts else None,
            parts["esc_z"].detach().cpu().numpy() if "esc_z" in parts else None,
        )
        z_2d = z_all
        shape_list = [N, K]

    gs_np = (
        np.ascontiguousarray(parts["group_scale"].detach().cpu().to(torch.float16).numpy(), dtype=np.float16)
        if "group_scale" in parts
        else None
    )
    rs_np = (
        np.ascontiguousarray(parts["row_scale"].detach().cpu().to(torch.float32).numpy(), dtype=np.float32)
        if "row_scale" in parts
        else None
    )
    cid_np = (
        np.ascontiguousarray(parts["cid"].detach().cpu().numpy(), dtype=np.uint8)
        if "cid" in parts
        else None
    )

    h = hashlib.sha256()
    h.update(z_all.tobytes())
    if gs_np is not None:
        h.update(gs_np.tobytes())
    if rs_np is not None:
        h.update(rs_np.tobytes())
    if cid_np is not None:
        h.update(cid_np.tobytes())
    h.update(meta_arr.tobytes())
    src_sha = h.hexdigest()

    body_parts: list[bytes] = []
    sections: list[dict[str, Any]] = []

    eff_z_coder = z_coder
    if eff_z_coder == "bw16_huff" and (int(z_2d.shape[1]) % 64) != 0:
        eff_z_coder = "zlib"

    if eff_z_coder == "bw16_huff":
        try:
            hs, go, hl = encode_bw16_huff_z_codes(z_2d)
        except RuntimeError:
            eff_z_coder = "zlib"
        else:
            hs_b = hs.tobytes()
            go_b = zlib.compress(go.tobytes(), level=3)
            hl_b = hl.tobytes()
            body_parts.extend([hs_b, go_b, hl_b])
            sections.append({"name": "huff_stream", "nbytes": len(hs_b), "dtype": "uint8", "shape": [int(hs.size)]})
            sections.append({"name": "grp_bit_off_z", "nbytes": len(go_b), "dtype": "uint32", "shape": list(go.shape)})
            sections.append({"name": "huff_lut", "nbytes": len(hl_b), "dtype": "uint16", "shape": [int(hl.size)]})
    if eff_z_coder == "zlib":
        z_b = zlib.compress(z_all.tobytes(), level=6)
        body_parts.append(z_b)
        sections.append({"name": "z_codes_z", "nbytes": len(z_b), "dtype": "int8", "shape": shape_list})
    elif eff_z_coder != "bw16_huff":
        raise ValueError(f"Unsupported z_coder={z_coder!r}; expected 'bw16_huff' or 'zlib'")

    if gs_np is not None:
        gs_b = zlib.compress(gs_np.tobytes(), level=3)
        body_parts.append(gs_b)
        sections.append({"name": "group_scale_z", "nbytes": len(gs_b), "dtype": "float16", "shape": list(gs_np.shape)})
    if rs_np is not None:
        rs_b = rs_np.tobytes()
        body_parts.append(rs_b)
        sections.append({"name": "row_scale", "nbytes": len(rs_b), "dtype": "float32", "shape": list(rs_np.shape)})
    if cid_np is not None:
        cid_b = zlib.compress(cid_np.tobytes(), level=3)
        body_parts.append(cid_b)
        sections.append({"name": "cid_z", "nbytes": len(cid_b), "dtype": "uint8", "shape": list(cid_np.shape)})

    body = b"".join(body_parts)
    src_bytes = z_all.nbytes + (gs_np.nbytes if gs_np is not None else 0)
    frame_meta = {
        "v": 1,
        "z_coder": eff_z_coder,
        "is_moe": bool(is_moe),
        "shape": shape_list,
        "meta": [int(v) for v in meta_arr.tolist()],
        "source_bytes": src_bytes,
        "source_sha256": src_sha,
        "sections": sections,
    }
    frame = _make_glcu_frame(frame_meta, body, raw_passthrough=False)
    idx_entry = {
        "kind": "bw16_pack6_moe" if is_moe else "bw16_pack6_linear",
        "shape": shape_list,
        "z_coder": eff_z_coder,
        "meta": [int(v) for v in meta_arr.tolist()],
        "source_bytes": src_bytes,
        "source_sha256": src_sha,
        "representation": "bw16_pack6_moe" if is_moe else "bw16_pack6_linear",
    }
    return frame, idx_entry


def _pack_bits_lsb(vals: np.ndarray, width_bits: int) -> bytes:
    n = int(vals.size)
    if width_bits == 8:
        return np.ascontiguousarray(vals, dtype=np.uint8).tobytes()
    bits = ((vals.astype(np.uint16)[:, None] >> np.arange(width_bits, dtype=np.uint16)) & 1).astype(np.uint8)
    packed = np.packbits(bits.ravel(), bitorder="little").tobytes()
    return struct.pack("<I", n) + packed


def _encode_torch_tensor_frame(
    t: torch.Tensor,
    *,
    core_lib: ctypes.CDLL | None = None,
    compress_bf16: bool = True,
) -> tuple[bytes, dict[str, Any]]:
    """Encode any dense PyTorch tensor (BF16/FP32/INT64/etc.) bit-exact into a GLC-UNI1 frame."""
    t_cpu = t.detach().cpu().contiguous()
    dtype_name = str(t_cpu.dtype).replace("torch.", "")
    raw_bytes = t_cpu.view(torch.uint8).numpy().tobytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()

    # For large BF16 tensors when C17 rANS16 is available, compress exponent plane bit-exact
    lib = core_lib if core_lib is not None else load_glc_uni_core_lib()
    if (
        compress_bf16
        and t_cpu.dtype == torch.bfloat16
        and t_cpu.numel() >= 4096
        and lib is not None
        and hasattr(lib, "glc_uni_rans16_encode")
    ):
        u16 = t_cpu.view(torch.uint16).numpy().ravel()
        exp = np.ascontiguousarray((u16 >> 7) & 0xFF, dtype=np.uint8)
        out_cap = int(exp.size) + 4096
        out_buf = np.empty(out_cap, dtype=np.uint8)
        out_len = ctypes.c_size_t(0)
        rc = lib.glc_uni_rans16_encode(
            exp.ctypes.data, int(exp.size), out_buf.ctypes.data, out_cap, ctypes.byref(out_len)
        )
        if rc == 0 and int(out_len.value) < int(exp.size):
            man = (u16 & 0x7F).astype(np.uint8)
            sign = ((u16 >> 15) & 1).astype(np.uint8)
            p_man = _pack_bits_lsb(man, 7)
            p_exp = out_buf[: int(out_len.value)].tobytes()
            p_sign = _pack_bits_lsb(sign, 1)
            meta = {
                "v": 1,
                "source_bytes": len(raw_bytes),
                "source_sha256": sha,
                "layout": {"n_records": int(u16.size), "shape": list(t_cpu.shape)},
                "planes": [
                    {"name": "man", "coder_id": 0, "width_bits": 7, "nbytes": len(p_man), "transform": "identity"},
                    {"name": "exp", "coder_id": 3, "width_bits": 8, "nbytes": len(p_exp), "transform": "identity"},
                    {"name": "sign", "coder_id": 0, "width_bits": 1, "nbytes": len(p_sign), "transform": "identity"},
                ],
                "spec": {"mode": "bit_struct", "name": "bf16", "record_bits": 16, "bit_fields": [], "planes": []},
            }
            frame = _make_glcu_frame(meta, p_man + p_exp + p_sign, raw_passthrough=False)
            idx_entry = {
                "kind": "torch_tensor",
                "dtype": dtype_name,
                "shape": list(t_cpu.shape),
                "source_bytes": len(raw_bytes),
                "source_sha256": sha,
                "representation": dtype_name,
            }
            return frame, idx_entry

    meta = {
        "v": 1,
        "source_bytes": len(raw_bytes),
        "source_sha256": sha,
        "layout": {"n_records": int(t_cpu.numel()), "shape": list(t_cpu.shape)},
        "spec": {"mode": "raw", "name": dtype_name, "record_bits": t_cpu.element_size() * 8},
    }
    frame = _make_glcu_frame(meta, raw_bytes, raw_passthrough=True)
    idx_entry = {
        "kind": "torch_tensor",
        "dtype": dtype_name,
        "shape": list(t_cpu.shape),
        "source_bytes": len(raw_bytes),
        "source_sha256": sha,
        "representation": dtype_name,
    }
    return frame, idx_entry


def _write_page_aligned_ple_frame(
    fh: Any,
    q8_bytes: bytes,
    scale_bytes: bytes,
    shape: list[int],
    tensor_name: str,
) -> dict[str, Any]:
    """Write a self-describing 4096-byte page-aligned `kind="mmap_q8_ple"` GLC-UNI1 frame for 0-GiB OS mmap."""
    # Ensure frame itself begins on a 4096-byte boundary so q8_rel_offset == 4096 is deterministic
    pre_pad = (-fh.tell()) % PAGE_SIZE
    if pre_pad:
        fh.write(b"\x00" * pre_pad)
    frame_off = fh.tell()

    h = hashlib.sha256()
    h.update(q8_bytes)
    h.update(scale_bytes)
    sha = h.hexdigest()

    q8_rel_offset = PAGE_SIZE
    scale_rel_offset = q8_rel_offset + ((len(q8_bytes) + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE

    meta = {
        "v": 1,
        "kind": "mmap_q8_ple",
        "tensor": tensor_name,
        "shape": shape,
        "q8_rel_offset": q8_rel_offset,
        "scale_rel_offset": scale_rel_offset,
        "q8_nbytes": len(q8_bytes),
        "scale_nbytes": len(scale_bytes),
        "source_bytes": len(q8_bytes) + len(scale_bytes),
        "source_sha256": sha,
    }
    hdr_z = zlib.compress(json.dumps(meta, separators=(",", ":")).encode("utf-8"))
    prefix = struct.pack("<8sBBI", GLC_UNI_MAGIC, 1, 3, len(hdr_z)) + hdr_z
    if len(prefix) > PAGE_SIZE:
        raise ValueError(f"mmap_q8_ple header ({len(prefix)} B) exceeds PAGE_SIZE ({PAGE_SIZE} B)")
    fh.write(prefix)
    fh.write(b"\x00" * (q8_rel_offset - len(prefix)))

    q8_file_offset = fh.tell()
    assert q8_file_offset == frame_off + q8_rel_offset and q8_file_offset % PAGE_SIZE == 0
    fh.write(q8_bytes)

    pad2 = (frame_off + scale_rel_offset) - fh.tell()
    if pad2:
        fh.write(b"\x00" * pad2)
    scale_file_offset = fh.tell()
    assert scale_file_offset == frame_off + scale_rel_offset and scale_file_offset % PAGE_SIZE == 0
    fh.write(scale_bytes)

    end_off = fh.tell()
    return {
        "kind": "mmap_q8_ple",
        "shape": shape,
        "offset": frame_off,
        "nbytes": end_off - frame_off,
        "q8_file_offset": q8_file_offset,
        "scale_file_offset": scale_file_offset,
        "q8_nbytes": len(q8_bytes),
        "scale_nbytes": len(scale_bytes),
        "source_bytes": len(q8_bytes) + len(scale_bytes),
        "source_sha256": sha,
        "representation": "mmap_q8_ple",
    }


def estimate_qwen4_35b_glcu_disk_bytes(
    *,
    moe_params: int = 32_500_000_000,
    huff_bpw: float = 4.45,
    dense_bf16_params: int = 3_500_000_000,
    ple_q8_bytes: int = 2_000_000_000,
) -> dict[str, Any]:
    """Estimate unified `.glcu` disk footprint for Selenite-Qwen4-35B-A3B-Facet."""
    moe_z_bytes = int(moe_params * (huff_bpw / 8.0))
    moe_scale_bytes = (moe_params // 64) * 2
    dense_bytes = int(dense_bf16_params * (12.0 / 8.0))
    total_bytes = moe_z_bytes + moe_scale_bytes + dense_bytes + int(ple_q8_bytes)
    return {
        "moe_huff_bytes": moe_z_bytes,
        "moe_scales_f16_bytes": moe_scale_bytes,
        "dense_and_mtp_bytes": dense_bytes,
        "mmap_ple_q8_bytes": int(ple_q8_bytes),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / 1e9, 2),
        "total_gib": round(total_bytes / (1024**3), 2),
    }


def pack_qwen4_facet_to_glcu(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    z_coder: str = "bw16_huff",
    max_shard_bytes: int = 4_500_000_000,
    separate_ple_shard: bool = True,
) -> dict[str, Any]:
    """Repack a `safetensors + fn_ple_store` Qwen4 Facet directory into a unified `GLC-UNI1` `.glcu` archive."""
    from safetensors import safe_open

    t0 = time.perf_counter()
    sdir = Path(src_dir)
    ddir = Path(dst_dir)
    ddir.mkdir(parents=True, exist_ok=True)

    # Copy config, tokenizer, and custom remote-code metadata files if present
    for fname in _PASSTHROUGH_META_FILES:
        src_f = sdir / fname
        if src_f.is_file():
            shutil.copy2(src_f, ddir / fname)
    for pat in ("*.py", "*.tiktoken", "*.model", "*.jinja"):
        for src_f in sorted(sdir.glob(pat)):
            if src_f.is_file() and not (ddir / src_f.name).exists():
                shutil.copy2(src_f, ddir / src_f.name)

    # Discover all safetensors shards
    idx_path = sdir / "model.safetensors.index.json"
    by_shard: dict[str, list[str]] = {}
    if idx_path.is_file():
        wmap: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        for k, sfn in wmap.items():
            by_shard.setdefault(sfn, []).append(k)
    else:
        for sf_path in sorted(sdir.glob("*.safetensors")):
            with safe_open(str(sf_path), framework="pt", device="cpu") as sf:
                by_shard[sf_path.name] = list(sf.keys())

    # Group BW16-Pack6 multi-key tensors across shards
    bw16_groups: dict[str, dict[str, tuple[str, str]]] = {}
    dense_keys: list[tuple[str, str]] = []
    for sfn, keys in sorted(by_shard.items()):
        for k in sorted(keys):
            matched_suf: str | None = None
            for suf in BW16_PACK6_SUFFIXES:
                if k.endswith(suf):
                    matched_suf = suf[1:]
                    break
            if matched_suf is not None:
                base = k[: -(len(matched_suf) + 1)]
                bw16_groups.setdefault(base, {})[matched_suf] = (sfn, k)
            else:
                dense_keys.append((sfn, k))

    tensors_idx: dict[str, dict[str, Any]] = {}
    shard_idx = 1
    shard_name = f"model-{shard_idx:05d}.glcu"
    shard_fh = (ddir / shard_name).open("wb")
    written_shards = [shard_name]

    def _maybe_rotate_shard(next_nbytes: int) -> None:
        nonlocal shard_idx, shard_name, shard_fh
        if shard_fh.tell() > 0 and shard_fh.tell() + next_nbytes > max_shard_bytes:
            shard_fh.close()
            shard_idx += 1
            shard_name = f"model-{shard_idx:05d}.glcu"
            shard_fh = (ddir / shard_name).open("wb")
            written_shards.append(shard_name)

    moe_packed = 0
    linear_packed = 0
    dense_packed = 0
    mtp_packed = 0
    ple_packed = 0

    try:
        # 1. Pack BW16-Pack6 MoE and 2D linear groups
        for base in sorted(bw16_groups.keys()):
            suf_map = bw16_groups[base]
            parts: dict[str, torch.Tensor] = {}
            by_file: dict[str, list[tuple[str, str]]] = {}
            for suf, (sfn, full_k) in suf_map.items():
                by_file.setdefault(sfn, []).append((suf, full_k))
            for sfn, items in by_file.items():
                with safe_open(str(sdir / sfn), framework="pt", device="cpu") as sf:
                    for suf, full_k in items:
                        parts[suf] = sf.get_tensor(full_k)
            is_moe = "esc_expert_offset" in parts or parts["p0"].ndim == 3
            frame, entry = _encode_bw16_pack6_group_frame(parts, is_moe=is_moe, z_coder=z_coder)
            _maybe_rotate_shard(len(frame))
            off = shard_fh.tell()
            shard_fh.write(frame)
            entry["offset"] = off
            entry["nbytes"] = len(frame)
            entry["shard_file"] = shard_name
            tensors_idx[base] = entry
            if is_moe:
                moe_packed += 1
            else:
                linear_packed += 1

        # 2. Pack all lossless dense tensors (backbone, routers, shared experts, vision, 31 MTP heads, int64 PLE offsets)
        dense_by_file: dict[str, list[str]] = {}
        for sfn, k in dense_keys:
            dense_by_file.setdefault(sfn, []).append(k)
        for sfn, keys in sorted(dense_by_file.items()):
            with safe_open(str(sdir / sfn), framework="pt", device="cpu") as sf:
                for k in keys:
                    t = sf.get_tensor(k)
                    frame, entry = _encode_torch_tensor_frame(t)
                    _maybe_rotate_shard(len(frame))
                    off = shard_fh.tell()
                    shard_fh.write(frame)
                    entry["offset"] = off
                    entry["nbytes"] = len(frame)
                    entry["shard_file"] = shard_name
                    tensors_idx[k] = entry
                    dense_packed += 1
                    if k.startswith("mtp.") or ".mtp." in k:
                        mtp_packed += 1

        # 3. Pack 4096-byte page-aligned Q8 PLE tables for 0-GiB OS mmap
        ple_manifest_path = _find_ple_manifest(sdir)
        if ple_manifest_path is not None:
            ple_dir = ple_manifest_path.parent
            ple_manifest = json.loads(ple_manifest_path.read_text(encoding="utf-8"))
            if separate_ple_shard:
                ple_shard_name = "ple.glcu"
                ple_fh = (ddir / ple_shard_name).open("wb")
                written_shards.append(ple_shard_name)
            else:
                ple_shard_name = shard_name
                ple_fh = shard_fh
            try:
                for p_ent in ple_manifest:
                    tname = str(p_ent["tensor"])
                    shape = [int(p_ent["shape"][0]), int(p_ent["shape"][1])]
                    ple_path = ple_dir / str(p_ent["file"])
                    data_start, hdr = _parse_safetensors_header(ple_path)
                    q8_meta = hdr[f"{tname}.q8"]
                    sc_meta = hdr[f"{tname}.scale"]
                    with ple_path.open("rb") as pf:
                        pf.seek(data_start + int(q8_meta["data_offsets"][0]))
                        q8_bytes = pf.read(int(q8_meta["data_offsets"][1]) - int(q8_meta["data_offsets"][0]))
                        pf.seek(data_start + int(sc_meta["data_offsets"][0]))
                        sc_bytes = pf.read(int(sc_meta["data_offsets"][1]) - int(sc_meta["data_offsets"][0]))
                    entry = _write_page_aligned_ple_frame(ple_fh, q8_bytes, sc_bytes, shape, tname)
                    entry["shard_file"] = ple_shard_name
                    tensors_idx[tname] = entry
                    ple_packed += 1
            finally:
                if separate_ple_shard:
                    ple_fh.close()
    finally:
        shard_fh.close()

    total_disk_bytes = sum((ddir / sf).stat().st_size for sf in written_shards)
    shard_sha256: dict[str, str] = {}
    for sf in written_shards:
        h_sh = hashlib.sha256()
        with (ddir / sf).open("rb") as sfh:
            while True:
                chunk = sfh.read(8 * 1024 * 1024)
                if not chunk:
                    break
                h_sh.update(chunk)
        shard_sha256[sf] = h_sh.hexdigest()

    manifest: dict[str, Any] = {
        "schema": "georefine.glc_uni.checkpoint.v1",
        "blob_file": written_shards[0],
        "shards": written_shards,
        "shard_sha256": shard_sha256,
        "z_coder": z_coder,
        "tensors": tensors_idx,
    }
    manifest["archive_identity_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    (ddir / GLC_UNI_INDEX_FILENAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "schema": "georefine.qwen4_glcu_pack_receipt.v1",
        "src_dir": str(sdir),
        "dst_dir": str(ddir),
        "z_coder": z_coder,
        "shards": written_shards,
        "moe_packed": moe_packed,
        "linear_packed": linear_packed,
        "dense_packed": dense_packed,
        "mtp_packed": mtp_packed,
        "ple_packed": ple_packed,
        "total_tensors": len(tensors_idx),
        "total_disk_bytes": total_disk_bytes,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="pack_qwen4_facet_to_glcu",
        description="Pack a Qwen4 Facet safetensors + fn_ple_store checkpoint into a unified GLC-UNI1 (.glcu) archive.",
    )
    p.add_argument("--src", required=True, help="Source safetensors + fn_ple_store directory.")
    p.add_argument("--dst", required=True, help="Destination .glcu archive directory.")
    p.add_argument("--z-coder", choices=("bw16_huff", "zlib"), default="bw16_huff", help="On-disk z_codes entropy coder.")
    p.add_argument("--max-shard-bytes", type=int, default=4_500_000_000, help="Max bytes per .glcu shard.")
    p.add_argument("--single-file", action="store_true", help="Keep PLE inside the main .glcu file instead of ple.glcu.")
    args = p.parse_args(argv)
    receipt = pack_qwen4_facet_to_glcu(
        args.src,
        args.dst,
        z_coder=args.z_coder,
        max_shard_bytes=args.max_shard_bytes,
        separate_ple_shard=not args.single_file,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "PAGE_SIZE",
    "decode_bw16_huff_z_codes",
    "decode_bw16_huff_z_codes_py",
    "encode_bw16_huff_z_codes",
    "estimate_qwen4_35b_glcu_disk_bytes",
    "pack_qwen4_facet_to_glcu",
    "unpack_pack6_to_exact_z_codes_np",
]
