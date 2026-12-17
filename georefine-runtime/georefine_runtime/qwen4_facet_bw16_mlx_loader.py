"""Native Apple Silicon Metal/MLX loader for Selenite-Qwen4-35B-A3B-Facet (BW16-Pack6 + 8-bit mmap PLE).

Loads a certified Selenite-Qwen4-35B-A3B-Facet checkpoint (Original or Abliterated) into
`mlx_vlm`'s `Qwen4Exp` LanguageModel with:
  1. Packed `BW16-Pack6` (+ FWHT-64 + GSR-64 + CSR tail escapes) routed MoE experts
     executed directly via `metal_bw16_pack6_linear` (no dense BF16 materialization)
  2. Zero-GPU-RAM `MmapQ8PLEEmbedding` reading the 8-bit per-row PLE N-gram table
     directly from NVMe SSD via OS `mmap` (`0.0 GiB` Unified Memory, ~40.96 GB saved)
  3. Exact native dtype preservation for `int64` PLE hash offsets/multipliers and BF16
     protected backbone/router/shared-expert/GDN/QSA tensors.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import struct
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from georefine_runtime.metal_bw16_pack6_facet import (
    BW16Pack6PackedMLX,
    metal_bw16_pack6_linear,
)


def _parse_safetensors_header(fpath: str) -> Tuple[int, Dict[str, dict]]:
    with open(fpath, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + hdr_len, hdr


class MmapQ8PLEEmbedding(nn.Module):
    """Zero-GPU-RAM OS-mmap-backed 8-bit per-row PLE N-gram embedding table.

    Reads only the few rows needed per decode token (`int8[D]` + `float16` scale) directly
    from the OS page-cached `fn_ple_store/*.safetensors` file on NVMe SSD, saving ~40.96 GB
    of Unified Memory (`0.0 GiB` RAM resident).
    """

    def __init__(
        self,
        ple_file: str | Path,
        tensor_name: str,
        num_rows: int,
        dims: int,
        *,
        q8_offset: Optional[int] = None,
        scale_offset: Optional[int] = None,
    ) -> None:
        super().__init__()
        self._fpath = str(ple_file)
        self._tensor_name = tensor_name
        self._num_rows = int(num_rows)
        self._dims = int(dims)
        self._fh = open(self._fpath, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        if q8_offset is not None and scale_offset is not None:
            self._q8_base = int(q8_offset)
            self._sc_base = int(scale_offset)
        else:
            data_start, hdr = _parse_safetensors_header(self._fpath)
            q8_key = f"{tensor_name}.q8"
            sc_key = f"{tensor_name}.scale"
            self._q8_base = data_start + int(hdr[q8_key]["data_offsets"][0])
            self._sc_base = data_start + int(hdr[sc_key]["data_offsets"][0])

    def __call__(self, indices: mx.array) -> mx.array:
        idx_np = np.asarray(indices, dtype=np.int64)
        orig_shape = idx_np.shape
        flat = idx_np.reshape(-1)
        D = self._dims
        out = np.empty((flat.size, D), dtype=np.float32)
        mm = self._mm
        q8_base = self._q8_base
        sc_base = self._sc_base
        max_row = self._num_rows - 1
        for i, row_idx in enumerate(flat.tolist()):
            if row_idx < 0:
                row_idx = 0
            elif row_idx > max_row:
                row_idx = max_row
            q_off = q8_base + row_idx * D
            s_off = sc_base + row_idx * 2
            q_row = np.frombuffer(mm[q_off : q_off + D], dtype=np.int8)
            sc = float(np.frombuffer(mm[s_off : s_off + 2], dtype=np.float16)[0])
            out[i] = q_row.astype(np.float32) * sc
        return mx.array(out.reshape(*orig_shape, D)).astype(mx.bfloat16)

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None


class BW16Pack6SparseMoeBlock(nn.Module):
    """Drop-in Qwen4Exp MoE block keeping all 256 routed experts packed in BW16-Pack6 on Metal."""

    def __init__(
        self,
        gate: nn.Module,
        shared_expert: nn.Module,
        shared_expert_gate: nn.Module,
        gu_packed: Dict[str, mx.array],
        gu_meta: Tuple[int, int, int, bool, bool],
        dn_packed: Dict[str, mx.array],
        dn_meta: Tuple[int, int, int, bool, bool],
        top_k: int,
    ) -> None:
        super().__init__()
        self.gate = gate
        self.shared_expert = shared_expert
        self.shared_expert_gate = shared_expert_gate
        self.top_k = int(top_k)

        self._gu_p0 = gu_packed["p0"].view(mx.uint32)
        self._gu_p1 = gu_packed["p1"].view(mx.uint32)
        self._gu_p2 = gu_packed["p2"].view(mx.uint32)
        self._gu_scale = gu_packed["group_scale"].astype(mx.float32)
        self._gu_rptr = gu_packed["esc_row_ptr"].view(mx.uint32)
        self._gu_eoff = np.asarray(gu_packed["esc_expert_offset"], dtype=np.int64).tolist()
        self._gu_ecol = gu_packed["esc_col"].view(mx.uint16)
        self._gu_ez = gu_packed["esc_z"].astype(mx.int8)
        self._gu_E, self._gu_N, self._gu_K, self._gu_fwht, self._gu_gsr64 = gu_meta
        self._gu_dims = mx.array([self._gu_N, self._gu_K], dtype=mx.uint32)
        self._gu_rscale_dummy = mx.ones((self._gu_N,), dtype=mx.float32)

        self._dn_p0 = dn_packed["p0"].view(mx.uint32)
        self._dn_p1 = dn_packed["p1"].view(mx.uint32)
        self._dn_p2 = dn_packed["p2"].view(mx.uint32)
        self._dn_scale = dn_packed["group_scale"].astype(mx.float32)
        self._dn_rptr = dn_packed["esc_row_ptr"].view(mx.uint32)
        self._dn_eoff = np.asarray(dn_packed["esc_expert_offset"], dtype=np.int64).tolist()
        self._dn_ecol = dn_packed["esc_col"].view(mx.uint16)
        self._dn_ez = dn_packed["esc_z"].astype(mx.int8)
        self._dn_E, self._dn_N, self._dn_K, self._dn_fwht, self._dn_gsr64 = dn_meta
        self._dn_dims = mx.array([self._dn_N, self._dn_K], dtype=mx.uint32)
        self._dn_rscale_dummy = mx.ones((self._dn_N,), dtype=mx.float32)

    def _make_expert_packed(self, is_gu: bool, eid: int) -> BW16Pack6PackedMLX:
        if is_gu:
            s_e, e_e = self._gu_eoff[eid], self._gu_eoff[eid + 1]
            n_esc = e_e - s_e
            return BW16Pack6PackedMLX(
                p0=self._gu_p0[eid],
                p1=self._gu_p1[eid],
                p2=self._gu_p2[eid],
                esc_row_ptr=self._gu_rptr[eid],
                esc_col=self._gu_ecol[s_e:e_e] if n_esc > 0 else mx.zeros((1,), dtype=mx.uint16),
                esc_z=self._gu_ez[s_e:e_e] if n_esc > 0 else mx.zeros((1,), dtype=mx.int8),
                row_scale=self._gu_rscale_dummy,
                dims=self._gu_dims,
                shape=(self._gu_N, self._gu_K),
                n_escapes=n_esc,
                group_scale=self._gu_scale[eid],
                fwht64=self._gu_fwht,
            )
        s_e, e_e = self._dn_eoff[eid], self._dn_eoff[eid + 1]
        n_esc = e_e - s_e
        return BW16Pack6PackedMLX(
            p0=self._dn_p0[eid],
            p1=self._dn_p1[eid],
            p2=self._dn_p2[eid],
            esc_row_ptr=self._dn_rptr[eid],
            esc_col=self._dn_ecol[s_e:e_e] if n_esc > 0 else mx.zeros((1,), dtype=mx.uint16),
            esc_z=self._dn_ez[s_e:e_e] if n_esc > 0 else mx.zeros((1,), dtype=mx.int8),
            row_scale=self._dn_rscale_dummy,
            dims=self._dn_dims,
            shape=(self._dn_N, self._dn_K),
            n_escapes=n_esc,
            group_scale=self._dn_scale[eid],
            fwht64=self._dn_fwht,
        )

    def __call__(self, x: mx.array) -> mx.array:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        M = int(x2d.shape[0])

        gates = mx.softmax(self.gate(x2d), axis=-1, precise=True)
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        scores = scores / scores.sum(axis=-1, keepdims=True)

        inds_np = np.asarray(inds, dtype=np.int32)
        half_n = self._gu_N // 2
        y_rows: List[mx.array] = []
        for t in range(M):
            xt = x2d[t : t + 1]
            acc = mx.zeros_like(xt)
            for j in range(k):
                eid = int(inds_np[t, j])
                gu_out = metal_bw16_pack6_linear(xt, self._make_expert_packed(True, eid))
                h = nn.silu(gu_out[:, :half_n]) * gu_out[:, half_n:]
                dn_out = metal_bw16_pack6_linear(h, self._make_expert_packed(False, eid))
                acc = acc + scores[t, j] * dn_out
            y_rows.append(acc)
        y = mx.concatenate(y_rows, axis=0) if M > 1 else y_rows[0]

        shared_y = mx.sigmoid(self.shared_expert_gate(x2d)) * self.shared_expert(x2d)
        return (y + shared_y).reshape(*orig_shape)


_GLC_UNI_MAGIC = b"GLC-UNI1"


def _pack_bw16_pack6_numpy(z_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack int8 z_codes [N, K] into 2-bit planar BW16-Pack6 uint32 words + CSR escapes (matches fn_moe.metal)."""
    z = np.ascontiguousarray(z_2d, dtype=np.int8)
    N, K = int(z.shape[0]), int(z.shape[1])
    if K % 16 != 0:
        raise ValueError(f"BW16-Pack6 requires K % 16 == 0, got shape ({N}, {K})")
    esc_mask = (z < -31) | (z > 31)
    q = np.where(esc_mask, 0, z.astype(np.int32) + 32).astype(np.uint32)
    q_blk = q.reshape(N, K // 16, 16)
    shifts = (np.arange(16, dtype=np.uint32) * 2).reshape(1, 1, 16)
    p0 = np.bitwise_or.reduce((q_blk & 3) << shifts, axis=2).astype(np.uint32)
    p1 = np.bitwise_or.reduce(((q_blk >> 2) & 3) << shifts, axis=2).astype(np.uint32)
    p2 = np.bitwise_or.reduce(((q_blk >> 4) & 3) << shifts, axis=2).astype(np.uint32)

    esc_rows, esc_cols = np.nonzero(esc_mask)
    counts = np.bincount(esc_rows, minlength=N).astype(np.uint32)
    esc_row_ptr = np.zeros(N + 1, dtype=np.uint32)
    np.cumsum(counts, out=esc_row_ptr[1:])
    esc_col = esc_cols.astype(np.uint16)
    esc_z = z[esc_rows, esc_cols].astype(np.int8)
    return p0, p1, p2, esc_row_ptr, esc_col, esc_z


def _raw_bytes_to_mx(raw_bytes: bytes, dtype_name: str, shape: Tuple[int, ...]) -> mx.array:
    """Convert raw little-endian tensor bytes directly to mx.array without requiring PyTorch."""
    if dtype_name == "bfloat16":
        u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape).copy()
        return mx.array(u16).view(mx.bfloat16)
    np_map = {
        "float16": np.float16,
        "float32": np.float32,
        "float64": np.float64,
        "int8": np.int8,
        "uint8": np.uint8,
        "int16": np.int16,
        "uint16": np.uint16,
        "int32": np.int32,
        "uint32": np.uint32,
        "int64": np.int64,
        "uint64": np.uint64,
        "bool": np.bool_,
    }
    if dtype_name not in np_map:
        raise ValueError(f"Unsupported .glcu tensor dtype for MLX: {dtype_name!r}")
    arr = np.frombuffer(raw_bytes, dtype=np_map[dtype_name]).reshape(shape).copy()
    return mx.array(arr)


def _read_glcu_frame(fh: Any, ent: Dict[str, Any]) -> Tuple[int, Dict[str, Any], bytes]:
    fh.seek(int(ent["offset"]))
    chunk = fh.read(int(ent["nbytes"]))
    if len(chunk) < 14:
        raise ValueError("Truncated GLC-UNI1 frame")
    magic, ver, flags, hdr_len = struct.unpack("<8sBBI", chunk[:14])
    if magic != _GLC_UNI_MAGIC or ver != 1:
        raise ValueError(f"Invalid GLC-UNI1 header: magic={magic!r}, ver={ver}")
    hdr_bytes = chunk[14 : 14 + hdr_len]
    if flags & 2:
        hdr_bytes = zlib.decompress(hdr_bytes)
    meta = json.loads(hdr_bytes.decode("utf-8"))
    return flags, meta, chunk[14 + hdr_len :]


def _load_qwen4_facet_from_glcu(
    mdir: Path,
    lm: Any,
    cfg: Any,
    *,
    verify_sha256: bool = True,
) -> Tuple[int, int]:
    """Load unified GLC-UNI1 (.glcu) Selenite-Qwen4-35B-A3B-Facet directly into mlx_vlm LanguageModel (zero PyTorch)."""
    from georefine_runtime.pack_qwen4_facet_to_glcu import decode_bw16_huff_z_codes

    manifest = json.loads((mdir / "glc_uni_manifest.json").read_text())
    default_blob = mdir / str(manifest.get("blob_file", "model.glcu"))
    tensors_map: Dict[str, Dict[str, Any]] = manifest["tensors"]

    def _shard_path(ent: Dict[str, Any]) -> Path:
        sf = ent.get("shard_file")
        return mdir / str(sf) if sf else default_blob

    dense_weights: Dict[str, mx.array] = {}
    moe_gu: Dict[int, Tuple[Dict[str, mx.array], Tuple[int, int, int, bool, bool]]] = {}
    moe_dn: Dict[int, Tuple[Dict[str, mx.array], Tuple[int, int, int, bool, bool]]] = {}

    open_files: Dict[Path, Any] = {}
    try:
        for tname, ent in tensors_map.items():
            if tname.startswith("model.visual.") or tname.startswith("mtp."):
                continue
            kind = str(ent.get("kind", "torch_tensor"))
            sp = _shard_path(ent)

            if kind == "mmap_q8_ple":
                V, D = int(ent["shape"][0]), int(ent["shape"][1])
                q8_off = int(ent["q8_file_offset"])
                sc_off = int(ent["scale_file_offset"])
                for layer_idx, layer in enumerate(lm.model.layers):
                    if hasattr(layer, "ple"):
                        layer.ple.ple_embedding.ngram_embedding = MmapQ8PLEEmbedding(
                            sp, tname, V, D, q8_offset=q8_off, scale_offset=sc_off
                        )
                        print(
                            f"  [mmap Q8 PLE .glcu] layer {layer_idx}: {V:,}x{D} mapped off-RAM from {sp.name} (0.0 GiB RAM)",
                            flush=True,
                        )
                continue

            fh = open_files.get(sp)
            if fh is None:
                fh = sp.open("rb")
                open_files[sp] = fh
            flags, meta, body = _read_glcu_frame(fh, ent)

            if kind == "bw16_pack6_moe":
                pos = 0
                sec_map: Dict[str, Tuple[Dict[str, Any], bytes]] = {}
                for sec in meta["sections"]:
                    nb = int(sec["nbytes"])
                    sec_map[sec["name"]] = (sec, body[pos : pos + nb])
                    pos += nb
                shape = [int(d) for d in meta["shape"]]
                E, N, K = shape[0], shape[1], shape[2]
                z_coder = str(meta.get("z_coder", "bw16_huff"))
                if z_coder == "bw16_huff":
                    hs = np.frombuffer(sec_map["huff_stream"][1], dtype=np.uint8)
                    go_sec, go_b = sec_map["grp_bit_off_z"]
                    go = np.frombuffer(zlib.decompress(go_b), dtype=np.uint32).reshape(go_sec["shape"])
                    hl = np.frombuffer(sec_map["huff_lut"][1], dtype=np.uint16)
                    z_all = decode_bw16_huff_z_codes(hs, go, hl, E * N, K).reshape(E, N, K)
                elif z_coder == "zlib":
                    z_all = np.frombuffer(zlib.decompress(sec_map["z_codes_z"][1]), dtype=np.int8).reshape(E, N, K)
                else:
                    raise ValueError(f"Unsupported bw16_pack6 z_coder={z_coder!r}")

                gs_np: Optional[np.ndarray] = None
                if "group_scale_z" in sec_map:
                    gs_sec, gs_b = sec_map["group_scale_z"]
                    gs_np = np.frombuffer(zlib.decompress(gs_b), dtype=np.float16).reshape(gs_sec["shape"]).copy()
                rs_np: Optional[np.ndarray] = None
                if "row_scale" in sec_map:
                    rs_sec, rs_b = sec_map["row_scale"]
                    rs_np = np.frombuffer(rs_b, dtype=np.float32).reshape(rs_sec["shape"]).copy()
                cid_np: Optional[np.ndarray] = None
                if "cid_z" in sec_map:
                    cid_sec, cid_b = sec_map["cid_z"]
                    cid_np = np.frombuffer(zlib.decompress(cid_b), dtype=np.uint8).reshape(cid_sec["shape"]).copy()
                meta_arr = np.asarray(meta["meta"], dtype=np.int64)

                if verify_sha256:
                    expected_sha = meta.get("source_sha256") or ent.get("source_sha256")
                    if expected_sha:
                        h = hashlib.sha256()
                        h.update(np.ascontiguousarray(z_all, dtype=np.int8).tobytes())
                        if gs_np is not None:
                            h.update(gs_np.tobytes())
                        if rs_np is not None:
                            h.update(rs_np.tobytes())
                        if cid_np is not None:
                            h.update(cid_np.tobytes())
                        h.update(meta_arr.tobytes())
                        if h.hexdigest() != expected_sha:
                            raise ValueError(f"SHA-256 mismatch on {tname!r}")

                p0s, p1s, p2s, rptrs, ecols, ezs = [], [], [], [], [], []
                eoff = [0]
                for e in range(E):
                    p0_e, p1_e, p2_e, rptr_e, ecol_e, ez_e = _pack_bw16_pack6_numpy(z_all[e])
                    p0s.append(p0_e)
                    p1s.append(p1_e)
                    p2s.append(p2_e)
                    rptrs.append(rptr_e)
                    n_esc = int(rptr_e[-1])
                    if n_esc > 0:
                        ecols.append(ecol_e)
                        ezs.append(ez_e)
                    eoff.append(eoff[-1] + n_esc)

                packed = {
                    "p0": mx.array(np.stack(p0s, axis=0)),
                    "p1": mx.array(np.stack(p1s, axis=0)),
                    "p2": mx.array(np.stack(p2s, axis=0)),
                    "group_scale": mx.array(gs_np if gs_np is not None else np.ones((E, N, K // 64), dtype=np.float16)),
                    "esc_row_ptr": mx.array(np.stack(rptrs, axis=0)),
                    "esc_expert_offset": mx.array(np.asarray(eoff, dtype=np.int64)),
                    "esc_col": mx.array(np.concatenate(ecols, axis=0) if ecols else np.zeros(1, dtype=np.uint16)),
                    "esc_z": mx.array(np.concatenate(ezs, axis=0) if ezs else np.zeros(1, dtype=np.int8)),
                }
                for v in packed.values():
                    mx.eval(v)
                meta_tuple = (
                    int(meta_arr[0]),
                    int(meta_arr[1]),
                    int(meta_arr[2]),
                    bool(meta_arr[3]) if meta_arr.size > 3 else False,
                    bool(meta_arr[4]) if meta_arr.size > 4 else True,
                )
                lidx = int(tname.split("layers.")[1].split(".")[0])
                if ".mlp.experts.gate_up_proj" in tname:
                    moe_gu[lidx] = (packed, meta_tuple)
                elif ".mlp.experts.down_proj" in tname:
                    moe_dn[lidx] = (packed, meta_tuple)
            elif kind == "torch_tensor":
                dtype_name = str(ent.get("dtype", "bfloat16"))
                shape = tuple(int(d) for d in ent["shape"])
                if not ((flags & 1) or "planes" not in meta):
                    raise ValueError(f"Plane-split torch_tensor {tname!r} requires raw/zlib framing in MLX loader")
                raw_bytes = zlib.decompress(body) if (flags & 4) else body
                if verify_sha256:
                    expected_sha = meta.get("source_sha256") or ent.get("source_sha256")
                    if expected_sha and hashlib.sha256(raw_bytes).hexdigest() != expected_sha:
                        raise ValueError(f"SHA-256 mismatch on {tname!r}")
                w_mx = _raw_bytes_to_mx(raw_bytes, dtype_name, shape)
                lm_key = tname[len("model.language_model.") :] if tname.startswith("model.language_model.") else tname
                if not lm_key.startswith("lm_head."):
                    lm_key = "model." + lm_key
                if "conv1d.weight" in lm_key and w_mx.ndim == 3 and w_mx.shape[-1] != 1:
                    w_mx = w_mx.moveaxis(2, 1)
                mx.eval(w_mx)
                dense_weights[lm_key] = w_mx
    finally:
        for fh in open_files.values():
            fh.close()

    lm.load_weights(list(dense_weights.items()), strict=False)
    for lidx in sorted(moe_gu.keys()):
        gu_d, gu_meta = moe_gu[lidx]
        dn_d, dn_meta = moe_dn[lidx]
        old_mlp = lm.model.layers[lidx].mlp
        lm.model.layers[lidx].mlp = BW16Pack6SparseMoeBlock(
            gate=old_mlp.gate,
            shared_expert=old_mlp.shared_expert,
            shared_expert_gate=old_mlp.shared_expert_gate,
            gu_packed=gu_d,
            gu_meta=gu_meta,
            dn_packed=dn_d,
            dn_meta=dn_meta,
            top_k=cfg.text_config.num_experts_per_tok,
        )
    return len(dense_weights), len(moe_gu)


def load_qwen4_facet_bw16_language_model(model_dir: str | Path):
    """Load Selenite-Qwen4-35B-A3B-Facet (unified `.glcu` OR `safetensors + mmap PLE`) into mlx_vlm LanguageModel."""
    from mlx_vlm.models.qwen4_exp.config import ModelConfig
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    t0 = time.perf_counter()
    mdir = Path(model_dir)
    cfg_dict = json.loads((mdir / "config.json").read_text())
    cfg = ModelConfig.from_dict(cfg_dict)
    lm = LanguageModel(cfg.text_config, cfg)

    if (mdir / "glc_uni_manifest.json").exists():
        n_dense, n_moe = _load_qwen4_facet_from_glcu(mdir, lm, cfg)
        mx.eval(lm.parameters())
        print(
            f"  [READY .glcu] {n_dense} protected tensors + {n_moe} BW16-Pack6 MoE layers "
            f"loaded in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        return lm, cfg

    index = json.loads((mdir / "model.safetensors.index.json").read_text())
    weight_map: Dict[str, str] = index["weight_map"]
    ple_manifest = json.loads((mdir / "fn_ple_store" / "ple_manifest.json").read_text())

    # 1. Replace PLE N-gram embedding with zero-RAM MmapQ8PLEEmbedding
    for entry in ple_manifest:
        tname = entry["tensor"]
        V, D = int(entry["shape"][0]), int(entry["shape"][1])
        ple_path = mdir / "fn_ple_store" / entry["file"]
        for layer_idx, layer in enumerate(lm.model.layers):
            if hasattr(layer, "ple"):
                layer.ple.ple_embedding.ngram_embedding = MmapQ8PLEEmbedding(ple_path, tname, V, D)
                print(
                    f"  [mmap Q8 PLE] layer {layer_idx}: {V:,}x{D} mapped off-RAM from {ple_path.name} (0.0 GiB RAM)",
                    flush=True,
                )

    # 2. Group shard keys and load each shard ONCE via native mx.load
    suffixes = (".p0", ".p1", ".p2", ".group_scale", ".row_scale", ".esc_row_ptr", ".esc_expert_offset", ".esc_col", ".esc_z", ".meta")
    by_shard: Dict[str, List[str]] = {}
    for k, sfn in weight_map.items():
        if k.startswith("model.visual.") or k.startswith("mtp."):
            continue
        by_shard.setdefault(sfn, []).append(k)

    dense_weights: Dict[str, mx.array] = {}
    moe_gu: Dict[int, Dict[str, mx.array]] = {}
    moe_dn: Dict[int, Dict[str, mx.array]] = {}

    for sfn, keys in sorted(by_shard.items()):
        shard_dict = mx.load(str(mdir / sfn))
        for k in keys:
            matched_suf: Optional[str] = None
            for suf in suffixes:
                if k.endswith(suf):
                    matched_suf = suf[1:]
                    break
            if matched_suf is not None:
                base = k[: -(len(matched_suf) + 1)]
                if ".mlp.experts.gate_up_proj" in base:
                    lidx = int(base.split("layers.")[1].split(".")[0])
                    arr = shard_dict[k]
                    mx.eval(arr)
                    moe_gu.setdefault(lidx, {})[matched_suf] = arr
                elif ".mlp.experts.down_proj" in base:
                    lidx = int(base.split("layers.")[1].split(".")[0])
                    arr = shard_dict[k]
                    mx.eval(arr)
                    moe_dn.setdefault(lidx, {})[matched_suf] = arr
            else:
                w_mx = shard_dict[k]
                lm_key = k[len("model.language_model.") :] if k.startswith("model.language_model.") else k
                if not lm_key.startswith("lm_head."):
                    lm_key = "model." + lm_key
                if "conv1d.weight" in lm_key and w_mx.ndim == 3 and w_mx.shape[-1] != 1:
                    w_mx = w_mx.moveaxis(2, 1)
                mx.eval(w_mx)
                dense_weights[lm_key] = w_mx

    lm.load_weights(list(dense_weights.items()), strict=False)

    # 3. Swap all 40 MoE blocks with packed BW16Pack6SparseMoeBlock
    for lidx in sorted(moe_gu.keys()):
        gu_d = moe_gu[lidx]
        dn_d = moe_dn[lidx]
        gu_m = [int(x) for x in np.asarray(gu_d["meta"]).tolist()]
        dn_m = [int(x) for x in np.asarray(dn_d["meta"]).tolist()]
        old_mlp = lm.model.layers[lidx].mlp
        lm.model.layers[lidx].mlp = BW16Pack6SparseMoeBlock(
            gate=old_mlp.gate,
            shared_expert=old_mlp.shared_expert,
            shared_expert_gate=old_mlp.shared_expert_gate,
            gu_packed=gu_d,
            gu_meta=(gu_m[0], gu_m[1], gu_m[2], bool(gu_m[3]), bool(gu_m[4])),
            dn_packed=dn_d,
            dn_meta=(dn_m[0], dn_m[1], dn_m[2], bool(dn_m[3]), bool(dn_m[4])),
            top_k=cfg.text_config.num_experts_per_tok,
        )

    mx.eval(lm.parameters())
    print(
        f"  [READY] {len(dense_weights)} protected tensors + {len(moe_gu)} BW16-Pack6 MoE layers "
        f"loaded in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return lm, cfg
