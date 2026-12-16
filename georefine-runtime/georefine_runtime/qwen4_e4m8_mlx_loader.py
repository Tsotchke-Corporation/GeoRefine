"""Bit-exact E4M8 + mmap-PLE MLX loader for Selenite-Qwen4-35B-A3B-Clear on Apple Silicon.

Loads an E4M8-packed Qwen4-35B-A3B checkpoint (created by convert_qwen4_clear_bctx_to_e4m8.py)
into mlx_vlm's Qwen4Exp LanguageModel with:
  1. E4M8LinearMLX on every E4M8-packed 2D projection (lm_head, GDN, QSA, shared_expert, HC)
  2. E4M8MoE9MLX 2-launch fused Metal kernel on all 40 routed MoE layers
  3. MmapShardedEmbedding on the 128 PLE N-gram shards (0 MB GPU RAM via raw OS mmap!)
"""
from __future__ import annotations

import json
import mmap
import struct
import time
from bisect import bisect_right
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from georefine_runtime.metal_e4m8_clear import (
    E4M8LinearMLX,
    E4M8MoE9MLX,
    _get_linear_kernel,
    _get_moe_kernels,
)


def _parse_safetensors_header(fpath: str) -> Tuple[int, Dict[str, dict]]:
    with open(fpath, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + hdr_len, hdr


class MmapShardedEmbedding(nn.Module):
    """Zero-GPU-RAM OS-mmap-backed PLE N-gram ShardedEmbedding.

    Reads only the ~4 KB of BF16 rows needed per decode token directly from OS page-cached
    safetensors files on Atlas's NVMe SSD, saving ~40.9 GB of Unified Memory.
    """

    def __init__(
        self,
        shard_offsets: Tuple[int, ...],
        dims: int,
        shard_specs: List[Tuple[str, str]],
    ) -> None:
        super().__init__()
        self._shard_offsets = shard_offsets
        self._dims = dims
        self._row_bytes = dims * 2  # bfloat16 = 2 bytes/elem
        self._files: Dict[str, Any] = {}
        self._mmaps: Dict[str, mmap.mmap] = {}
        self._headers: Dict[str, Tuple[int, Dict[str, dict]]] = {}
        self._entries: List[Tuple[mmap.mmap, int]] = []  # (mm, base_byte_offset)

        for fpath, tkey in shard_specs:
            if fpath not in self._mmaps:
                fh = open(fpath, "rb")
                self._files[fpath] = fh
                self._mmaps[fpath] = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                self._headers[fpath] = _parse_safetensors_header(fpath)
            data_start, hdr = self._headers[fpath]
            byte_off = data_start + int(hdr[tkey]["data_offsets"][0])
            self._entries.append((self._mmaps[fpath], byte_off))

    def __call__(self, indices: mx.array) -> mx.array:
        idx_np = np.asarray(indices, dtype=np.int64)
        orig_shape = idx_np.shape
        flat = idx_np.reshape(-1)
        out = np.empty((flat.size, self._dims), dtype=np.uint16)
        offsets = self._shard_offsets
        n_shards = len(self._entries)
        rb = self._row_bytes
        for i, gidx in enumerate(flat.tolist()):
            s_idx = bisect_right(offsets, gidx) - 1
            if s_idx < 0:
                s_idx = 0
            elif s_idx >= n_shards:
                s_idx = n_shards - 1
            local = gidx - offsets[s_idx]
            mm, base_off = self._entries[s_idx]
            pos = base_off + local * rb
            out[i] = np.frombuffer(mm[pos : pos + rb], dtype=np.uint16)
        return mx.array(out.reshape(*orig_shape, self._dims)).view(mx.bfloat16)


class E4M8LinearDirectMLX(nn.Module):
    """E4M8LinearMLX constructed directly from already-loaded MLX arrays (zero numpy copy)."""

    def __init__(
        self,
        packed: mx.array,
        lut: mx.array,
        row_ptr: mx.array,
        esc_col: mx.array,
        esc_val: mx.array,
        shape: Tuple[int, int],
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = shape
        self._packed = packed.view(mx.uint32)
        self._lut = lut.view(mx.uint32)
        self._row_ptr = row_ptr.view(mx.uint32)
        self._esc_col = esc_col.view(mx.uint16)
        self._esc_val = esc_val.view(mx.uint16)
        self._dims = mx.array([self.out_features, self.in_features], dtype=mx.uint32)
        self.bias = None

    @property
    def packed(self): return self._packed
    @property
    def lut(self): return self._lut
    @property
    def row_ptr(self): return self._row_ptr
    @property
    def esc_col(self): return self._esc_col
    @property
    def esc_val(self): return self._esc_val
    @property
    def dims(self): return self._dims

    def __call__(self, x: mx.array) -> mx.array:
        return E4M8LinearMLX.__call__(self, x)

    def decode_bf16(self) -> mx.array:
        return E4M8LinearMLX.decode_bf16(self)


class E4M8MoE9DirectMLX:
    """E4M8MoE9MLX constructed directly from already-loaded MLX arrays (zero numpy copy)."""

    def __init__(
        self,
        gu_packed: mx.array, gu_lut: mx.array, gu_rptr: mx.array, gu_ecol: mx.array, gu_eval: mx.array,
        gu_shape: Tuple[int, int, int],
        dn_packed: mx.array, dn_lut: mx.array, dn_rptr: mx.array, dn_ecol: mx.array, dn_eval: mx.array,
        dn_shape: Tuple[int, int, int],
    ) -> None:
        E_gu, N_gu, K_gu = gu_shape
        E_dn, N_dn, K_dn = dn_shape
        self.num_experts = E_gu
        self.hidden_size = K_gu
        self.intermediate_size = K_dn

        self.gu_packed = gu_packed.view(mx.uint32)
        self.gu_lut = gu_lut.view(mx.uint32)
        self.gu_rptr = gu_rptr.view(mx.uint32)
        self.gu_ecol = gu_ecol.view(mx.uint16)
        self.gu_eval = gu_eval.view(mx.uint16)
        self.gu_dims = mx.array([self.intermediate_size, self.hidden_size], dtype=mx.uint32)

        self.dn_packed = dn_packed.view(mx.uint32)
        self.dn_lut = dn_lut.view(mx.uint32)
        self.dn_rptr = dn_rptr.view(mx.uint32)
        self.dn_ecol = dn_ecol.view(mx.uint16)
        self.dn_eval = dn_eval.view(mx.uint16)

    def __call__(self, x: mx.array, expert_ids: mx.array, router_weights: mx.array) -> mx.array:
        return E4M8MoE9MLX.__call__(self, x, expert_ids, router_weights)


class E4M8SparseMoeBlock(nn.Module):
    """Drop-in replacement for Qwen4ExpProvidedMoeBlock using 2-launch Fused E4M8 MoE."""

    def __init__(
        self,
        gate: nn.Module,
        shared_expert: nn.Module,
        shared_expert_gate: nn.Module,
        e4m8_moe: E4M8MoE9DirectMLX,
        top_k: int,
    ) -> None:
        super().__init__()
        self.gate = gate
        self.shared_expert = shared_expert
        self.shared_expert_gate = shared_expert_gate
        self._e4m8_moe = e4m8_moe
        self.top_k = top_k

    def __call__(self, x: mx.array) -> mx.array:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        M = int(x2d.shape[0])

        gates = self.gate(x2d)
        gates = mx.softmax(gates, axis=-1, precise=True)
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        scores = scores / scores.sum(axis=-1, keepdims=True)

        if M == 1:
            y = self._e4m8_moe(x2d, inds[0].astype(mx.uint32), scores[0].astype(mx.bfloat16))
        else:
            ys = [
                self._e4m8_moe(x2d[t : t + 1], inds[t].astype(mx.uint32), scores[t].astype(mx.bfloat16))
                for t in range(M)
            ]
            y = mx.concatenate(ys, axis=0)

        shared_y = self.shared_expert(x2d)
        shared_y = mx.sigmoid(self.shared_expert_gate(x2d)) * shared_y
        return (y + shared_y).reshape(*orig_shape)


def _set_module_by_path(root: Any, dotted_path: str, new_module: Any) -> None:
    parts = dotted_path.split(".")
    cur = root
    for part in parts[:-1]:
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    last = parts[-1]
    if last.isdigit():
        cur[int(last)] = new_module
    else:
        setattr(cur, last, new_module)


def load_qwen4_e4m8_language_model(model_dir: str | Path):
    """Load Selenite-Qwen4-35B-A3B-Clear (E4M8 + mmap PLE) into mlx_vlm Qwen4Exp LanguageModel."""
    from mlx_vlm.models.qwen4_exp.config import ModelConfig
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    t0 = time.perf_counter()
    mdir = Path(model_dir)
    cfg_dict = json.loads((mdir / "config.json").read_text())
    cfg = ModelConfig.from_dict(cfg_dict)
    manifest = json.loads((mdir / "e4m8_manifest.json").read_text())
    tensors_meta: Dict[str, dict] = manifest["tensors"]

    lm = LanguageModel(cfg.text_config, cfg)

    # 1. Replace PLE ShardedEmbedding with zero-GPU-RAM OS-mmap MmapShardedEmbedding
    for layer_idx, layer in enumerate(lm.model.layers):
        if hasattr(layer, "ple"):
            se = layer.ple.ple_embedding.ngram_embedding
            n_shards = len(se.shards)
            specs: List[Tuple[str, str]] = []
            for s_idx in range(n_shards):
                tname = f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shard_{s_idx}.weight"
                sname = tensors_meta[tname]["shard"]
                specs.append((str(mdir / sname), tname))
            layer.ple.ple_embedding.ngram_embedding = MmapShardedEmbedding(
                se.shard_offsets, se.dims, specs
            )
            print(f"  [mmap PLE] layer {layer_idx}: {n_shards} shards mapped off-GPU (~40.9 GB saved)", flush=True)

    # 2. Group non-PLE, non-visual, non-mtp tensors by shard and load each shard ONCE via native mx.load
    by_shard: Dict[str, List[Tuple[str, dict]]] = {}
    for tname, meta in tensors_meta.items():
        if tname.startswith("model.visual.") or tname.startswith("mtp."):
            continue
        if ".ngram_embedding.shard_" in tname:
            continue
        by_shard.setdefault(meta["shard"], []).append((tname, meta))

    dense_weights: Dict[str, mx.array] = {}
    e4m8_linears_count = 0
    e4m8_moe_gu: Dict[int, Tuple[Tuple[mx.array, ...], Tuple[int, int, int]]] = {}
    e4m8_moe_dn: Dict[int, Tuple[Tuple[mx.array, ...], Tuple[int, int, int]]] = {}

    for sname, items in sorted(by_shard.items()):
        shard_dict = mx.load(str(mdir / sname))
        for tname, meta in items:
            if meta["format"] == "e4m8_u2_soa":
                arrs = (
                    shard_dict[f"{tname}.__e4m8_packed"],
                    shard_dict[f"{tname}.__e4m8_lut"],
                    shard_dict[f"{tname}.__e4m8_row_ptr"],
                    shard_dict[f"{tname}.__e4m8_esc_col"],
                    shard_dict[f"{tname}.__e4m8_esc_val"],
                )
                if ".mlp.experts.gate_up_proj" in tname:
                    lidx = int(tname.split("layers.")[1].split(".")[0])
                    e4m8_moe_gu[lidx] = (arrs, tuple(meta["shape"]))
                elif ".mlp.experts.down_proj" in tname:
                    lidx = int(tname.split("layers.")[1].split(".")[0])
                    e4m8_moe_dn[lidx] = (arrs, tuple(meta["shape"]))
                else:
                    mod = E4M8LinearDirectMLX(*arrs, shape=tuple(meta["shape"]))
                    lm_key = tname[len("model.language_model."):] if tname.startswith("model.language_model.") else tname
                    if not lm_key.startswith("lm_head."):
                        lm_key = "model." + lm_key
                    mod_path = lm_key[:-len(".weight")] if lm_key.endswith(".weight") else lm_key
                    _set_module_by_path(lm, mod_path, mod)
                    e4m8_linears_count += 1
                mx.eval(*arrs)
            else:
                w_mx = shard_dict[tname]
                lm_key = tname[len("model.language_model."):] if tname.startswith("model.language_model.") else tname
                if not lm_key.startswith("lm_head."):
                    lm_key = "model." + lm_key
                if "conv1d.weight" in lm_key and w_mx.ndim == 3 and w_mx.shape[-1] != 1:
                    w_mx = w_mx.moveaxis(2, 1)
                mx.eval(w_mx)
                dense_weights[lm_key] = w_mx

    lm.load_weights(list(dense_weights.items()), strict=False)

    # 3. Swap all 40 MoE blocks with E4M8SparseMoeBlock (2-launch fused Metal MoE)
    e4m8_arrays: List[mx.array] = []
    for lidx in sorted(e4m8_moe_gu.keys()):
        gu_arrs, gu_shape = e4m8_moe_gu[lidx]
        dn_arrs, dn_shape = e4m8_moe_dn[lidx]
        e4_moe = E4M8MoE9DirectMLX(*gu_arrs, gu_shape, *dn_arrs, dn_shape)
        e4m8_arrays.extend([
            e4_moe.gu_packed, e4_moe.gu_lut, e4_moe.gu_rptr, e4_moe.gu_ecol, e4_moe.gu_eval, e4_moe.gu_dims,
            e4_moe.dn_packed, e4_moe.dn_lut, e4_moe.dn_rptr, e4_moe.dn_ecol, e4_moe.dn_eval,
        ])
        old_mlp = lm.model.layers[lidx].mlp
        lm.model.layers[lidx].mlp = E4M8SparseMoeBlock(
            gate=old_mlp.gate,
            shared_expert=old_mlp.shared_expert,
            shared_expert_gate=old_mlp.shared_expert_gate,
            e4m8_moe=e4_moe,
            top_k=cfg.text_config.num_experts_per_tok,
        )

    # Materialize remaining small parameters/dims (all large shard weights already evaluated per-shard)
    mx.eval(lm.parameters())
    print(
        f"  [READY] {len(dense_weights)} dense + {e4m8_linears_count} E4M8 linears + "
        f"{len(e4m8_moe_gu)} E4M8 MoE9 layers loaded in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return lm, cfg
