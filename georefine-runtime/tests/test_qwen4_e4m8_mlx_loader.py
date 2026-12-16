"""Unit tests for experiments/georefine/qwen4_e4m8_mlx_loader.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

mlx = pytest.importorskip("mlx.core")

from georefine_runtime.metal_e4m8_clear import pack_e4m8_linear
from georefine_runtime.qwen4_e4m8_mlx_loader import (
    E4M8LinearDirectMLX,
    MmapShardedEmbedding,
)


def test_mmap_sharded_embedding_bit_exact_bf16(tmp_path: Path):
    torch.manual_seed(11)
    s0 = torch.randn(8, 16, dtype=torch.bfloat16)
    s1 = torch.randn(6, 16, dtype=torch.bfloat16)
    p0 = tmp_path / "shard0.safetensors"
    p1 = tmp_path / "shard1.safetensors"
    save_file({"ple.shard_0": s0}, str(p0))
    save_file({"ple.shard_1": s1}, str(p1))

    emb = MmapShardedEmbedding(
        shard_offsets=(0, 8),
        dims=16,
        shard_specs=[(str(p0), "ple.shard_0"), (str(p1), "ple.shard_1")],
    )
    idx = mlx.array([[0, 7, 8, 13]], dtype=mlx.int32)
    out = emb(idx)
    mlx.eval(out)
    assert out.shape == (1, 4, 16)
    assert out.dtype == mlx.bfloat16

    expected = torch.stack([s0[0], s0[7], s1[0], s1[5]], dim=0).unsqueeze(0)
    out_u16 = np.array(out.view(mlx.uint16))
    exp_u16 = expected.view(torch.uint16).numpy()
    assert np.array_equal(out_u16, exp_u16)


def test_e4m8_linear_direct_mlx_bit_exact_decode():
    torch.manual_seed(19)
    w_bf16 = torch.randn(32, 256, dtype=torch.bfloat16)
    w_u16 = w_bf16.view(torch.uint16).numpy()
    packed = pack_e4m8_linear(w_u16)

    layer = E4M8LinearDirectMLX(
        packed=mlx.array(packed.packed),
        lut=mlx.array(packed.lut),
        row_ptr=mlx.array(packed.row_ptr),
        esc_col=mlx.array(packed.esc_col),
        esc_val=mlx.array(packed.esc_val),
        shape=(32, 256),
    )
    dec = layer.decode_bf16()
    mlx.eval(dec)
    assert np.array_equal(np.array(dec.view(mlx.uint16)), w_u16)
