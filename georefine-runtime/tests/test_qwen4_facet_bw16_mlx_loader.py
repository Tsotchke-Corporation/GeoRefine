"""Unit tests for experiments/georefine/qwen4_facet_bw16_mlx_loader.py."""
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

from georefine_runtime.qwen4_facet_bw16_mlx_loader import MmapQ8PLEEmbedding
def pack_ple_q8_row(w: torch.Tensor):
    V, D = int(w.shape[0]), int(w.shape[1])
    wf = w.float()
    sc16 = (wf.abs().amax(dim=1).clamp_min(1e-8) / 127.0).to(torch.float16)
    sc32 = sc16.float()
    q = torch.round(wf / sc32.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    deq = (q.float() * sc32.unsqueeze(-1)).to(torch.bfloat16)
    return {"q8": q, "scale": sc16, "meta": torch.tensor([V, D], dtype=torch.int64)}, deq


def test_mmap_q8_ple_embedding_exact_match(tmp_path: Path):
    torch.manual_seed(42)
    w = torch.randn(32, 64, dtype=torch.bfloat16) * 0.25
    packed, deq_bf16 = pack_ple_q8_row(w)
    tname = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    p = tmp_path / "ple_q8.safetensors"
    save_file({f"{tname}.{k}": v for k, v in packed.items()}, str(p))

    emb = MmapQ8PLEEmbedding(p, tname, 32, 64)
    try:
        idx = mlx.array([[0, 7, 31]], dtype=mlx.int32)
        out = emb(idx)
        mlx.eval(out)
        assert out.shape == (1, 3, 64)
        assert out.dtype == mlx.bfloat16
        out_f = np.array(out.astype(mlx.float32))
        exp_f = torch.stack([deq_bf16[0], deq_bf16[7], deq_bf16[31]], dim=0).unsqueeze(0).float().numpy()
        assert np.allclose(out_f, exp_f, atol=1e-3, rtol=1e-2)
    finally:
        emb.close()
