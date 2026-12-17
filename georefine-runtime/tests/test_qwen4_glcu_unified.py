"""Unit tests for unified GLC-UNI1 (`.glcu`) Qwen4-35B-A3B Facet packing & zero-GPU-RAM mmap PLE loading."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from georefine_runtime import (  # noqa: E402
    FacetBW16Linear,
    FacetBW16MoE,
    MmapQ8PLEEmbeddingTorch,
    detect_facet_repo_format,
    estimate_qwen4_35b_glcu_disk_bytes,
    load_facet_model,
    pack_bw16_pack6_torch,
    pack_qwen4_facet_to_glcu,
)
from georefine_runtime.pack_qwen4_facet_to_glcu import (  # noqa: E402
    PAGE_SIZE,
    decode_bw16_huff_z_codes,
    decode_bw16_huff_z_codes_py,
    encode_bw16_huff_z_codes,
)
from georefine_runtime.vllm_facet_bw16_plugin import (  # noqa: E402
    GLCUniArchiveReader,
    load_glc_uni_core_lib,
    pack_bw16_huff_gsr64,
)


def _pack_ple_q8_row(w: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    V, D = int(w.shape[0]), int(w.shape[1])
    wf = w.float()
    sc16 = (wf.abs().amax(dim=1).clamp_min(1e-8) / 127.0).to(torch.float16)
    sc32 = sc16.float()
    q = torch.round(wf / sc32.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    deq = (q.float() * sc32.unsqueeze(-1)).to(torch.bfloat16)
    return {"q8": q, "scale": sc16, "meta": torch.tensor([V, D], dtype=torch.int64)}, deq


def _pack_moe_experts(z_all: np.ndarray, scales_all: np.ndarray, *, fwht64: bool = True) -> dict[str, torch.Tensor]:
    E, N, K = z_all.shape
    p0s, p1s, p2s, rptrs = [], [], [], []
    ecols, ezs = [], []
    eoff = [0]
    for e in range(E):
        d = pack_bw16_pack6_torch(z_all[e], scales_all[e], fwht64=fwht64)
        p0s.append(d["p0"])
        p1s.append(d["p1"])
        p2s.append(d["p2"])
        rptrs.append(d["esc_row_ptr"])
        n_esc = int(d["esc_row_ptr"][-1].item())
        if n_esc > 0:
            ecols.append(d["esc_col"][:n_esc])
            ezs.append(d["esc_z"][:n_esc])
        eoff.append(eoff[-1] + n_esc)
    return {
        "p0": torch.stack(p0s, dim=0),
        "p1": torch.stack(p1s, dim=0),
        "p2": torch.stack(p2s, dim=0),
        "group_scale": torch.from_numpy(np.ascontiguousarray(scales_all, dtype=np.float16)),
        "esc_row_ptr": torch.stack(rptrs, dim=0),
        "esc_expert_offset": torch.tensor(eoff, dtype=torch.int64),
        "esc_col": torch.cat(ecols, dim=0) if ecols else torch.zeros(1, dtype=torch.int16),
        "esc_z": torch.cat(ezs, dim=0) if ezs else torch.zeros(1, dtype=torch.int8),
        "meta": torch.tensor([E, N, K, int(fwht64), 1], dtype=torch.int64),
    }


def _build_full_synthetic_qwen4_src(
    src_dir: Path,
    *,
    vocab_size: int = 256,
    hidden_size: int = 128,
    inter_size: int = 64,
    num_experts: int = 4,
    top_k: int = 2,
    ple_rows: int = 32,
) -> dict[str, Any]:
    src_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(35)
    rng = np.random.default_rng(35)

    embed_w = (torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16) * 0.02).contiguous()
    lm_head_w = (torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16) * 0.02).contiguous()
    gate_w = (torch.randn(num_experts, hidden_size, dtype=torch.bfloat16) * 0.05).contiguous()
    shared_w = (torch.randn(hidden_size, hidden_size, dtype=torch.bfloat16) * 0.02).contiguous()
    shared_gate_w = (torch.randn(1, hidden_size, dtype=torch.bfloat16) * 0.02).contiguous()
    ple_offsets = torch.tensor([17, 53, 131, 997], dtype=torch.int64)
    rope_inv_freq = torch.linspace(1e-4, 1.0, 32, dtype=torch.float32)
    vision_w = (torch.randn(16, 16, dtype=torch.bfloat16) * 0.03).contiguous()
    mtp_norm_w = (torch.randn(hidden_size, dtype=torch.bfloat16) * 0.5).contiguous()
    mtp_proj_w = (torch.randn(hidden_size, hidden_size, dtype=torch.bfloat16) * 0.02).contiguous()

    z_gu = rng.integers(-12, 13, size=(num_experts, 2 * inter_size, hidden_size), dtype=np.int8)
    z_gu[0, 1, 7] = 44
    z_gu[num_experts - 1, 5, 63] = -58
    sc_gu = rng.uniform(0.002, 0.02, size=(num_experts, 2 * inter_size, hidden_size // 64)).astype(np.float16)

    z_dn = rng.integers(-12, 13, size=(num_experts, hidden_size, inter_size), dtype=np.int8)
    z_dn[1, 9, 12] = 61
    sc_dn = rng.uniform(0.002, 0.02, size=(num_experts, hidden_size, inter_size // 64)).astype(np.float16)

    # Standalone 2D dense BW16-Pack6 linear (e.g. self_attn.o_proj) with CSR escapes + cid
    z_oproj = rng.integers(-14, 15, size=(hidden_size, hidden_size), dtype=np.int8)
    z_oproj[2, 11] = 53
    z_oproj[15, 77] = -47
    sc_oproj = rng.uniform(0.002, 0.02, size=(hidden_size, hidden_size // 64)).astype(np.float16)
    cid_oproj = rng.integers(0, 32, size=(hidden_size, hidden_size // 16), dtype=np.uint8)
    oproj_packed = pack_bw16_pack6_torch(z_oproj, sc_oproj, cid=cid_oproj, fwht64=True)

    gu_packed = _pack_moe_experts(z_gu, sc_gu, fwht64=True)
    dn_packed = _pack_moe_experts(z_dn, sc_dn, fwht64=True)

    tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": embed_w,
        "lm_head.weight": lm_head_w,
        "model.language_model.layers.0.mlp.gate.weight": gate_w,
        "model.language_model.layers.0.mlp.shared_expert.weight": shared_w,
        "model.language_model.layers.0.mlp.shared_expert_gate.weight": shared_gate_w,
        "model.language_model.layers.0.ple.ple_embedding.hash_offsets": ple_offsets,
        "model.language_model.rotary_emb.inv_freq": rope_inv_freq,
        "model.visual.patch_embed.weight": vision_w,
        "mtp.layers.0.norm.weight": mtp_norm_w,
        "mtp.layers.0.proj.weight": mtp_proj_w,
    }
    for k, v in gu_packed.items():
        tensors[f"model.language_model.layers.0.mlp.experts.gate_up_proj.{k}"] = v
    for k, v in dn_packed.items():
        tensors[f"model.language_model.layers.0.mlp.experts.down_proj.{k}"] = v
    for k, v in oproj_packed.items():
        tensors[f"model.language_model.layers.0.self_attn.o_proj.{k}"] = v

    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(src_dir / shard_name))
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard_name for k in tensors}}, indent=2),
        encoding="utf-8",
    )
    (src_dir / "config.json").write_text(
        json.dumps({"text_config": {"num_experts_per_tok": top_k}}, indent=2),
        encoding="utf-8",
    )

    ple_dir = src_dir / "fn_ple_store"
    ple_dir.mkdir(parents=True, exist_ok=True)
    ple_w = torch.randn(ple_rows, hidden_size, dtype=torch.bfloat16) * 0.25
    ple_packed, ple_deq = _pack_ple_q8_row(ple_w)
    ple_tname = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight"
    ple_file = "ple_layer0.safetensors"
    save_file({f"{ple_tname}.{k}": v for k, v in ple_packed.items()}, str(ple_dir / ple_file))
    (ple_dir / "ple_manifest.json").write_text(
        json.dumps([{"tensor": ple_tname, "file": ple_file, "shape": [ple_rows, hidden_size]}]),
        encoding="utf-8",
    )

    return {
        "tensors": tensors,
        "gu_packed": gu_packed,
        "dn_packed": dn_packed,
        "oproj_packed": oproj_packed,
        "ple_tname": ple_tname,
        "ple_packed": ple_packed,
        "ple_deq": ple_deq,
    }


class _ToyQwen4UnifiedModel(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_experts: int) -> None:
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.model = nn.Module()
        self.language_model.model.embed_tokens = nn.Embedding(vocab_size, hidden_size, dtype=torch.bfloat16)
        self.language_model.model.rotary_emb = nn.Module()
        self.language_model.model.rotary_emb.register_buffer("inv_freq", torch.zeros(32, dtype=torch.float32))

        layer0 = nn.Module()
        layer0.self_attn = nn.Module()
        layer0.self_attn.o_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.bfloat16)
        layer0.mlp = nn.Module()
        layer0.mlp.gate = nn.Linear(hidden_size, num_experts, bias=False, dtype=torch.bfloat16)
        layer0.mlp.shared_expert = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.bfloat16)
        layer0.mlp.shared_expert_gate = nn.Linear(hidden_size, 1, bias=False, dtype=torch.bfloat16)
        layer0.ple = nn.Module()
        layer0.ple.ple_embedding = nn.Module()
        layer0.ple.ple_embedding.ngram_embedding = nn.Embedding(4, hidden_size, dtype=torch.bfloat16)
        layer0.ple.ple_embedding.register_buffer("hash_offsets", torch.zeros(4, dtype=torch.int64))
        self.language_model.model.layers = nn.ModuleList([layer0])

        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False, dtype=torch.bfloat16)


@pytest.mark.parametrize("z_coder", ["bw16_huff", "zlib"])
def test_qwen4_pack_to_glcu_bit_exact_roundtrip_and_zero_diff_forward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, z_coder: str
) -> None:
    V, H, I, E = 256, 128, 64, 4
    src_dir = tmp_path / "src_safetensors"
    dst_dir = tmp_path / f"dst_glcu_{z_coder}"
    ref = _build_full_synthetic_qwen4_src(src_dir, vocab_size=V, hidden_size=H, inter_size=I, num_experts=E)

    # 1. Pack safetensors + fn_ple_store -> multi-shard unified .glcu + page-aligned ple.glcu
    pack_rec = pack_qwen4_facet_to_glcu(
        src_dir, dst_dir, z_coder=z_coder, max_shard_bytes=32_768, separate_ple_shard=True
    )
    assert pack_rec["moe_packed"] == 2
    assert pack_rec["linear_packed"] == 1
    assert pack_rec["ple_packed"] == 1
    assert pack_rec["mtp_packed"] == 2
    assert pack_rec["dense_packed"] == 10
    assert len(pack_rec["shards"]) >= 3  # multiple model shards + ple.glcu
    assert detect_facet_repo_format(dst_dir) == "glcu"

    # 2. Verify 100% bit-exact tensor round-trip + per-shard SHA-256 + manifest identity
    reader = GLCUniArchiveReader(dst_dir, verify_tensor_sha256=True)
    assert reader.verify_manifest_identity() is True
    assert reader.verify_shards_sha256() is True

    # 2a. Bit-exact MoE BW16-Pack6 and 2D dense BW16-Pack6 round-trip
    for base, expected_d in (
        ("model.language_model.layers.0.mlp.experts.gate_up_proj", ref["gu_packed"]),
        ("model.language_model.layers.0.mlp.experts.down_proj", ref["dn_packed"]),
    ):
        dec_d = reader.decode_bw16_pack6_group(base)
        for field in ("p0", "p1", "p2", "group_scale", "esc_row_ptr", "esc_expert_offset", "esc_col", "esc_z", "meta"):
            assert torch.equal(dec_d[field], expected_d[field]), f"Bit mismatch on {base}.{field}"

    dec_oproj = reader.decode_bw16_pack6_group("model.language_model.layers.0.self_attn.o_proj")
    for field in ("p0", "p1", "p2", "group_scale", "cid", "esc_row_ptr", "esc_col", "esc_z", "meta"):
        assert torch.equal(dec_oproj[field], ref["oproj_packed"][field]), f"Bit mismatch on o_proj.{field}"

    # 2b. Bit-exact dense BF16, FP32, INT64, vision, and MTP tensors
    for tname in (
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.ple.ple_embedding.hash_offsets",
        "model.language_model.rotary_emb.inv_freq",
        "model.visual.patch_embed.weight",
        "mtp.layers.0.norm.weight",
        "mtp.layers.0.proj.weight",
    ):
        orig = ref["tensors"][tname]
        rt = reader.decode_torch_tensor(tname)
        assert rt.dtype == orig.dtype
        assert rt.shape == orig.shape
        assert torch.equal(rt.view(torch.uint8), orig.view(torch.uint8)), f"Bit mismatch on {tname}"

    # 2c. 4096-byte page-aligned 0-GiB mmap Q8 PLE directly inside .glcu
    ple_info = reader.get_mmap_ple_info(ref["ple_tname"])
    assert ple_info["q8_file_offset"] % PAGE_SIZE == 0
    assert ple_info["scale_file_offset"] % PAGE_SIZE == 0

    # 3. Forward parity (max_diff == 0.0!) between original safetensors+PLE and unified .glcu
    monkeypatch.delenv("GEOREFINE_FACET_CPU_EMBED", raising=False)
    monkeypatch.delenv("GEOREFINE_FACET_LM_HEAD_QUANT", raising=False)
    monkeypatch.delenv("GEOREFINE_FACET_SCALES_F16", raising=False)

    m_sf = _ToyQwen4UnifiedModel(V, H, E)
    m_glcu = _ToyQwen4UnifiedModel(V, H, E)
    _, rec_sf = load_facet_model(src_dir, model=m_sf, device="cpu")
    _, rec_glcu = load_facet_model(dst_dir, model=m_glcu, device="cpu", verify_tensor_sha256=True)

    assert rec_sf["moe_layers_bound"] == 1
    assert rec_glcu["moe_layers_bound"] == 1
    assert rec_glcu["ple_tables_mapped"] == 1
    assert rec_glcu["ple_gpu_bytes"] == 0

    ple_glcu = m_glcu.language_model.model.layers[0].ple.ple_embedding.ngram_embedding
    assert isinstance(ple_glcu, MmapQ8PLEEmbeddingTorch)
    assert ple_glcu.resident_bytes() == 0
    assert isinstance(m_glcu.language_model.model.layers[0].mlp, FacetBW16MoE)

    tok_ids = torch.tensor([[0, 5, 19, 31]], dtype=torch.long)
    emb_sf = m_sf.language_model.model.embed_tokens(tok_ids)
    emb_glcu = m_glcu.language_model.model.embed_tokens(tok_ids)
    assert float((emb_sf.float() - emb_glcu.float()).abs().max().item()) == 0.0

    ple_out_sf = m_sf.language_model.model.layers[0].ple.ple_embedding.ngram_embedding(tok_ids)
    ple_out_glcu = ple_glcu(tok_ids)
    assert float((ple_out_sf.float() - ple_out_glcu.float()).abs().max().item()) == 0.0
    assert torch.equal(ple_out_glcu.view(torch.uint16), ple_out_sf.view(torch.uint16))

    x = emb_glcu + ple_out_glcu
    assert isinstance(m_glcu.language_model.model.layers[0].self_attn.o_proj, FacetBW16Linear)
    attn_sf = m_sf.language_model.model.layers[0].self_attn.o_proj(x)
    attn_glcu = m_glcu.language_model.model.layers[0].self_attn.o_proj(x)
    assert float((attn_sf.float() - attn_glcu.float()).abs().max().item()) == 0.0
    assert torch.equal(attn_glcu.view(torch.uint16), attn_sf.view(torch.uint16))

    moe_sf = m_sf.language_model.model.layers[0].mlp(attn_sf)
    moe_glcu = m_glcu.language_model.model.layers[0].mlp(attn_glcu)
    assert float((moe_sf.float() - moe_glcu.float()).abs().max().item()) == 0.0
    assert torch.equal(moe_glcu.view(torch.uint16), moe_sf.view(torch.uint16))

    logits_sf = m_sf.lm_head(moe_sf)
    logits_glcu = m_glcu.lm_head(moe_glcu)
    assert float((logits_sf.float() - logits_glcu.float()).abs().max().item()) == 0.0

    # Verify Low-VRAM flags work on unified .glcu 35B
    monkeypatch.setenv("GEOREFINE_FACET_CPU_EMBED", "1")
    monkeypatch.setenv("GEOREFINE_FACET_LM_HEAD_QUANT", "q8")
    monkeypatch.setenv("GEOREFINE_FACET_SCALES_F16", "1")
    m_low = _ToyQwen4UnifiedModel(V, H, E)
    _, rec_low = load_facet_model(dst_dir, model=m_low, device="cpu", verify_tensor_sha256=True)
    assert rec_low["cpu_embed_offloaded"] is True
    assert rec_low["lm_head_quant_mode"] == "q8"
    assert rec_low["scales_f16"] is True
    assert m_low.language_model.model.embed_tokens.resident_bytes() == 0
    assert rec_low["bw16_resident_bytes"] < rec_glcu["bw16_resident_bytes"]

    # Clean up mmap handles
    m_sf.language_model.model.layers[0].ple.ple_embedding.ngram_embedding.close()
    ple_glcu.close()
    m_low.language_model.model.layers[0].ple.ple_embedding.ngram_embedding.close()


def test_qwen4_35b_glcu_disk_size_estimate() -> None:
    est = estimate_qwen4_35b_glcu_disk_bytes()
    assert 25.0 <= est["total_gb"] <= 28.0


def test_shard_tamper_fails_closed_and_c17_huff_decode_parity(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    _build_full_synthetic_qwen4_src(src_dir, vocab_size=128, hidden_size=128, inter_size=64, num_experts=2)
    pack_rec = pack_qwen4_facet_to_glcu(src_dir, dst_dir, z_coder="bw16_huff", separate_ple_shard=True)

    reader = GLCUniArchiveReader(dst_dir, verify_tensor_sha256=True)
    assert reader.verify_shards_sha256() is True

    # Flip 1 byte in ple.glcu and verify fail-closed shard SHA-256 detection
    ple_path = dst_dir / "ple.glcu"
    raw = bytearray(ple_path.read_bytes())
    raw[-1] ^= 0xFF
    ple_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="shard SHA-256 mismatch"):
        reader.verify_shards_sha256()

    # If compiled C17 libglc_uni_core is present, verify bit-exact C17 encode -> C17 decode round-trip
    c17_cand = PKG_ROOT.parent / "glc-uni-runtime" / ".build_verify" / "libglc_uni_core.dylib"
    if c17_cand.is_file():
        lib = load_glc_uni_core_lib(str(c17_cand))
        assert lib is not None and hasattr(lib, "glc_uni_bw16_huff_decode_z_i8")
        assert hasattr(lib, "glc_uni_bw16_huff_encode_z_i8")
        rng = np.random.default_rng(77)
        # Test realistic Gaussian-like distribution with tail escapes
        z = np.clip(np.round(rng.normal(0.0, 5.0, size=(128, 256))), -120, 120).astype(np.int8)
        z[0, 0] = 95
        z[1, 7] = -103
        hs_c, go_c, hl_c = encode_bw16_huff_z_codes(z, core_lib=lib)
        z_c17 = decode_bw16_huff_z_codes(hs_c, go_c, hl_c, 128, 256, core_lib=lib)
        z_py = decode_bw16_huff_z_codes_py(hs_c, go_c, hl_c, 128, 256)
        np.testing.assert_array_equal(z_c17, z)
        np.testing.assert_array_equal(z_c17, z_py)

        # Single-symbol constant edge case
        z_const = np.full((16, 64), 3, dtype=np.int8)
        hs_k, go_k, hl_k = encode_bw16_huff_z_codes(z_const, core_lib=lib)
        z_k = decode_bw16_huff_z_codes(hs_k, go_k, hl_k, 16, 64, core_lib=lib)
        np.testing.assert_array_equal(z_k, z_const)


def test_mlx_35b_glcu_direct_reader_bit_exact(tmp_path: Path) -> None:
    mlx_mod = pytest.importorskip("mlx.core")
    from georefine_runtime.qwen4_facet_bw16_mlx_loader import (
        MmapQ8PLEEmbedding,
        _pack_bw16_pack6_numpy,
        _raw_bytes_to_mx,
    )

    src_dir = tmp_path / "src_mlx"
    dst_dir = tmp_path / "dst_mlx"
    ref = _build_full_synthetic_qwen4_src(src_dir, vocab_size=128, hidden_size=128, inter_size=64, num_experts=2)
    pack_qwen4_facet_to_glcu(src_dir, dst_dir, z_coder="bw16_huff", separate_ple_shard=True)

    # 1. Verify _pack_bw16_pack6_numpy matches pack_bw16_pack6_torch bit-exact on realistic z_codes with escapes
    rng = np.random.default_rng(123)
    z = np.clip(np.round(rng.normal(0.0, 12.0, size=(16, 128))), -100, 100).astype(np.int8)
    z[0, 3] = 64
    z[5, 19] = -77
    p0_np, p1_np, p2_np, rptr_np, ecol_np, ez_np = _pack_bw16_pack6_numpy(z)
    from georefine_runtime.qwen4_facet_torch import pack_bw16_pack6_torch
    d_pt = pack_bw16_pack6_torch(z, np.ones((16, 2), dtype=np.float16), fwht64=True)
    np.testing.assert_array_equal(p0_np, d_pt["p0"].numpy().view(np.uint32))
    np.testing.assert_array_equal(p1_np, d_pt["p1"].numpy().view(np.uint32))
    np.testing.assert_array_equal(p2_np, d_pt["p2"].numpy().view(np.uint32))
    np.testing.assert_array_equal(rptr_np, d_pt["esc_row_ptr"].numpy().view(np.uint32))
    np.testing.assert_array_equal(ecol_np, d_pt["esc_col"].numpy().view(np.uint16))
    np.testing.assert_array_equal(ez_np, d_pt["esc_z"].numpy())

    # 2. Verify MmapQ8PLEEmbedding directly on unified .glcu page-aligned offsets
    reader = GLCUniArchiveReader(dst_dir, verify_tensor_sha256=True)
    ple_name = next(k for k, v in reader.tensors.items() if v.get("kind") == "mmap_q8_ple")
    pinfo = reader.get_mmap_ple_info(ple_name)
    V, D = int(pinfo["shape"][0]), int(pinfo["shape"][1])
    emb = MmapQ8PLEEmbedding(
        pinfo["shard_path"],
        ple_name,
        V,
        D,
        q8_offset=pinfo["q8_file_offset"],
        scale_offset=pinfo["scale_file_offset"],
    )
    try:
        idx = mlx_mod.array([[0, 2, 3]], dtype=mlx_mod.int64)
        out = emb(idx)
        mlx_mod.eval(out)
        assert tuple(out.shape) == (1, 3, D)
        assert out.dtype == mlx_mod.bfloat16
    finally:
        emb.close()

    # 3. Verify _raw_bytes_to_mx BF16 round-trip bit-exact without PyTorch
    orig_bf16 = ref["tensors"]["lm_head.weight"]
    raw_b = orig_bf16.view(torch.uint8).numpy().tobytes()
    mx_arr = _raw_bytes_to_mx(raw_b, "bfloat16", tuple(orig_bf16.shape))
    mlx_mod.eval(mx_arr)
    assert mx_arr.dtype == mlx_mod.bfloat16
    assert tuple(mx_arr.shape) == tuple(orig_bf16.shape)
    np.testing.assert_array_equal(
        np.asarray(mx_arr.view(mlx_mod.uint16)),
        orig_bf16.view(torch.uint16).numpy(),
    )


