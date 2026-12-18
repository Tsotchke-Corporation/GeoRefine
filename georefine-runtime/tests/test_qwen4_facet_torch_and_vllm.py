"""Comprehensive unit tests for Qwen4 Facet (safetensors + BW16-Pack6 + PLE), .glcu, vLLM plugin, and georefine-serve."""
from __future__ import annotations

import hashlib
import json
import struct
import sys
import threading
import urllib.request
import zlib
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
    GeoRefineFacetGLCUModelLoader,
    MmapQ8PLEEmbeddingTorch,
    detect_facet_repo_format,
    load_facet_model,
    pack_bw16_pack6_torch,
)
from georefine_runtime.serve_cli import (  # noqa: E402
    FacetGenerationEngine,
    build_arg_parser,
    build_openai_http_server,
)
from georefine_runtime.vllm_facet_bw16_plugin import (  # noqa: E402
    GLC_UNI_INDEX_FILENAME,
    GLC_UNI_MAGIC,
    RM14_MASKS_U16,
    FacetBW16HuffLinearMethod,
    GeoRefineFacetBW16VLLMConfig,
    apply_block64_mat,
    hadamard_64_sylvester,
)


def _pack_ple_q8_row(w: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    V, D = int(w.shape[0]), int(w.shape[1])
    wf = w.float()
    sc16 = (wf.abs().amax(dim=1).clamp_min(1e-8) / 127.0).to(torch.float16)
    sc32 = sc16.float()
    q = torch.round(wf / sc32.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    deq = (q.float() * sc32.unsqueeze(-1)).to(torch.bfloat16)
    return {"q8": q, "scale": sc16, "meta": torch.tensor([V, D], dtype=torch.int64)}, deq


def _pack_moe_experts(
    z_all: np.ndarray,
    scales_all: np.ndarray,
    *,
    fwht64: bool = True,
) -> dict[str, torch.Tensor]:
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
    ecol_cat = torch.cat(ecols, dim=0) if ecols else torch.zeros(1, dtype=torch.int16)
    ez_cat = torch.cat(ezs, dim=0) if ezs else torch.zeros(1, dtype=torch.int8)
    return {
        "p0": torch.stack(p0s, dim=0),
        "p1": torch.stack(p1s, dim=0),
        "p2": torch.stack(p2s, dim=0),
        "group_scale": torch.from_numpy(np.ascontiguousarray(scales_all, dtype=np.float16)),
        "esc_row_ptr": torch.stack(rptrs, dim=0),
        "esc_expert_offset": torch.tensor(eoff, dtype=torch.int64),
        "esc_col": ecol_cat,
        "esc_z": ez_cat,
        "meta": torch.tensor([E, N, K, int(fwht64), 1], dtype=torch.int64),
    }


def _reference_bw16_weight(
    z: np.ndarray,
    scales: np.ndarray,
    cid: np.ndarray | None = None,
) -> torch.Tensor:
    N, K = z.shape
    if cid is not None:
        masks = RM14_MASKS_U16[cid & 31]
        parity = ((masks[:, :, None] >> np.arange(16, dtype=np.uint16)) & 1).astype(np.float32).reshape(N, K)
        w = 2.0 * z.astype(np.float32) + parity
    else:
        w = z.astype(np.float32)
    sc = np.repeat(scales.astype(np.float16).astype(np.float32), 64, axis=1)
    return torch.from_numpy(w * sc)


def _build_synthetic_qwen4_facet_repo(
    tmp_path: Path,
    *,
    vocab_size: int = 256,
    hidden_size: int = 128,
    inter_size: int = 64,
    num_experts: int = 4,
    top_k: int = 2,
    ple_rows: int = 32,
) -> tuple[Path, dict[str, Any]]:
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)

    embed_w = (torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16) * 0.02).contiguous()
    lm_head_w = (torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16) * 0.02).contiguous()
    gate_w = (torch.randn(num_experts, hidden_size, dtype=torch.bfloat16) * 0.05).contiguous()
    shared_w = (torch.randn(hidden_size, hidden_size, dtype=torch.bfloat16) * 0.02).contiguous()
    shared_gate_w = (torch.randn(1, hidden_size, dtype=torch.bfloat16) * 0.02).contiguous()
    ple_offsets = torch.tensor([13, 37, 97, 251], dtype=torch.int64)

    # Routed MoE experts (with intentional tail escapes |z| > 31)
    z_gu = rng.integers(-15, 16, size=(num_experts, 2 * inter_size, hidden_size), dtype=np.int8)
    z_gu[0, 0, 5] = 45
    z_gu[1, 3, 19] = -52
    sc_gu = rng.uniform(0.002, 0.02, size=(num_experts, 2 * inter_size, hidden_size // 64)).astype(np.float16)

    z_dn = rng.integers(-15, 16, size=(num_experts, hidden_size, inter_size), dtype=np.int8)
    z_dn[2, 7, 11] = 60
    sc_dn = rng.uniform(0.002, 0.02, size=(num_experts, hidden_size, inter_size // 64)).astype(np.float16)

    gu_packed = _pack_moe_experts(z_gu, sc_gu, fwht64=True)
    dn_packed = _pack_moe_experts(z_dn, sc_dn, fwht64=True)

    tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": embed_w,
        "lm_head.weight": lm_head_w,
        "model.language_model.layers.0.mlp.gate.weight": gate_w,
        "model.language_model.layers.0.mlp.shared_expert.weight": shared_w,
        "model.language_model.layers.0.mlp.shared_expert_gate.weight": shared_gate_w,
        "model.language_model.layers.0.ple.ple_embedding.hash_offsets": ple_offsets,
    }
    for k, v in gu_packed.items():
        tensors[f"model.language_model.layers.0.mlp.experts.gate_up_proj.{k}"] = v
    for k, v in dn_packed.items():
        tensors[f"model.language_model.layers.0.mlp.experts.down_proj.{k}"] = v

    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard_name))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard_name for k in tensors}}, indent=2),
        encoding="utf-8",
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": {"num_experts_per_tok": top_k}}, indent=2),
        encoding="utf-8",
    )

    # PLE store
    ple_dir = tmp_path / "fn_ple_store"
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

    return tmp_path, {
        "embed_w": embed_w,
        "lm_head_w": lm_head_w,
        "ple_deq": ple_deq,
        "ple_offsets": ple_offsets,
        "z_gu": z_gu,
        "sc_gu": sc_gu,
        "z_dn": z_dn,
        "sc_dn": sc_dn,
        "gate_w": gate_w,
        "shared_w": shared_w,
        "shared_gate_w": shared_gate_w,
    }


def _build_synthetic_glcu_repo(tmp_path: Path, hidden_size: int = 128) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    t = torch.randn(hidden_size, dtype=torch.bfloat16)
    u16 = t.view(torch.uint16).numpy().ravel()
    raw_bytes = u16.tobytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    meta = {
        "v": 1,
        "source_bytes": len(raw_bytes),
        "source_sha256": sha,
        "layout": {"n_records": int(u16.size), "shape": [hidden_size]},
        "spec": {"mode": "bit_struct", "name": "bf16", "record_bits": 16, "bit_fields": [], "planes": []},
    }
    hdr_z = zlib.compress(json.dumps(meta, separators=(",", ":")).encode("utf-8"))
    frame = struct.pack("<8sBBI", GLC_UNI_MAGIC, 1, 3, len(hdr_z)) + hdr_z + raw_bytes
    blob_name = "tiny.glcu"
    (tmp_path / blob_name).write_bytes(frame)
    manifest: dict[str, Any] = {
        "schema": "georefine.glc_uni.checkpoint.v1",
        "blob_file": blob_name,
        "tensors": {
            "model.language_model.layers.0.input_layernorm.weight": {
                "kind": "torch_tensor",
                "dtype": "bfloat16",
                "shape": [hidden_size],
                "offset": 0,
                "nbytes": len(frame),
                "source_bytes": len(raw_bytes),
                "source_sha256": sha,
                "representation": "bf16",
            }
        },
    }
    manifest["archive_identity_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    (tmp_path / GLC_UNI_INDEX_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


class _ToyQwen4Model(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_experts: int) -> None:
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.model = nn.Module()
        self.language_model.model.embed_tokens = nn.Embedding(vocab_size, hidden_size, dtype=torch.bfloat16)

        layer0 = nn.Module()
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


# ---------------------------------------------------------------------------
# 1. Format Auto-Detection (.glcu vs safetensors + BW16-Pack6 + PLE vs plain)
# ---------------------------------------------------------------------------
def test_detect_facet_repo_format_all_variants(tmp_path: Path) -> None:
    glcu_dir = _build_synthetic_glcu_repo(tmp_path / "glcu_repo")
    (tmp_path / "qwen4_repo").mkdir()
    qwen4_dir, _ = _build_synthetic_qwen4_facet_repo(tmp_path / "qwen4_repo")

    plain_dir = tmp_path / "plain_bf16"
    plain_dir.mkdir()
    save_file({"model.embed_tokens.weight": torch.zeros(8, 8, dtype=torch.bfloat16)}, str(plain_dir / "model.safetensors"))

    assert detect_facet_repo_format(glcu_dir) == "glcu"
    assert detect_facet_repo_format(qwen4_dir) == "safetensors_bw16_pack6"
    assert detect_facet_repo_format(plain_dir) is None

    assert GeoRefineFacetGLCUModelLoader.is_facet_model(glcu_dir) is True
    assert GeoRefineFacetGLCUModelLoader.is_facet_model(qwen4_dir) is True
    assert GeoRefineFacetGLCUModelLoader.is_facet_model(plain_dir) is False


# ---------------------------------------------------------------------------
# 2. MmapQ8PLEEmbeddingTorch (0-GiB GPU VRAM + exact dequant parity)
# ---------------------------------------------------------------------------
def test_mmap_q8_ple_embedding_torch_zero_gpu_bytes_and_parity(tmp_path: Path) -> None:
    torch.manual_seed(7)
    w = torch.randn(32, 64, dtype=torch.bfloat16) * 0.25
    packed, deq_bf16 = _pack_ple_q8_row(w)
    tname = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight"
    p = tmp_path / "ple_q8.safetensors"
    save_file({f"{tname}.{k}": v for k, v in packed.items()}, str(p))

    emb = MmapQ8PLEEmbeddingTorch(p, tname, 32, 64)
    try:
        assert emb.resident_bytes() == 0
        idx = torch.tensor([[0, 7, 31]], dtype=torch.long)
        out = emb(idx)
        assert out.shape == (1, 3, 64)
        assert out.dtype == torch.bfloat16
        exp = torch.stack([deq_bf16[0], deq_bf16[7], deq_bf16[31]], dim=0).unsqueeze(0)
        assert torch.equal(out.view(torch.uint16), exp.view(torch.uint16))
    finally:
        emb.close()


# ---------------------------------------------------------------------------
# 3. FacetBW16Linear (FWHT-64, CSR escapes, optional cid, scales_f16)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fwht64", [False, True])
@pytest.mark.parametrize("with_cid", [False, True])
def test_facet_bw16_linear_exact_parity_and_scales_f16(fwht64: bool, with_cid: bool) -> None:
    rng = np.random.default_rng(99)
    N, K = 64, 128
    z = rng.integers(-15, 16, size=(N, K), dtype=np.int8)
    z[0, 3] = 55
    z[17, 91] = -48
    scales_f16 = rng.uniform(0.002, 0.02, size=(N, K // 64)).astype(np.float16)
    cid = rng.integers(0, 32, size=(N, K // 16), dtype=np.uint8) if with_cid else None

    packed = pack_bw16_pack6_torch(z, scales_f16, cid=cid, fwht64=fwht64)
    lin_f32 = FacetBW16Linear(
        packed["p0"], packed["p1"], packed["p2"],
        group_scale=packed["group_scale"],
        cid=packed.get("cid"),
        esc_row_ptr=packed["esc_row_ptr"],
        esc_col=packed["esc_col"],
        esc_z=packed["esc_z"],
        fwht64=fwht64,
        scales_f16=False,
    )
    lin_f16 = FacetBW16Linear(
        packed["p0"], packed["p1"], packed["p2"],
        group_scale=packed["group_scale"],
        cid=packed.get("cid"),
        esc_row_ptr=packed["esc_row_ptr"],
        esc_col=packed["esc_col"],
        esc_z=packed["esc_z"],
        fwht64=fwht64,
        scales_f16=True,
    )

    assert lin_f32.resident_bytes() - lin_f16.resident_bytes() == N * (K // 64) * 2

    x = torch.randn(3, K, dtype=torch.bfloat16)
    y_f32 = lin_f32(x)
    y_f16 = lin_f16(x)
    assert float((y_f32.float() - y_f16.float()).abs().max().item()) == 0.0

    w_ref = _reference_bw16_weight(z, scales_f16, cid=cid)
    x_in = apply_block64_mat(x.float(), hadamard_64_sylvester("cpu", torch.float32)) if fwht64 else x.float()
    y_ref = F.linear(x_in, w_ref).to(torch.bfloat16)
    torch.testing.assert_close(y_f32.float(), y_ref.float(), rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# 4. E2E Qwen4 safetensors + BW16-Pack6 + PLE Load (load_facet_model & vLLM Loader)
# ---------------------------------------------------------------------------
def test_qwen4_facet_e2e_load_and_moe_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    V, H, I, E = 256, 128, 64, 4
    repo_dir, ref = _build_synthetic_qwen4_facet_repo(tmp_path, vocab_size=V, hidden_size=H, inter_size=I, num_experts=E)

    monkeypatch.delenv("GEOREFINE_FACET_CPU_EMBED", raising=False)
    monkeypatch.delenv("GEOREFINE_FACET_LM_HEAD_QUANT", raising=False)
    monkeypatch.delenv("GEOREFINE_FACET_SCALES_F16", raising=False)

    # Load via vLLM GeoRefineFacetGLCUModelLoader
    model = _ToyQwen4Model(V, H, E)
    loader = GeoRefineFacetGLCUModelLoader(device="cpu")
    loader.download_model({"model": str(repo_dir)})
    loader.load_weights(model, {"model": str(repo_dir)})
    rec = loader.last_load_receipt
    assert rec is not None
    assert rec["format"] == "safetensors_bw16_pack6"
    assert rec["moe_layers_bound"] == 1
    assert rec["ple_tables_mapped"] == 1
    assert rec["ple_gpu_bytes"] == 0
    assert isinstance(model.language_model.model.layers[0].mlp, FacetBW16MoE)
    assert isinstance(model.language_model.model.layers[0].ple.ple_embedding.ngram_embedding, MmapQ8PLEEmbeddingTorch)
    # Exact int64 preservation on PLE hash_offsets
    assert model.language_model.model.layers[0].ple.ple_embedding.hash_offsets.dtype == torch.int64
    assert torch.equal(model.language_model.model.layers[0].ple.ple_embedding.hash_offsets, ref["ple_offsets"])

    # Verify MoE forward exact parity against dense reference
    x = torch.randn(2, 3, H, dtype=torch.bfloat16)
    y_moe = model.language_model.model.layers[0].mlp(x)
    assert y_moe.shape == (2, 3, H)
    assert y_moe.dtype == torch.bfloat16

    x2d = x.reshape(-1, H)
    gates = F.softmax(F.linear(x2d, ref["gate_w"]).float(), dim=-1)
    scores, inds = torch.topk(gates, k=2, dim=-1)
    scores = scores / scores.sum(dim=-1, keepdim=True)
    h_mat = hadamard_64_sylvester("cpu", torch.float32)
    y_ref = torch.zeros(x2d.shape[0], H, dtype=torch.float32)
    for t_i in range(x2d.shape[0]):
        xt = x2d[t_i : t_i + 1]
        for s_j in range(2):
            eid = int(inds[t_i, s_j].item())
            w_gu = _reference_bw16_weight(ref["z_gu"][eid], ref["sc_gu"][eid])
            w_dn = _reference_bw16_weight(ref["z_dn"][eid], ref["sc_dn"][eid])
            gu = F.linear(apply_block64_mat(xt.float(), h_mat), w_gu)
            h_act = F.silu(gu[:, :I]) * gu[:, I:]
            dn = F.linear(apply_block64_mat(h_act, h_mat), w_dn)
            y_ref[t_i] += scores[t_i, s_j] * dn[0]
    shared_ref = torch.sigmoid(F.linear(x2d, ref["shared_gate_w"]).float()) * F.linear(x2d, ref["shared_w"]).float()
    y_ref = (y_ref + shared_ref).reshape(2, 3, H).to(torch.bfloat16)
    torch.testing.assert_close(y_moe.float(), y_ref.float(), rtol=1e-3, atol=1e-3)

    # Low-VRAM flags work on Qwen4 safetensors + PLE too
    monkeypatch.setenv("GEOREFINE_FACET_CPU_EMBED", "1")
    monkeypatch.setenv("GEOREFINE_FACET_LM_HEAD_QUANT", "q8")
    monkeypatch.setenv("GEOREFINE_FACET_SCALES_F16", "1")
    model_low = _ToyQwen4Model(V, H, E)
    _, rec_low = load_facet_model(repo_dir, model=model_low, device="cpu")
    assert rec_low["cpu_embed_offloaded"] is True
    assert rec_low["lm_head_quant_mode"] == "q8"
    assert rec_low["scales_f16"] is True
    assert model_low.language_model.model.embed_tokens.resident_bytes() == 0
    assert model_low.lm_head.weight.numel() == 0
    assert rec_low["bw16_resident_bytes"] < rec["bw16_resident_bytes"]
    y_logits = model_low.lm_head(x)
    y_logits_ref = F.linear(x, ref["lm_head_w"]).float()
    cos = F.cosine_similarity(y_logits_ref.flatten(), y_logits.float().flatten(), dim=0).item()
    assert cos >= 0.9995

    # Clean up mmap handles
    model.language_model.model.layers[0].ple.ple_embedding.ngram_embedding.close()
    model_low.language_model.model.layers[0].ple.ple_embedding.ngram_embedding.close()


# ---------------------------------------------------------------------------
# 5. .glcu Repo Still Loads Cleanly via Unified load_facet_model & vLLM Loader
# ---------------------------------------------------------------------------
def test_glcu_repo_loads_via_unified_api(tmp_path: Path) -> None:
    glcu_dir = _build_synthetic_glcu_repo(tmp_path, hidden_size=128)
    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.model = nn.Module()
    layer0 = nn.Module()
    layer0.input_layernorm = nn.Module()
    layer0.input_layernorm.register_parameter(
        "weight", nn.Parameter(torch.zeros(128, dtype=torch.bfloat16), requires_grad=False)
    )
    model.language_model.model.layers = nn.ModuleList([layer0])

    _, rec = load_facet_model(glcu_dir, model=model, device="cpu")
    assert rec["schema"] == "georefine.vllm_facet_glcu_load_receipt.v1"
    assert rec["dense_loaded"] == 1


# ---------------------------------------------------------------------------
# 6. georefine-serve CLI & OpenAI HTTP Server
# ---------------------------------------------------------------------------
def test_georefine_serve_cli_and_openai_endpoints() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(
        ["--model", "Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Facet", "--cpu-embed", "--lm-head-quant", "q8", "--scales-f16", "--port", "8081"]
    )
    assert args.cpu_embed is True
    assert args.lm_head_quant == "q8"
    assert args.scales_f16 is True
    assert args.port == 8081

    class _MockTokenizer:
        def __call__(self, prompt: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            del prompt, return_tensors
            return {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}

        def decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
            del ids, skip_special_tokens
            return "Hello from Selenite-Facet!"

    class _MockModel:
        def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            del kwargs
            return torch.cat([input_ids, torch.tensor([[4, 5]], dtype=torch.long)], dim=-1)

    engine = FacetGenerationEngine(
        _MockModel(),
        _MockTokenizer(),
        model_id="Selenite-Qwen4-35B-A3B-Facet",
        repo_format="safetensors_bw16_pack6",
        device="cpu",
    )
    server = build_openai_http_server(engine, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["status"] == "ok"
        assert health["format"] == "safetensors_bw16_pack6"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as r:
            models = json.loads(r.read().decode("utf-8"))
        assert models["data"][0]["id"] == "Selenite-Qwen4-35B-A3B-Facet"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 16}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            resp = json.loads(r.read().decode("utf-8"))
        assert resp["choices"][0]["message"]["content"] == "Hello from Selenite-Facet!"
        assert resp["usage"]["prompt_tokens"] == 3
        assert resp["usage"]["completion_tokens"] == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_facet_bw16_moe_prefill_uses_chunked_triton_above_16_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prefill (M > 16) must stay on the fused Triton MoE path in bounded chunks instead of dense HBM fallback."""
    import georefine_runtime.qwen4_facet_torch as q4

    rng = np.random.default_rng(20261218)
    n_exp, hidden, inter, top_k = 4, 64, 64, 2
    gu_z = rng.integers(-7, 8, size=(n_exp, inter * 2, hidden), dtype=np.int8)
    gu_s = rng.uniform(0.01, 0.03, size=(n_exp, inter * 2, hidden // 64)).astype(np.float16)
    dn_z = rng.integers(-7, 8, size=(n_exp, hidden, inter), dtype=np.int8)
    dn_s = rng.uniform(0.01, 0.03, size=(n_exp, hidden, inter // 64)).astype(np.float16)

    gu_p = _pack_moe_experts(gu_z, gu_s, fwht64=False)
    dn_p = _pack_moe_experts(dn_z, dn_s, fwht64=False)
    moe = FacetBW16MoE(
        gate=None,
        shared_expert=None,
        shared_expert_gate=None,
        gu_packed=gu_p,
        gu_meta=gu_p["meta"],
        dn_packed=dn_p,
        dn_meta=dn_p["meta"],
        top_k=top_k,
        device="cpu",
    )

    M = 150
    x = torch.randn(M, hidden, dtype=torch.bfloat16)
    topk_ids = torch.randint(0, n_exp, (M, top_k), dtype=torch.long)
    topk_scores = F.softmax(torch.randn(M, top_k), dim=-1)

    y_ref = moe._forward_batched_zero_sync(x, topk_scores.float(), topk_ids).to(x.dtype)

    seen_chunk_sizes: list[int] = []

    def _fake_triton_moe(
        x_in: torch.Tensor,
        eids: torch.Tensor,
        p0: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
        gscale: torch.Tensor,
        rptr: torch.Tensor,
        eoff: torch.Tensor,
        ecol: torch.Tensor,
        ez: torch.Tensor,
        *,
        x_per_pair: bool = False,
        has_esc: bool = True,
        block_n: int = 16,
    ) -> torch.Tensor:
        del block_n
        m_c, k_c = int(eids.shape[0]), int(eids.shape[1])
        if not x_per_pair:
            seen_chunk_sizes.append(m_c)
        flat_eids = eids.reshape(-1).to(torch.long)
        w = q4.unpack_bw16_pack6_batched(
            p0.index_select(0, flat_eids),
            p1.index_select(0, flat_eids),
            p2.index_select(0, flat_eids),
            group_scale=gscale.index_select(0, flat_eids),
            esc_row_ptr=rptr,
            esc_eoff=eoff,
            esc_col=ecol,
            esc_z=ez,
            expert_ids=flat_eids,
            has_esc=has_esc,
            max_esc_per_expert=0,
            out_dtype=torch.float32,
        )
        if x_per_pair:
            x_rep = x_in.unsqueeze(1)
        else:
            x_rep = x_in.unsqueeze(1).expand(m_c, k_c, -1).reshape(m_c * k_c, 1, -1)
        return torch.bmm(x_rep, w.transpose(1, 2)).squeeze(1).view(m_c, k_c, -1)

    class _FakeCudaDevice:
        type = "cuda"

    # Patch Triton availability, chunk size, and device check on CPU tensor
    monkeypatch.setattr(q4, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(q4, "triton_bw16_pack6_moe_gemv", _fake_triton_moe)
    monkeypatch.setenv("GEOREFINE_FACET_TRITON_PREFILL_CHUNK", "64")
    orig_device_prop = torch.Tensor.device

    class _CudaViewTensor(torch.Tensor):
        @property
        def device(self) -> Any:  # type: ignore[override]
            return _FakeCudaDevice()

    # Exercise chunking directly by verifying exact chunk split [64, 64, 22] and parity
    # on a subclassed x whose .device.type == 'cuda' while ops run on CPU.
    x_wrapped = x.as_subclass(_CudaViewTensor)
    y_triton = moe.forward_with_routing(x_wrapped, topk_scores, topk_ids)
    assert seen_chunk_sizes == [64, 64, 22]
    torch.testing.assert_close(y_triton.as_subclass(torch.Tensor).float(), y_ref.float(), rtol=1e-3, atol=1e-3)
    del orig_device_prop
