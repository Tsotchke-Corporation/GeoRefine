"""Regression tests for Eliot RTX PRO 5000 fixes (Bug #1: vLLM 0.36 FusedMoE OOM; Bug #3: loader & decode speed)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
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
    FacetBW16FusedMoEMethod,
    FacetBW16MoE,
    GeoRefineFacetBW16VLLMConfig,
    GeoRefineFacetGLCUModelLoader,
    load_facet_model,
    pack_bw16_pack6_moe_torch,
    pack_bw16_pack6_torch,
    pack_qwen4_facet_to_glcu,
    unpack_bw16_pack6_to_tensor,
)
from georefine_runtime.serve_cli import FacetGenerationEngine  # noqa: E402
from georefine_runtime.vllm_facet_bw16_plugin import (  # noqa: E402
    apply_block64_mat,
    hadamard_64_sylvester,
    load_facet_glcu_weights_into_vllm_model,
)


def _reference_bw16_weight(z: np.ndarray, scales: np.ndarray) -> torch.Tensor:
    sc = np.repeat(scales.astype(np.float16).astype(np.float32), 64, axis=1)
    return torch.from_numpy(z.astype(np.float32) * sc)


class FusedMoE(nn.Module):
    """Minimal vLLM 0.36 FusedMoE stand-in."""

    def __init__(self, quant_config: GeoRefineFacetBW16VLLMConfig, prefix: str, num_experts: int, hidden_size: int, inter_size: int) -> None:
        super().__init__()
        self.moe_config = SimpleNamespace(num_experts=num_experts, hidden_size=hidden_size)
        self.quant_method = quant_config.get_quant_method(self, prefix)
        assert self.quant_method is not None, f"get_quant_method returned None for FusedMoE {prefix!r}"
        self.quant_method.create_weights(
            self,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=inter_size,
            params_dtype=torch.bfloat16,
        )

    def forward(self, x: torch.Tensor, router_logits: torch.Tensor, top_k: int = 2) -> torch.Tensor:
        return self.quant_method.apply(self, x, router_logits, top_k=top_k, renormalize=True)


class SharedFusedMoE(FusedMoE):
    """Minimal vLLM 0.36 SharedFusedMoE stand-in."""


class Qwen4MoeExperts(nn.Module):
    """Minimal Qwen4MoeExperts stand-in without moe_config."""


# ---------------------------------------------------------------------------
# Bug #1: vLLM 0.36 FusedMoE / SharedFusedMoE interception & 0-byte BF16 alloc
# ---------------------------------------------------------------------------
def test_vllm036_fused_moe_and_shared_fused_moe_interception_never_returns_none() -> None:
    # 1. Heuristic mode (safetensors BW16-Pack6 or no glc_uni_index.json)
    qcfg_heur = GeoRefineFacetBW16VLLMConfig()
    for cls, prefix in (
        (FusedMoE, "model.language_model.layers.0.mlp.experts"),
        (SharedFusedMoE, "language_model.model.layers.1.mlp.experts"),
    ):
        layer = cls(qcfg_heur, prefix, num_experts=256, hidden_size=2048, inter_size=512)
        assert isinstance(layer.quant_method, FacetBW16FusedMoEMethod)
        assert layer.quant_method.is_monolithic is True
        assert layer.quant_method.get_fused_moe_quant_config(layer) is None
        # Zero dense BF16 expert allocation (256 * 2 * 512 * 2048 * 2 would be >1 GiB per layer!)
        assert layer.w13_weight.nbytes == 0
        assert layer.w2_weight.nbytes == 0

    q4_mod = Qwen4MoeExperts()
    qm_q4 = qcfg_heur.get_quant_method(q4_mod, "model.layers.0.mlp.experts")
    assert isinstance(qm_q4, FacetBW16FusedMoEMethod)

    # 2. Manifest-driven mode (from_config with glc_uni_index.json containing bw16_pack6_moe)
    manifest = {
        "tensors": {
            "model.language_model.layers.0.mlp.experts.gate_up_proj": {"kind": "bw16_pack6_moe"},
            "model.language_model.layers.0.mlp.experts.down_proj": {"kind": "bw16_pack6_moe"},
            "model.language_model.layers.0.self_attn.o_proj": {"kind": "bw16_pack6_linear"},
        }
    }
    qcfg_glcu = GeoRefineFacetBW16VLLMConfig.from_config(manifest)
    for prefix in (
        "model.language_model.layers.0.mlp.experts",
        "language_model.model.layers.0.mlp.experts",
        "model.layers.0.mlp.experts",
    ):
        layer = FusedMoE(qcfg_glcu, prefix, num_experts=16, hidden_size=128, inter_size=64)
        assert isinstance(layer.quant_method, FacetBW16FusedMoEMethod)
        assert layer.w13_weight.nbytes == 0
        assert layer.w2_weight.nbytes == 0


def test_vllm036_fused_moe_bind_packed_experts_vram_footprint_and_forward_parity() -> None:
    rng = np.random.default_rng(5000)
    torch.manual_seed(5000)
    E, H, I, top_k = 16, 128, 64, 2

    z_gu = rng.integers(-14, 15, size=(E, 2 * I, H), dtype=np.int8)
    z_gu[0, 3, 17] = 54
    z_gu[7, 9, 41] = -49
    sc_gu = rng.uniform(0.002, 0.02, size=(E, 2 * I, H // 64)).astype(np.float16)

    z_dn = rng.integers(-14, 15, size=(E, H, I), dtype=np.int8)
    z_dn[3, 11, 22] = 63
    sc_dn = rng.uniform(0.002, 0.02, size=(E, H, I // 64)).astype(np.float16)

    gu_packed = pack_bw16_pack6_moe_torch(z_gu, sc_gu, fwht64=True)
    dn_packed = pack_bw16_pack6_moe_torch(z_dn, sc_dn, fwht64=True)

    qcfg = GeoRefineFacetBW16VLLMConfig()
    layer = FusedMoE(qcfg, "language_model.model.layers.0.mlp.experts", num_experts=E, hidden_size=H, inter_size=I)
    assert isinstance(layer.quant_method, FacetBW16FusedMoEMethod)

    resident_bytes = layer.quant_method.bind_packed_experts(
        layer,
        gu_packed,
        (E, 2 * I, H, True, True),
        dn_packed,
        (E, H, I, True, True),
        top_k=top_k,
        device="cpu",
        scales_f16=True,
    )
    dense_bf16_bytes = (E * 2 * I * H + E * H * I) * 2
    assert resident_bytes < dense_bf16_bytes * 0.55, (
        f"Expected compressed experts <55% of BF16 ({dense_bf16_bytes}), got {resident_bytes}"
    )

    x = torch.randn(3, H, dtype=torch.bfloat16)
    router_logits = torch.randn(3, E, dtype=torch.bfloat16)
    y_apply = layer.quant_method.apply(layer, x, router_logits, top_k=top_k, renormalize=True)
    y_mono = layer.quant_method.apply_monolithic(layer, x, router_logits, top_k=top_k, renormalize=True)
    assert torch.equal(y_apply.view(torch.uint16), y_mono.view(torch.uint16))

    # Dense reference parity
    probs = F.softmax(router_logits.float(), dim=-1)
    scores, inds = torch.topk(probs, k=top_k, dim=-1)
    scores = scores / scores.sum(dim=-1, keepdim=True)
    h_mat = hadamard_64_sylvester("cpu", torch.float32)
    y_ref = torch.zeros(3, H, dtype=torch.float32)
    for t_i in range(3):
        for s_j in range(top_k):
            eid = int(inds[t_i, s_j].item())
            w_gu = _reference_bw16_weight(z_gu[eid], sc_gu[eid])
            w_dn = _reference_bw16_weight(z_dn[eid], sc_dn[eid])
            gu = F.linear(apply_block64_mat(x[t_i : t_i + 1].float(), h_mat), w_gu)
            h_act = F.silu(gu[:, :I]) * gu[:, I:]
            dn = F.linear(apply_block64_mat(h_act, h_mat), w_dn)
            y_ref[t_i] += scores[t_i, s_j] * dn[0]

    torch.testing.assert_close(y_apply.float(), y_ref.to(torch.bfloat16).float(), rtol=1e-3, atol=1e-3)


def test_vllm036_loader_binds_fused_moe_directly_and_injects_quant_config(tmp_path: Path) -> None:
    rng = np.random.default_rng(36)
    E, H, I, top_k = 4, 128, 64, 2
    z_gu = rng.integers(-12, 13, size=(E, 2 * I, H), dtype=np.int8)
    sc_gu = rng.uniform(0.005, 0.02, size=(E, 2 * I, H // 64)).astype(np.float16)
    z_dn = rng.integers(-12, 13, size=(E, H, I), dtype=np.int8)
    sc_dn = rng.uniform(0.005, 0.02, size=(E, H, I // 64)).astype(np.float16)
    gu_p = pack_bw16_pack6_moe_torch(z_gu, sc_gu, fwht64=True)
    dn_p = pack_bw16_pack6_moe_torch(z_dn, sc_dn, fwht64=True)

    sf_dir = tmp_path / "sf_repo"
    sf_dir.mkdir()
    tensors: dict[str, torch.Tensor] = {
        "model.language_model.layers.0.mlp.gate.weight": torch.randn(E, H, dtype=torch.bfloat16) * 0.05,
    }
    for k, v in gu_p.items():
        tensors[f"model.language_model.layers.0.mlp.experts.gate_up_proj.{k}"] = v
    for k, v in dn_p.items():
        tensors[f"model.language_model.layers.0.mlp.experts.down_proj.{k}"] = v
    save_file(tensors, str(sf_dir / "model-00001-of-00001.safetensors"))
    (sf_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}),
        encoding="utf-8",
    )
    (sf_dir / "config.json").write_text(json.dumps({"text_config": {"num_experts_per_tok": top_k}}), encoding="utf-8")

    qcfg = GeoRefineFacetBW16VLLMConfig()

    class _ToyVLLMMoEModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.model = nn.Module()
            layer0 = nn.Module()
            layer0.mlp = nn.Module()
            layer0.mlp.gate = nn.Linear(H, E, bias=False, dtype=torch.bfloat16)
            layer0.mlp.experts = FusedMoE(qcfg, "language_model.model.layers.0.mlp.experts", E, H, I)
            self.language_model.model.layers = nn.ModuleList([layer0])

    model = _ToyVLLMMoEModel()
    orig_experts = model.language_model.model.layers[0].mlp.experts
    loader = GeoRefineFacetGLCUModelLoader(device="cpu")
    loader.load_weights(model, {"model": str(sf_dir)})
    assert loader.last_load_receipt is not None
    assert loader.last_load_receipt["moe_layers_bound"] == 1
    # Bound directly onto vLLM FusedMoE without replacing layer.mlp
    assert model.language_model.model.layers[0].mlp.experts is orig_experts
    assert getattr(orig_experts, "facet_bw16_moe_bound", False) is True

    x = torch.randn(2, H, dtype=torch.bfloat16)
    logits = model.language_model.model.layers[0].mlp.gate(x)
    out = orig_experts(x, logits, top_k=top_k)
    assert out.shape == (2, H)
    assert out.dtype == torch.bfloat16

    # Also verify create_model injects GeoRefineFacetBW16VLLMConfig when vllm_config.quant_config is None
    vllm_cfg = SimpleNamespace(quant_config=None)
    mc = SimpleNamespace(model=str(sf_dir))

    class _ProbeLoader(GeoRefineFacetGLCUModelLoader):
        pass

    # Patch BaseModelLoader.create_model on the MRO parent for this unit probe
    orig_super = GeoRefineFacetGLCUModelLoader.__mro__[1]
    had_cm = hasattr(orig_super, "create_model")
    old_cm = getattr(orig_super, "create_model", None)
    captured: dict[str, Any] = {}

    def _fake_super_create_model(self_l: Any, vc: Any, mcfg: Any, prefix: str = "") -> nn.Module:
        captured["quant_config"] = vc.quant_config
        return nn.Module()

    setattr(orig_super, "create_model", _fake_super_create_model)
    try:
        _ProbeLoader().create_model(vllm_cfg, mc)
    finally:
        if had_cm:
            setattr(orig_super, "create_model", old_cm)
        else:
            delattr(orig_super, "create_model")
    assert isinstance(captured["quant_config"], GeoRefineFacetBW16VLLMConfig)


# ---------------------------------------------------------------------------
# Bug #3: Vectorized packing, parallel multi-layer loader & zero-sync MoE path
# ---------------------------------------------------------------------------
def test_vectorized_pack_bw16_pack6_moe_bit_exact_parity() -> None:
    rng = np.random.default_rng(77)
    E, N, K = 8, 64, 128
    z_all = rng.integers(-15, 16, size=(E, N, K), dtype=np.int8)
    # Mix of experts with escapes and experts with zero escapes
    z_all[0, 1, 7] = 48
    z_all[0, 1, 99] = -55
    z_all[3, 12, 63] = 71
    z_all[7, 63, 127] = -40
    sc_all = rng.uniform(0.002, 0.02, size=(E, N, K // 64)).astype(np.float16)

    vec = pack_bw16_pack6_moe_torch(z_all, sc_all, fwht64=True)

    # Reference per-expert loop
    p0s, p1s, p2s, rptrs, ecols, ezs = [], [], [], [], [], []
    eoff = [0]
    for e in range(E):
        d = pack_bw16_pack6_torch(z_all[e], sc_all[e], fwht64=True)
        p0s.append(d["p0"])
        p1s.append(d["p1"])
        p2s.append(d["p2"])
        rptrs.append(d["esc_row_ptr"])
        n_esc = int(d["esc_row_ptr"][-1].item())
        if n_esc > 0:
            ecols.append(d["esc_col"][:n_esc])
            ezs.append(d["esc_z"][:n_esc])
        eoff.append(eoff[-1] + n_esc)

    assert torch.equal(vec["p0"], torch.stack(p0s, dim=0))
    assert torch.equal(vec["p1"], torch.stack(p1s, dim=0))
    assert torch.equal(vec["p2"], torch.stack(p2s, dim=0))
    assert torch.equal(vec["esc_row_ptr"], torch.stack(rptrs, dim=0))
    assert torch.equal(vec["esc_expert_offset"], torch.tensor(eoff, dtype=torch.int64))
    assert torch.equal(vec["esc_col"], torch.cat(ecols, dim=0))
    assert torch.equal(vec["esc_z"], torch.cat(ezs, dim=0))
    assert torch.equal(vec["group_scale"], torch.from_numpy(sc_all))


def test_parallel_glcu_and_safetensors_multi_layer_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEOREFINE_FACET_LOAD_WORKERS", "4")
    rng = np.random.default_rng(123)
    n_layers, E, H, I, top_k = 4, 4, 128, 64, 2

    sf_dir = tmp_path / "multi_sf"
    sf_dir.mkdir()
    weight_map: dict[str, str] = {}
    for lidx in range(n_layers):
        z_gu = rng.integers(-12, 13, size=(E, 2 * I, H), dtype=np.int8)
        z_gu[0, 0, 5] = 42
        sc_gu = rng.uniform(0.005, 0.02, size=(E, 2 * I, H // 64)).astype(np.float16)
        z_dn = rng.integers(-12, 13, size=(E, H, I), dtype=np.int8)
        z_dn[1, 3, 9] = -51
        sc_dn = rng.uniform(0.005, 0.02, size=(E, H, I // 64)).astype(np.float16)
        gu_p = pack_bw16_pack6_moe_torch(z_gu, sc_gu, fwht64=True)
        dn_p = pack_bw16_pack6_moe_torch(z_dn, sc_dn, fwht64=True)
        shard_tensors: dict[str, torch.Tensor] = {
            f"model.language_model.layers.{lidx}.mlp.gate.weight": torch.randn(E, H, dtype=torch.bfloat16) * 0.05,
        }
        for k, v in gu_p.items():
            shard_tensors[f"model.language_model.layers.{lidx}.mlp.experts.gate_up_proj.{k}"] = v
        for k, v in dn_p.items():
            shard_tensors[f"model.language_model.layers.{lidx}.mlp.experts.down_proj.{k}"] = v
        sfn = f"model-0000{lidx + 1}-of-0000{n_layers}.safetensors"
        save_file(shard_tensors, str(sf_dir / sfn))
        for k in shard_tensors:
            weight_map[k] = sfn
    (sf_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    (sf_dir / "config.json").write_text(json.dumps({"text_config": {"num_experts_per_tok": top_k}}), encoding="utf-8")

    # Pack into multi-shard .glcu
    glcu_dir = tmp_path / "multi_glcu"
    pack_qwen4_facet_to_glcu(sf_dir, glcu_dir, z_coder="bw16_huff", max_shard_bytes=32_768)

    def _make_model() -> nn.Module:
        m = nn.Module()
        m.language_model = nn.Module()
        m.language_model.model = nn.Module()
        layers = []
        for _ in range(n_layers):
            ly = nn.Module()
            ly.mlp = nn.Module()
            ly.mlp.gate = nn.Linear(H, E, bias=False, dtype=torch.bfloat16)
            layers.append(ly)
        m.language_model.model.layers = nn.ModuleList(layers)
        return m

    m_sf = _make_model()
    m_glcu = _make_model()
    _, rec_sf = load_facet_model(sf_dir, model=m_sf, device="cpu")
    rec_glcu = load_facet_glcu_weights_into_vllm_model(m_glcu, glcu_dir, device="cpu")

    assert rec_sf["moe_layers_bound"] == n_layers
    assert rec_glcu["moe_layers_bound"] == n_layers

    x = torch.randn(2, H, dtype=torch.bfloat16)
    for lidx in range(n_layers):
        y_sf = m_sf.language_model.model.layers[lidx].mlp(x)
        y_glcu = m_glcu.language_model.model.layers[lidx].mlp(x)
        assert float((y_sf.float() - y_glcu.float()).abs().max().item()) == 0.0


def test_zero_sync_moe_forward_decode_and_prefill_parity() -> None:
    rng = np.random.default_rng(999)
    torch.manual_seed(999)
    E, H, I, top_k = 6, 128, 64, 2

    z_gu = rng.integers(-14, 15, size=(E, 2 * I, H), dtype=np.int8)
    z_gu[0, 2, 13] = 55
    z_gu[4, 7, 100] = -60
    sc_gu = rng.uniform(0.002, 0.02, size=(E, 2 * I, H // 64)).astype(np.float16)

    z_dn = rng.integers(-14, 15, size=(E, H, I), dtype=np.int8)
    z_dn[2, 5, 19] = 49
    sc_dn = rng.uniform(0.002, 0.02, size=(E, H, I // 64)).astype(np.float16)

    gu_p = pack_bw16_pack6_moe_torch(z_gu, sc_gu, fwht64=True)
    dn_p = pack_bw16_pack6_moe_torch(z_dn, sc_dn, fwht64=True)

    gate = nn.Linear(H, E, bias=False, dtype=torch.bfloat16)
    moe = FacetBW16MoE(
        gate=gate,
        shared_expert=None,
        shared_expert_gate=None,
        gu_packed=gu_p,
        gu_meta=(E, 2 * I, H, True, True),
        dn_packed=dn_p,
        dn_meta=(E, H, I, True, True),
        top_k=top_k,
        device="cpu",
    )

    # Verify unpack_bw16_pack6_to_tensor matches exact reference without .item() sync
    w0_unp = unpack_bw16_pack6_to_tensor(
        moe.gu_p0[0],
        moe.gu_p1[0],
        moe.gu_p2[0],
        group_scale=moe.gu_scale[0],
        esc_row_ptr=moe.gu_rptr[0],
        esc_col=moe.gu_ecol[moe._gu_eoff[0] : moe._gu_eoff[1]],
        esc_z=moe.gu_ez[moe._gu_eoff[0] : moe._gu_eoff[1]],
    )
    torch.testing.assert_close(w0_unp, _reference_bw16_weight(z_gu[0], sc_gu[0]), rtol=0.0, atol=0.0)

    # Verify both decode (M=1, M=4) and chunked prefill (M=20 > chunk_tokens=8) match dense reference
    h_mat = hadamard_64_sylvester("cpu", torch.float32)
    for M in (1, 4, 20):
        x = torch.randn(M, H, dtype=torch.bfloat16)
        y_moe = moe(x)
        gates = F.softmax(gate(x).float(), dim=-1)
        scores, inds = torch.topk(gates, k=top_k, dim=-1)
        scores = scores / scores.sum(dim=-1, keepdim=True)
        y_ref = torch.zeros(M, H, dtype=torch.float32)
        for t_i in range(M):
            for s_j in range(top_k):
                eid = int(inds[t_i, s_j].item())
                w_gu = _reference_bw16_weight(z_gu[eid], sc_gu[eid])
                w_dn = _reference_bw16_weight(z_dn[eid], sc_dn[eid])
                gu = F.linear(apply_block64_mat(x[t_i : t_i + 1].float(), h_mat), w_gu)
                h_act = F.silu(gu[:, :I]) * gu[:, I:]
                dn = F.linear(apply_block64_mat(h_act, h_mat), w_dn)
                y_ref[t_i] += scores[t_i, s_j] * dn[0]
        torch.testing.assert_close(y_moe.float(), y_ref.to(torch.bfloat16).float(), rtol=1e-3, atol=1e-3)


def test_serve_cli_uses_inference_mode() -> None:
    observed: dict[str, bool] = {"inference_mode": False}

    class _DummyModel:
        def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            observed["inference_mode"] = torch.is_inference_mode_enabled()
            return torch.cat([input_ids, torch.tensor([[42]], dtype=input_ids.dtype)], dim=-1)

    class _DummyTokenizer:
        def __call__(self, prompt: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            return {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}

        def decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
            return "ok"

    eng = FacetGenerationEngine(_DummyModel(), _DummyTokenizer(), model_id="toy", repo_format="glcu", device="cpu")
    res = eng.generate("hello", max_tokens=4)
    assert observed["inference_mode"] is True
    assert res["text"] == "ok"


# ---------------------------------------------------------------------------
# PR #20: Vision Pack6 linear meta[4] (n_escapes) + vLLM visual.* alias
# ---------------------------------------------------------------------------
def test_vision_pack6_linear_meta4_and_vllm_visual_binding(tmp_path: Path) -> None:
    from georefine_runtime.qwen4_facet_torch import (
        FacetBW16Linear,
        _normalize_safetensors_key_candidates,
        parse_bw16_pack6_linear_meta,
    )

    # 1. Legacy 5-int meta=[N, K, fwht64, has_gsr64, n_escapes] must NOT flip fwht64_sequency=True
    assert parse_bw16_pack6_linear_meta([1152, 1152, 1, 1, 31283]) == (True, False)
    assert parse_bw16_pack6_linear_meta([1152, 4304, 0, 0, 176429]) == (False, False)
    # 6-int meta=[N, K, fwht64, has_gsr64, n_escapes, fwht64_sequency] honors meta[5]
    assert parse_bw16_pack6_linear_meta([1152, 1152, 1, 1, 31283, 1]) == (True, True)
    assert parse_bw16_pack6_linear_meta([1152, 1152, 1, 1, 31283, 0]) == (True, False)

    # 2. Key normalization maps model.visual.* <-> visual.*
    assert "visual.blocks.0.attn.proj" in _normalize_safetensors_key_candidates("model.visual.blocks.0.attn.proj")
    assert "model.visual.blocks.0.attn.proj" in _normalize_safetensors_key_candidates("visual.blocks.0.attn.proj")

    # 3. End-to-end safetensors + GLCU binding into a vLLM-style `visual.blocks.0.attn.proj` module
    rng = np.random.default_rng(2026)
    N, K = 64, 128
    z = rng.integers(-15, 16, size=(N, K), dtype=np.int8)
    z[0, 3] = 44  # force nonzero n_escapes
    z[5, 70] = -52
    sc = rng.uniform(0.005, 0.02, size=(N, K // 64)).astype(np.float16)
    packed = pack_bw16_pack6_torch(z, sc, fwht64=True, fwht64_sequency=False)
    # Simulate shipped 5-int legacy meta: [N, K, fwht64=1, has_gsr64=1, n_escapes=31283]
    packed["meta"] = torch.tensor([N, K, 1, 1, 31283], dtype=torch.int64)

    sf_dir = tmp_path / "vis_sf"
    sf_dir.mkdir()
    tensors = {f"model.visual.blocks.0.attn.proj.weight.{k}": v for k, v in packed.items()}
    save_file(tensors, str(sf_dir / "model-00001-of-00001.safetensors"))
    (sf_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}),
        encoding="utf-8",
    )
    (sf_dir / "config.json").write_text(json.dumps({}), encoding="utf-8")

    glcu_dir = tmp_path / "vis_glcu"
    pack_qwen4_facet_to_glcu(sf_dir, glcu_dir, z_coder="bw16_huff")

    class _ToyVLLMVisualModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = nn.Module()
            blk = nn.Module()
            blk.attn = nn.Module()
            blk.attn.proj = nn.Linear(K, N, bias=False, dtype=torch.bfloat16)
            self.visual.blocks = nn.ModuleList([blk])

    m_sf = _ToyVLLMVisualModel()
    m_glcu = _ToyVLLMVisualModel()
    _, rec_sf = load_facet_model(sf_dir, model=m_sf, device="cpu")
    rec_glcu = load_facet_glcu_weights_into_vllm_model(m_glcu, glcu_dir, device="cpu")

    assert rec_sf["linear_layers_bound"] == 1
    assert rec_glcu["bw16_loaded"] == 1

    for label, mod in (("sf", m_sf.visual.blocks[0].attn.proj), ("glcu", m_glcu.visual.blocks[0].attn.proj)):
        assert isinstance(mod, FacetBW16Linear), f"{label} did not bind visual.blocks.0.attn.proj"
        assert mod.fwht64 is True
        assert mod.fwht64_sequency is False

    # Verify exact Sylvester FWHT-64 parity (not scrambled sequency H_ip)
    x = torch.randn(2, K, dtype=torch.bfloat16)
    h_syl = hadamard_64_sylvester("cpu", torch.float32)
    w_ref = _reference_bw16_weight(z, sc)
    y_ref = F.linear(apply_block64_mat(x.float(), h_syl), w_ref).to(torch.bfloat16)
    torch.testing.assert_close(m_sf.visual.blocks[0].attn.proj(x).float(), y_ref.float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(m_glcu.visual.blocks[0].attn.proj(x).float(), y_ref.float(), rtol=1e-3, atol=1e-3)
