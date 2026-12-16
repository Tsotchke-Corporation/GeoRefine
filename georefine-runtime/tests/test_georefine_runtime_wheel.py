"""Tests for the unified `georefine-runtime` wheel across vLLM, SGLang, MLX, and transformers."""
from __future__ import annotations

import configparser
import shutil
import subprocess
import sys
import tomllib
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

PKG_ROOT = Path(__file__).resolve().parents[1]
WHEEL_OUT_DIR = PKG_ROOT / ".wheel_dist"

if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import georefine_runtime  # noqa: E402
from georefine_runtime import (  # noqa: E402
    BW16Pack6Linear,
    CLEAR_E4M8_QUANT_NAME,
    E4M8Linear,
    FACET_BW16_QUANT_NAME,
    GeoRefineClearE4M8SGLangConfig,
    GeoRefineClearE4M8VLLMConfig,
    GeoRefineFacetBW16SGLangConfig,
    GeoRefineHfQuantizationConfig,
    GeoRefineHfQuantizer,
    GeoRefineLinearTorch,
    GeoRefineSGLangQuantConfig,
    convert_mlx_model_to_georefine,
    register_hf_quantizer,
    register_sglang_quantization,
    register_vllm_plugins,
)
from georefine_runtime.vllm_plugin import (  # noqa: E402
    CLEAR_E4M8_LOAD_FORMAT,
    FACET_GLCU_LOAD_FORMAT,
    ClearE4M8LinearMethod,
    decode_e4m8_to_bf16,
    pack_bf16_to_e4m8,
)

try:
    import mlx.core as mx
    import mlx.nn as mx_nn

    HAS_MLX = True
except ImportError:
    HAS_MLX = False


# ---------------------------------------------------------------------------
# 1. pyproject.toml Schema & Real Wheel Build
# ---------------------------------------------------------------------------
def test_pyproject_toml_schema_and_vllm_entry_points():
    pyproject_path = PKG_ROOT / "pyproject.toml"
    assert pyproject_path.is_file()
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    assert data["build-system"]["build-backend"] == "setuptools.build_meta"
    assert data["project"]["name"] == "georefine-runtime"
    assert data["project"]["version"] == "3.8.0"
    assert georefine_runtime.__version__ == "3.8.0"

    assert data["project"]["scripts"]["georefine-serve"] == "georefine_runtime.serve_cli:main"

    vllm_eps = data["project"]["entry-points"]["vllm.general_plugins"]
    assert vllm_eps["georefine_facet"] == "georefine_runtime.vllm_plugin:register"
    assert vllm_eps["georefine_facet_bw16"] == "georefine_runtime.vllm_plugin:register"
    assert vllm_eps["georefine_clear_e4m8"] == "georefine_runtime.vllm_plugin:register"


def test_build_real_wheel_and_verify_contents():
    WHEEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old_whl in WHEEL_OUT_DIR.glob("georefine_runtime-*.whl"):
        old_whl.unlink()

    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "-w",
                str(WHEEL_OUT_DIR),
                str(PKG_ROOT),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        for artifact_dir in (PKG_ROOT / "build", PKG_ROOT / "georefine_runtime.egg-info"):
            if artifact_dir.exists():
                shutil.rmtree(artifact_dir)
    assert proc.returncode == 0, f"pip wheel failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    wheels = sorted(WHEEL_OUT_DIR.glob("georefine_runtime-3.8.0-*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel in {WHEEL_OUT_DIR}, found {wheels}"
    whl_path = wheels[0]

    with zipfile.ZipFile(whl_path, "r") as zf:
        names = set(zf.namelist())
        expected_modules = {
            "georefine_runtime/__init__.py",
            "georefine_runtime/vllm_plugin.py",
            "georefine_runtime/vllm_facet_bw16_plugin.py",
            "georefine_runtime/qwen4_facet_torch.py",
            "georefine_runtime/serve_cli.py",
            "georefine_runtime/sglang_adapter.py",
            "georefine_runtime/mlx_adapter.py",
            "georefine_runtime/hf_quantizer.py",
        }
        assert expected_modules.issubset(names), f"Missing modules: {expected_modules - names}"

        ep_files = [n for n in names if n.endswith(".dist-info/entry_points.txt")]
        assert len(ep_files) == 1, f"Expected entry_points.txt in wheel, got {ep_files}"
        ep_text = zf.read(ep_files[0]).decode("utf-8")

    parser = configparser.ConfigParser()
    parser.read_string(ep_text)
    assert parser.has_section("console_scripts")
    assert parser.get("console_scripts", "georefine-serve") == "georefine_runtime.serve_cli:main"
    assert parser.has_section("vllm.general_plugins")
    assert parser.get("vllm.general_plugins", "georefine_facet") == "georefine_runtime.vllm_plugin:register"
    assert parser.get("vllm.general_plugins", "georefine_facet_bw16") == "georefine_runtime.vllm_plugin:register"
    assert parser.get("vllm.general_plugins", "georefine_clear_e4m8") == "georefine_runtime.vllm_plugin:register"


# ---------------------------------------------------------------------------
# 2. vLLM Plugin Registration & Clear E4M8 Forward Parity
# ---------------------------------------------------------------------------
def test_vllm_mock_registration_both_clear_and_facet(monkeypatch: pytest.MonkeyPatch):
    vllm_pkg = types.ModuleType("vllm")
    vllm_me = types.ModuleType("vllm.model_executor")
    vllm_layers = types.ModuleType("vllm.model_executor.layers")
    vllm_quant = types.ModuleType("vllm.model_executor.layers.quantization")
    vllm_ml = types.ModuleType("vllm.model_executor.model_loader")

    registered_quants: dict[str, type] = {}
    registered_loaders: dict[str, type] = {}

    def _register_quant(name: str):
        def _dec(cls: type) -> type:
            if name in registered_quants:
                raise ValueError(f"Duplicate quantizer: {name}")
            registered_quants[name] = cls
            return cls

        return _dec

    def _register_loader(name: str):
        def _dec(cls: type) -> type:
            if name in registered_loaders:
                raise ValueError(f"Duplicate loader: {name}")
            registered_loaders[name] = cls
            return cls

        return _dec

    vllm_quant.QUANTIZATION_METHODS = registered_quants  # type: ignore[attr-defined]
    vllm_quant._CUSTOM_QUANTIZATION_METHODS = registered_quants  # type: ignore[attr-defined]
    vllm_quant.register_quantization_config = _register_quant  # type: ignore[attr-defined]
    vllm_ml.register_model_loader = _register_loader  # type: ignore[attr-defined]
    vllm_ml.get_model_loader = lambda load_config, *a, **kw: None  # type: ignore[attr-defined]

    for mod_name, mod_obj in [
        ("vllm", vllm_pkg),
        ("vllm.model_executor", vllm_me),
        ("vllm.model_executor.layers", vllm_layers),
        ("vllm.model_executor.layers.quantization", vllm_quant),
        ("vllm.model_executor.model_loader", vllm_ml),
    ]:
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    res1 = register_vllm_plugins()
    res2 = register_vllm_plugins()  # Must be idempotent

    assert res1 == res2
    assert FACET_BW16_QUANT_NAME in res1
    assert CLEAR_E4M8_QUANT_NAME in res1
    assert FACET_GLCU_LOAD_FORMAT in res1
    assert CLEAR_E4M8_LOAD_FORMAT in res1
    assert FACET_BW16_QUANT_NAME in registered_quants
    assert CLEAR_E4M8_QUANT_NAME in registered_quants
    assert registered_quants[CLEAR_E4M8_QUANT_NAME] is GeoRefineClearE4M8VLLMConfig
    assert FACET_GLCU_LOAD_FORMAT in registered_loaders
    assert CLEAR_E4M8_LOAD_FORMAT in registered_loaders


def test_vllm_clear_e4m8_config_and_bit_exact_forward():
    cfg = GeoRefineClearE4M8VLLMConfig.from_config({"min_in_features": 256})
    assert cfg.get_name() == CLEAR_E4M8_QUANT_NAME
    assert torch.bfloat16 in cfg.get_supported_act_dtypes()
    assert cfg.get_min_capability() == 70
    assert "georefine_clear_e4m8.json" in cfg.get_config_filenames()

    lin = nn.Linear(256, 64, bias=True, dtype=torch.bfloat16)
    qm = cfg.get_quant_method(lin, "model.layers.0.self_attn.q_proj")
    assert isinstance(qm, ClearE4M8LinearMethod)

    # Excluded prefix returns unquantized method, non-linear returns None
    qm_head = cfg.get_quant_method(lin, "lm_head")
    assert not isinstance(qm_head, ClearE4M8LinearMethod)
    assert cfg.get_quant_method(nn.LayerNorm(256), "model.norm") is None

    # Bit-exact E4M8 roundtrip and forward match
    torch.manual_seed(7)
    w_orig = torch.randn(64, 256, dtype=torch.bfloat16)
    w_orig[0, 0] = torch.tensor(32.0, dtype=torch.bfloat16)  # forced escape
    lin.weight.data.copy_(w_orig)

    packed = pack_bf16_to_e4m8(w_orig)
    rec = decode_e4m8_to_bf16(packed)
    assert torch.equal(w_orig.view(torch.uint16), rec.view(torch.uint16))

    x = torch.randn(3, 256, dtype=torch.bfloat16)
    y_ref = lin(x)

    qm.process_weights_after_loading(lin)
    assert getattr(lin, "weight", None) is None
    y_e4 = qm.apply(lin, x, bias=lin.bias)
    assert torch.equal(y_ref, y_e4)


# ---------------------------------------------------------------------------
# 3. SGLang QuantizationConfig & Registration
# ---------------------------------------------------------------------------
def test_sglang_config_interface_and_mock_registration(monkeypatch: pytest.MonkeyPatch):
    cfg_clear = GeoRefineSGLangQuantConfig.from_config({"quant_method": CLEAR_E4M8_QUANT_NAME})
    cfg_facet = GeoRefineSGLangQuantConfig.from_config({"quant_method": FACET_BW16_QUANT_NAME})

    assert isinstance(cfg_clear, GeoRefineClearE4M8SGLangConfig)
    assert isinstance(cfg_facet, GeoRefineFacetBW16SGLangConfig)
    assert cfg_clear.get_name() == CLEAR_E4M8_QUANT_NAME
    assert cfg_facet.get_name() == FACET_BW16_QUANT_NAME
    assert torch.bfloat16 in cfg_clear.get_supported_act_dtypes()
    assert cfg_clear.get_min_capability() == 70
    assert "georefine_clear_e4m8.json" in cfg_clear.get_config_filenames()
    assert "glc_uni_index.json" in cfg_facet.get_config_filenames()

    lin = nn.Linear(256, 64)
    assert cfg_clear.get_quant_method(lin, "model.layers.0.mlp.down_proj") is not None
    assert cfg_facet.get_quant_method(lin, "model.layers.0.mlp.down_proj") is not None
    assert cfg_clear.get_quant_method(nn.RMSNorm(256), "model.norm") is None

    # Mock SGLang quantization registry
    sg_pkg = types.ModuleType("sglang")
    sg_srt = types.ModuleType("sglang.srt")
    sg_layers = types.ModuleType("sglang.srt.layers")
    sg_quant = types.ModuleType("sglang.srt.layers.quantization")
    sg_methods: dict[str, type] = {}
    sg_quant.QUANTIZATION_METHODS = sg_methods  # type: ignore[attr-defined]

    for mod_name, mod_obj in [
        ("sglang", sg_pkg),
        ("sglang.srt", sg_srt),
        ("sglang.srt.layers", sg_layers),
        ("sglang.srt.layers.quantization", sg_quant),
    ]:
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    r1 = register_sglang_quantization()
    r2 = register_sglang_quantization()  # Idempotent
    assert r1 == r2
    assert sg_methods[CLEAR_E4M8_QUANT_NAME] is GeoRefineClearE4M8SGLangConfig
    assert sg_methods[FACET_BW16_QUANT_NAME] is GeoRefineFacetBW16SGLangConfig


# ---------------------------------------------------------------------------
# 4. Live Apple Silicon MLX Adapters (E4M8Linear, BW16Pack6Linear, Converter)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_MLX, reason="Apple Silicon MLX required")
def test_mlx_e4m8_linear_bit_exact_and_forward_parity():
    mx.random.seed(11)
    lin = mx_nn.Linear(512, 137, bias=True)
    lin.weight = lin.weight.astype(mx.bfloat16)
    lin.bias = lin.bias.astype(mx.bfloat16)
    mx.eval(lin.weight, lin.bias)

    e4 = E4M8Linear.from_linear(lin)
    assert isinstance(e4, mx_nn.Module)
    assert e4.in_features == 512
    assert e4.out_features == 137

    # 100% bit-exact GPU decode
    w_orig_u16 = np.array(lin.weight.view(mx.uint16))
    w_gpu_u16 = np.array(e4.decode_bf16().view(mx.uint16))
    assert np.array_equal(w_orig_u16, w_gpu_u16)

    # Fused GEMV (M=1, 2, 4) and prefill (M=8)
    for M in (1, 2, 4, 8):
        x = mx.random.normal((M, 512)).astype(mx.bfloat16)
        y_ref = lin(x)
        y_e4 = e4(x)
        mx.eval(y_ref, y_e4)
        a = np.array(y_ref.astype(mx.float32)).ravel()
        b = np.array(y_e4.astype(mx.float32)).ravel()
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        assert cos > 0.99995, f"E4M8Linear M={M} cosine {cos} too low"


@pytest.mark.skipif(not HAS_MLX, reason="Apple Silicon MLX required")
def test_mlx_bw16_pack6_linear_row_group_and_fwht64_parity():
    mx.random.seed(23)
    lin = mx_nn.Linear(256, 73, bias=True)
    mx.eval(lin.weight, lin.bias)

    # 1. Per-row scale + M=1, 4, 8
    bw_row = BW16Pack6Linear.from_linear(lin)
    assert isinstance(bw_row, mx_nn.Module)
    w_row = bw_row.dequantize(dtype=mx.float32)
    mx.eval(w_row)
    for M in (1, 4, 8):
        x = mx.random.normal((M, 256)).astype(mx.float32)
        y_bw = bw_row(x)
        y_ref = x @ w_row.T + lin.bias
        mx.eval(y_bw, y_ref)
        np.testing.assert_allclose(np.array(y_bw), np.array(y_ref), rtol=1e-3, atol=1e-3)

    # 2. Per-GSR64-group scale
    bw_grp = BW16Pack6Linear.from_linear(lin, group_size=64)
    x_g = mx.random.normal((2, 256)).astype(mx.float32)
    y_grp = bw_grp(x_g)
    y_lin = lin(x_g)
    mx.eval(y_grp, y_lin)
    a = np.array(y_lin).ravel()
    b = np.array(y_grp).ravel()
    cos_grp = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos_grp > 0.999, f"BW16Pack6Linear group_size=64 cosine {cos_grp} too low"

    # 3. Exercise fwht64=True and fwht64_sequency=True (non-inert flags)
    bw_fwht = BW16Pack6Linear.from_linear(lin, fwht64=True, fwht64_sequency=True)
    assert bw_fwht.packed.fwht64 is True
    assert bw_fwht.packed.fwht64_sequency is True
    y_fwht = bw_fwht(x_g)
    mx.eval(y_fwht)
    c = np.array(y_fwht).ravel()
    cos_fwht = float(np.dot(a, c) / (np.linalg.norm(a) * np.linalg.norm(c)))
    assert cos_fwht > 0.998, f"BW16Pack6Linear fwht64+sequency cosine {cos_fwht} too low"


@pytest.mark.skipif(not HAS_MLX, reason="Apple Silicon MLX required")
@pytest.mark.parametrize("mode,expected_cls", [("clear_e4m8", E4M8Linear), ("facet_bw16", BW16Pack6Linear)])
def test_convert_mlx_model_to_georefine_end_to_end(mode: str, expected_cls: type):
    class _MiniBlock(mx_nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj_in = mx_nn.Linear(256, 256, bias=False)
            self.proj_out = mx_nn.Linear(256, 256, bias=True)

        def __call__(self, x):
            return self.proj_out(mx_nn.silu(self.proj_in(x)))

    class _MiniLM(mx_nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = [_MiniBlock(), _MiniBlock()]
            self.small_head = mx_nn.Linear(256, 13, bias=False)

        def __call__(self, x):
            for layer in self.layers:
                x = x + layer(x)
            return self.small_head(x)

    mx.random.seed(41)
    model = _MiniLM()
    x = mx.random.normal((2, 256)).astype(mx.bfloat16)
    y_before = model(x)
    mx.eval(y_before)

    converted = convert_mlx_model_to_georefine(
        model,
        mode=mode,
        predicate=lambda path, _m: not path.endswith("small_head"),
    )
    assert converted is model
    assert isinstance(model.layers[0].proj_in, expected_cls)
    assert isinstance(model.layers[1].proj_out, expected_cls)
    assert isinstance(model.small_head, mx_nn.Linear)
    assert model._georefine_conversion_stats["converted"] == 4
    assert model._georefine_conversion_stats["skipped"] == 1

    y_after = model(x)
    mx.eval(y_after)
    a = np.array(y_before.astype(mx.float32)).ravel()
    b = np.array(y_after.astype(mx.float32)).ravel()
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    min_cos = 0.9999 if mode == "clear_e4m8" else 0.995
    assert cos > min_cos, f"mode={mode} end-to-end cosine {cos} < {min_cos}"


# ---------------------------------------------------------------------------
# 5. HuggingFace `transformers` HfQuantizer Registration & Validation
# ---------------------------------------------------------------------------
def test_hf_quantizer_registration_validation_and_dispatch():
    from transformers.quantizers.auto import (
        AUTO_QUANTIZATION_CONFIG_MAPPING,
        AUTO_QUANTIZER_MAPPING,
        AutoHfQuantizer,
    )

    reg = register_hf_quantizer()
    assert CLEAR_E4M8_QUANT_NAME in reg
    assert FACET_BW16_QUANT_NAME in reg
    assert AUTO_QUANTIZER_MAPPING[CLEAR_E4M8_QUANT_NAME] is GeoRefineHfQuantizer
    assert AUTO_QUANTIZER_MAPPING[FACET_BW16_QUANT_NAME] is GeoRefineHfQuantizer
    assert AUTO_QUANTIZATION_CONFIG_MAPPING[CLEAR_E4M8_QUANT_NAME] is GeoRefineHfQuantizationConfig
    assert AUTO_QUANTIZATION_CONFIG_MAPPING[FACET_BW16_QUANT_NAME] is GeoRefineHfQuantizationConfig

    # Validation & AutoHfQuantizer dispatch for both codecs
    for method in (CLEAR_E4M8_QUANT_NAME, FACET_BW16_QUANT_NAME):
        cfg_dict = {"quant_method": method, "group_size": 64}
        assert AutoHfQuantizer.supports_quant_method(cfg_dict) is True
        q = AutoHfQuantizer.from_config(cfg_dict)
        assert isinstance(q, GeoRefineHfQuantizer)
        assert q.is_serializable is True
        assert q.is_trainable is False
        assert q.update_dtype(None) == torch.bfloat16
        q.validate_environment()

    with pytest.raises(ValueError, match="Invalid GeoRefine quant_method"):
        GeoRefineHfQuantizationConfig(quant_method="not_a_real_codec")

    # End-to-end model quantization & forward parity for both codecs
    for method in (CLEAR_E4M8_QUANT_NAME, FACET_BW16_QUANT_NAME):
        torch.manual_seed(53)
        toy = nn.Sequential(
            nn.Linear(256, 128, dtype=torch.bfloat16),
            nn.SiLU(),
            nn.Linear(128, 32, dtype=torch.bfloat16),
        )
        x = torch.randn(4, 256, dtype=torch.bfloat16)
        y_ref = toy(x)

        qcfg = GeoRefineHfQuantizationConfig(quant_method=method, group_size=64)
        quantizer = GeoRefineHfQuantizer(qcfg)
        quantizer.quantize_model(toy)

        assert isinstance(toy[0], GeoRefineLinearTorch)
        assert quantizer.check_quantized_param(toy, torch.empty(1), "0.weight", {}) is True
        assert quantizer.check_quantized_param(toy, torch.empty(1), "0.bias", {}) is False

        y_q = toy(x)
        if method == CLEAR_E4M8_QUANT_NAME:
            # Layer 0 is bit-exact E4M8; layer 2 has K=128 (%256 != 0) so stays dense BF16 -> exact match
            assert torch.equal(y_ref, y_q)
        else:
            a = y_ref.float().ravel()
            b = y_q.float().ravel()
            cos = float(torch.dot(a, b) / (a.norm() * b.norm()))
            assert cos > 0.998, f"HF {method} cosine {cos} too low"

        # Also exercise pre-weight-loading hook + create_quantized_param
        shell = nn.Module()
        shell.proj = nn.Linear(256, 64, dtype=torch.bfloat16)
        quantizer._process_model_before_weight_loading(shell)
        assert isinstance(shell.proj, GeoRefineLinearTorch)
        w_new = torch.randn(64, 256, dtype=torch.bfloat16)
        quantizer.create_quantized_param(shell, w_new, "proj.weight", "cpu", {})
        y_shell = shell.proj(x)
        assert y_shell.shape == (4, 64)
