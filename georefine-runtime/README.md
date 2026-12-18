# georefine-runtime

Unified native lossless codec runtime for **Selenite-Clear (`georefine_clear_e4m8`, 12.01 bpw bit-exact BF16)** and **Selenite-Facet (`georefine_facet_bw16`, ~5.5–6.02 bpw Barnes-Wall Lambda_16 / BW16-Pack6)** across stock serving engines with zero forks and zero workarounds.

## Supported Engines

| Engine | Integration | Codecs |
| :--- | :--- | :--- |
| **vLLM** | Auto-discovered `vllm.general_plugins` entry points | `georefine_clear_e4m8`, `georefine_facet_bw16` |
| **SGLang** | `georefine_runtime.sglang_adapter.register_sglang_quantization()` | `georefine_clear_e4m8`, `georefine_facet_bw16` |
| **mlx-lm** | `georefine_runtime.mlx_adapter.convert_mlx_model_to_georefine()` | `clear_e4m8`, `facet_bw16` (1.38–2.21x faster Metal decode) |
| **transformers** | `georefine_runtime.hf_quantizer.register_hf_quantizer()` | `georefine_clear_e4m8`, `georefine_facet_bw16` |

## Usage

### vLLM (auto-registered via entry points)

```bash
pip install georefine-runtime
vllm serve /path/to/model --quantization georefine_facet_bw16 --load-format georefine_facet_glcu

# 48 GB GPUs (e.g. RTX PRO 5000 48 GB — bounds KV cache to avoid auto-sizing OOM):
vllm serve /path/to/model \
  --quantization georefine_facet_bw16 --load-format georefine_facet_glcu \
  --enforce-eager --max-model-len 4096 --max-num-seqs 1 --kv-cache-memory-bytes 1G

# or bit-exact E4M8 Clear:
vllm serve /path/to/model --quantization georefine_clear_e4m8
```

### SGLang

```python
from georefine_runtime.sglang_adapter import register_sglang_quantization

register_sglang_quantization()
```

### Apple Silicon `mlx-lm`

```python
from georefine_runtime.mlx_adapter import convert_mlx_model_to_georefine

# Bit-exact 12.01 bpw E4M8 Clear Metal kernels:
convert_mlx_model_to_georefine(model, mode="clear_e4m8")

# Or ~6.02 bpw BW16-Pack6 Facet Metal kernels:
convert_mlx_model_to_georefine(model, mode="facet_bw16")
```

### HuggingFace `transformers`

```python
from georefine_runtime.hf_quantizer import (
    GeoRefineHfQuantizationConfig,
    register_hf_quantizer,
)

register_hf_quantizer()
qcfg = GeoRefineHfQuantizationConfig(quant_method="georefine_clear_e4m8")
```
