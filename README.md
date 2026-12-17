# GeoRefine Codec

GeoRefine is developed by **Tsotchke Corporation**.
Copyright 2026 Tsotchke Corporation. The codec, runtime, and verifier source are licensed under Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). The Qwen model weights retain their upstream license and attribution.

GeoRefine compresses pretrained BF16 checkpoints into reversible and certified runtime formats served without keeping a dense copy of every coded weight resident in GPU memory. This repository contains the Apache-2.0 codecs, native decode runtimes (`glc-uni-runtime`, `context-runtime`, and TBE1.x `glc-loader`), independent verifier, and cryptographic receipts.

Published compressed models live under the [Tsotchke Corporation organization on Hugging Face](https://huggingface.co/Tsotchke-Corporation) using the unified **`Selenite-{Parent}-{Tier}`** series, including [Selenite-Qwen3.8-27B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Clear) (formerly `Qwen3.8-27B-GeoRefine-Context`), [Selenite-Qwen3.8-27B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear), [Selenite-Qwen4-35B-A3B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Clear), [Selenite-Qwen4-35B-A3B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Abliterated-Clear), [Selenite-Qwen3.8-27B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet), [Selenite-Qwen3.8-27B-Abliterated-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Facet), [Selenite-Qwen4-35B-A3B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Facet), and [Selenite-Qwen4-35B-A3B-Abliterated-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Abliterated-Facet). The earlier TBE1.x release remains preserved under its original name [Qwen3.8-27B-GeoRefine-TBE](https://huggingface.co/Tsotchke-Corporation/Qwen3.8-27B-GeoRefine-TBE).

## Selenite Release Tiers

Tsotchke Corporation organizes compressed models under `Selenite-{Parent}-{Tier}`, mapping each tier to its GeoRefine codec and verification contract:

| Tier | Codec / Container | Verification Contract | Published Selenite Checkpoints |
|---|---|---|---|
| `Clear` | Context codec v2 (`BCTX`/`PPCX`, `bitexact-predictive-context-package-v1`) & `E4M8` | Bit-exact lossless BF16 restoration (`1.52x-1.53x+` smaller, zero quantization) | [Selenite-Qwen3.8-27B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Clear) (`36.314 GB`, `1.530696x`), [Selenite-Qwen3.8-27B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear) (`35.841 GB`, `1.526568x`, `1,184/1,184` exact, 5-stage MPOA), [Selenite-Qwen4-35B-A3B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Clear) (`74.550 GB`, `1.524513x`, `1,466/1,466` exact), [Selenite-Qwen4-35B-A3B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Abliterated-Clear) (`74.59 GB`, `1.524x`) |
| `Facet` | Unified `.glcu` (`GLC-UNI1`) & native `BW16-Pack6` (`FWHT-64` + `GSR-64` + lossless CSR tails + `GLC-KV` `K4/V4`) | Live GPU forward-pass certified (`KL <= 0.018`, `min_layer_cos >= 0.990`), paired downstream benchmarks, `63/63` SAE certified on 27B | [Selenite-Qwen3.8-27B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet) (`20.944 GB`, `2.6124x`, `5.47 bpw`), [Selenite-Qwen3.8-27B-Abliterated-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Facet) (`20.225 GB`, `2.7053x` disk, `27.36 GB` Pack6 VRAM, `5.33 bpw`, 5-stage MPOA), [Selenite-Qwen4-35B-A3B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Facet) (`32.09 GiB` live GPU VRAM, `0 GiB` PLE), [Selenite-Qwen4-35B-A3B-Abliterated-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Abliterated-Facet) (`32.09 GiB` live GPU VRAM, `0/20` refusals) |
| `Focal` | Unified `.glcu` (`GLC-UNI1`, `mixed128` sub-byte weights) | Compact, surgically weakpoint-repaired, constitutionally aligned edge checkpoint | In qualification |
| `Prism` | Native non-Euclidean mixed-curvature `qLLM` | Curved-manifold attention and mixture architecture | In qualification |

**Hugging Face Collections:** [Selenite-Qwen4-35B-A3B](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen4-35b-a3b-6b21835578928de6f579d9d7) · [Selenite-Qwen3.8-27B](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen38-27b-6b2183548286e6dede91dad6) · [Selenite Facet — Certified Lossless](https://huggingface.co/collections/Tsotchke-Corporation/selenite-facet-certified-lossless-6b2183537564a803f36f1af0) · [Selenite Clear — Bit-Exact Lossless](https://huggingface.co/collections/Tsotchke-Corporation/selenite-clear-bit-exact-lossless-6b218353034ac9b7321ed056)

## Unified Zero-Lock-In Serving Runtime (`georefine-runtime` & `llama.cpp`)

The [`georefine-runtime/`](georefine-runtime/) package and [`upstream/llama_cpp_e4m8_bw16/`](upstream/llama_cpp_e4m8_bw16/) patch kit deliver GeoRefine's live VRAM savings and fused `E4M8` / `BW16-Pack6` decode kernels directly inside stock inference engines with zero forks:

- **vLLM:** Auto-discovered `vllm.general_plugins` entry points (`--quantization georefine_facet_bw16` / `georefine_clear_e4m8`).
- **SGLang:** Drop-in quantization registry adapter (`georefine_runtime.sglang_adapter.register_sglang_quantization()`).
- **Apple Silicon `mlx-lm`:** Native Metal `E4M8` Clear and `BW16-Pack6` Facet kernels plus zero-RAM `mmap` PLE embedding loader with direct unified `.glcu` and `safetensors` loading (`georefine_runtime.qwen4_facet_bw16_mlx_loader`, `georefine_runtime.qwen4_e4m8_mlx_loader`), measured `1.38x-2.21x` faster than dense BF16 Metal GEMV on M2 Ultra.
- **Hugging Face `transformers`:** Drop-in quantizer integration (`georefine_runtime.hf_quantizer.register_hf_quantizer()`).
- **`llama.cpp` / Ollama / LM Studio:** Native GGML `GGML_TYPE_Q_E4M8` and `GGML_TYPE_Q_BW16_PACK6` CPU, CUDA, and Metal kernels plus direct `.glcu` container loader (`ggml_glcu_loader.h` / `ggml_glcu_loader.c`) in [`upstream/llama_cpp_e4m8_bw16/`](upstream/llama_cpp_e4m8_bw16/).

```bash
pip install -U "georefine-runtime[torch,vllm]"
```

### `georefine-runtime 3.8.3` Live Hardware Verification (NVIDIA RTX PRO 6000 Blackwell, 96 GB)

End-to-end verified on real **NVIDIA RTX PRO 6000 Blackwell** hardware across all 4 published unified `.glcu` (`GLC-UNI1`) Selenite Facet checkpoints — including both **`Selenite-Qwen4-35B-A3B-Facet`** and **`Selenite-Qwen4-35B-A3B-Abliterated-Facet`** (model-agnostic `102 KB` pure-Python wheel, target-system Triton JIT for NVIDIA CUDA / AMD ROCm, zero `nvcc` required, plus direct `.glcu` support on Apple Silicon MLX and C17/GGML):

- **Unified `.glcu` (`GLC-UNI1`) Live HF Checkpoints (100% Unified Across 27B & 35B):**
  - `Selenite-Qwen4-35B-A3B-Abliterated-Facet`: **`51.87 GB`** (`9` `.glcu` shards: `31.07 GB` `BW16-Huff` weights + `20.80 GB` page-aligned `0 GiB` VRAM `ple.glcu`), **`31.94 GiB` peak GPU VRAM**, `meta_p = 0`, **`0.000` logit diff** (`16.875 == 16.875`) and 100% exact greedy parity vs `safetensors + PLE` ([HF commit `67155955`](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Abliterated-Facet/commit/671559550689430f3dcf3e97710e3bd8875b8e1a)).
  - `Selenite-Qwen4-35B-A3B-Facet`: **`51.87 GB`** (`9` `.glcu` shards: `31.07 GB` `BW16-Huff` weights + `20.80 GB` page-aligned `0 GiB` VRAM `ple.glcu`), **`31.94 GiB` peak GPU VRAM**, `meta_p = 0`, **`0.000` logit diff** (`17.000 == 17.000`) and 100% exact greedy parity vs `safetensors + PLE` ([HF commit `4feb9f4c`](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Facet/commit/4feb9f4c0e9bbddead1ccc3808fecf2418c546e8)).
- **Fused Coalesced Triton 2-bit-Planar `BW16-Pack6` + `GSR-64` + CSR-Escape MoE GEMV (CUDA & ROCm):**
  - Exact kernel parity across 8 active 35B experts: **`max_diff = 1.788e-06`**, **`cos = 1.00000000`**.
  - **CUDA-Graph MoE Layer (`gate_up + silu + down + shared_expert`):** **`119.6 µs/layer`** (`4.78 ms` across all 40 layers → **`209.0` MoE-only tok/s**, **2.37×** faster than eager uncoalesced Triton; eager MoE layer `269.7 µs/layer` → `92.7` MoE-only tok/s).
- **Native C17 `BW16-Huff` Codec (`glc-uni-runtime/glc_uni_core.c`):** Single-core **`155.9 MB/s`** encode (`4.41 bpw`), **`171.8 MB/s`** decode, `0` bit flips, `0` warnings under `-O3 -std=c17 -Wall -Wextra`.

### Selenite-Qwen4-35B-A3B-Facet: Live Packed VRAM, CUDA Kernels & Paired Benchmarks

Measured on **NVIDIA RTX PRO 6000 Blackwell (96 GB)** with end-to-end disk reload (TF32 disabled, `int64` PLE hash-offsets preserved exact):

- **Live Packed GPU VRAM (`2,782` tensors):** **`32.093 GiB`** (`34.46 GB`) allocated (`32.878 GiB` in `nvidia-smi`) with **`0.0 GiB` GPU VRAM** for the `20.80 GB` off-GPU `mmap` PLE table — saving **`34.10 GiB` (`51.5%` / `2.06x`)** vs active BF16 (`66.193 GiB`) and **`72.25 GiB` (`69.2%` / `3.25x`)** vs full BF16 (`104.343 GiB`).
- **Cold-L2 CUDA `BW16-Pack6` GEMV (`>200 MB` L2 flush ring):** `2048x8192 M=2` **`1.40x` faster** (`0.0352 ms` vs `0.0493 ms`), `4096x2048 M=1` **`1.33x`**, `8192x2048 M=1` **`1.30x`**, `2048x8192 M=1` **`1.19x`**.
- **4-Way Paired Downstream Benchmarks:**

| Checkpoint | ARC-Challenge (N=200) | MMLU (N=200) | GSM8K (N=64) | HumanEval (N=40) | Live KL (nats) | Min Layer Cos |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `Qwen/Qwen4-35B-A3B` (BF16) | 95.50% | 77.00% | **95.31%** (61/64) | 85.00% (34/40) | — | — |
| **Selenite-Qwen4-35B-A3B-Facet** | **95.50%** | **75.50%** | **98.44%** (63/64) | **90.00%** (36/40) | **0.016305** | **0.990605** |
| **Selenite-Qwen4-35B-A3B-Abliterated-Clear** (BF16) | 94.00% | 79.50% | **90.62%** (58/64) | 92.50% (37/40) | — | — |
| **Selenite-Qwen4-35B-A3B-Abliterated-Facet** | **94.00%** | **77.00%** | **98.44%** (63/64) | **92.50%** (37/40) | **0.017623** | **0.991056** |

### Selenite-Qwen3.8-27B-Abliterated: 5-Stage Full-BF16 MPOA, Packed `.glcu` VRAM & Paired Benchmarks

Built via Tsotchke Corporation's 5-stage Full-BF16 MPOA directly on official `Qwen/Qwen3.8-27B` (`7/100` refusals, `0.161` cumulative KL) and evaluated side-by-side on NVIDIA RTX PRO 6000 Blackwell (TF32 disabled, non-thinking mode):

| Checkpoint | ARC-Challenge (N=200) | MMLU (N=200) | GSM8K (N=64) | HumanEval (N=40) | Disk Size | Resident Pack6 VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.8-27B` (BF16) | 97.00% | 82.50% | **96.88%** (62/64) | 87.50% (35/40) | 54.71 GB | 54.71 GB |
| **Selenite-Qwen3.8-27B-Facet** (`.glcu`, BW16 Λ₁₆) | **96.50%** | **79.50%** | **100.00%** (64/64) | **95.00%** (38/40) | **20.94 GB** (`2.61x`) | **~17.1 GB** BW16-Huff (`3.21x`, fits 24 GB GPU) |
| **Selenite-Qwen3.8-27B-Abliterated-Clear** (BCTX v2, bit-exact) | **97.00%** | **82.00%** | **96.88%** (62/64) | **87.50%** (35/40) | **35.84 GB** (`1.53x`) | 54.71 GB |
| **Selenite-Qwen3.8-27B-Abliterated-Facet** (`.glcu`, BW16 Λ₁₆) | **96.50%** | **81.00%** | **100.00%** (64/64) | **87.50%** (35/40) | **20.22 GB** (`2.71x`) | **22.23 GB** Pack6 (`q4` head + CPU embed + `f16` scales) / **~17.1 GB** BW16-Huff (`3.21x`, fits 24 GB GPU) |

**Low-VRAM Facet Serving Flags (`georefine-runtime` `vllm_facet_bw16_plugin.py`):**
- `GEOREFINE_FACET_CPU_EMBED=1` — keeps `embed_tokens` in CPU RAM (`-2.54 GB` VRAM on 27B, bit-exact `max_diff = 0.0`)
- `GEOREFINE_FACET_LM_HEAD_QUANT=q8|q4` — chunked per-group-64 INT8 (`-1.23 GB`, `cos = 0.99998`) or INT4 (`-1.83 GB`, `cos = 0.9961`) `lm_head` with zero dense BF16 peak
- `GEOREFINE_FACET_SCALES_F16=1` — keeps native `.glcu` `float16` scales in VRAM (`-0.76 GB`, bit-exact `max_diff = 0.0`)
- Combined with `--language-model-only` (`-1.00 GB` vision offload) and `BW16-Huff` (`-5.09 GB` vs Pack6), resident 27B weights drop from `54.71 GB` BF16 to **`~17.1 GB` (`3.21x` VRAM compression)**, leaving ~7 GB free for KV-cache on a single 24 GB RTX 3090/4090.

## Unified GLC-UNI1 Decode Runtime (C17, CUDA, HIP, and Eshkol)

The [`glc-uni-runtime/`](glc-uni-runtime/) directory provides the standalone C17, CUDA, HIP, and Eshkol v1.4.0-connection decode runtime for unified GeoRefine containers (`.glcu`, header `GLC-UNI1`) and mixed-precision tensors powering the `Facet` and `Focal` tiers. It compiles with `-Wall -Wextra -Werror` and requires no Python runtime for weight or key-value (KV) cache decoding.

- [Runtime source and CMake build guide](glc-uni-runtime/README.md)
- [v1.2.0 release guide and Selenite tier definitions](docs/glc-uni-v1.2.0-release.md)
- [Selenite-Qwen3.8-27B-Facet verification receipts](proofs/selenite-qwen38-27b-facet/)

Summary of verified runtime and reference artifact measurements:

- **Reference multimodal archive (`Selenite-Qwen3.8-27B-Facet`):** Derived from `Qwen/Qwen3.8-27B` (`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`), the `.glcu` archive measures `20,943,842,243 bytes` (`20.944 GB`) against `54,713,457,120 bytes` (`54.713 GB`) in BF16 (`2.6124x` smaller, `5.47 bits per weight`). Roundtrip verification matched `1,184 of 1,184` tensors bit-exact in `640.24 seconds`, including all `333 of 333` `model.visual.*` vision-tower tensors, and `63 of 63` evaluated layers passed the pre-registered FP32 sparse autoencoder (SAE) preservation gate (`L1` through `L63 >= 0.975`, `L64` telemetry).
- **Container and weight decode:** `glc_uni_core` parses and verifies `.glcu` archives and decodes block-width 16 (`BW16`) and `mixed128` weight blocks on CPU, while `glc_uni_cuda` and `glc_mixed128_gpu` provide the matching CUDA and HIP matrix-vector kernels. On an NVIDIA A100 GPU, the `bw16_gsr64` four-warp vectorized GEMV kernel measured `0.1034 ms`, which is `1.37x` faster than cuBLAS BF16 on the same geometry.
- **Compressed KV-cache decode:** `glc_kv_cache` implements group-32 mixed-precision KV quantization and fused grouped-query attention (GQA) flash-decode in C17 and CUDA. On `Qwen3.8-27B` GQA geometry (`24` query heads, `4` KV heads, head dimension `256`), `K4/V4` measured `0.99175` cosine similarity against FP32 attention (`3.58e-7` maximum fused error) while reducing 262K-context KV storage by `3.56x` (`17.18 GB` to `4.83 GB`).
- **Gated DeltaNet and Eshkol FFI:** `glc_uni_bidec_gdn` provides bidirectional CUDA decode for Gated DeltaNet layers, and `glc_uni_eshkol` exposes zero-Python C17 FFI entry points (`eshkol_glc_uni_gemv_bw16_huff_f64`, `eshkol_glc_uni_rmsnorm_fwht64_f64`, `eshkol_glc_mixed128_linear_f64`, and `eshkol_glc_mixed128_embedding_f64`) aligned with the official **Eshkol v1.4.0-connection** `EshkolKernelAlloc` / `EshkolKernelArena` ABI (`inc/eshkol/runtime_kernels.h`).

## Context Codec v2 (Selenite Clear Tier, Linux CUDA)

GeoRefine Context codec v2 (`bitexact-predictive-context-package-v1`, `BCTX`/`PPCX` frames) backs the bit-exact **`Clear`** tier of the Selenite series. For `Selenite-Qwen3.8-27B-Clear` (formerly `Qwen3.8-27B-GeoRefine-Context`), the complete reference/package storage ratio is **1.530696x** (`55,586,113,293 / 36,314,261,945 bytes`), retaining all BF16 weights, vision, and MTP components without quantization or pruning. The matched Linux runtime distribution is `georefine-context-fast-runtime` **0.1.1+cu129**.

- [Codec source and reproducible build](context-runtime/)
- [Linux release guide and checksums](docs/context-v2-linux-release.md)
- [Measured Linux evidence](proofs/context-linux-v2/summary.json)
- [Selenite-Qwen3.8-27B-Clear weights and runtime downloads](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Clear/tree/v2-linux-20261101)
- [Selenite-Qwen3.8-27B-Abliterated-Clear bit-exact package](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear) (`1.526568x`, `35,840,821,275 bytes`, `1,184/1,184` tensors verified bit-exact, 5-stage Full-BF16 MPOA)
- [Selenite-Qwen4-35B-A3B-Clear bit-exact MoE package](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Clear) (`1.524513x`, `74,549,622,251 bytes`, `1,466/1,466` tensors verified exact, `manifest.json` SHA-256 `77f2b305d30382ee3bb76ad331d9581e2d2ad08991128d1694f4da8f8e50cc7d`)

Blackwell 96GB measured token-generation decode ratios are **1.21x / 1.42x** at 64/128 users; end-to-end aggregate ratios are **1.23x / 1.34x** versus same-engine BF16. Candidate natural MTP is enabled (`spec_k=1`) and reference MTP is disabled (`spec_k=0`). These are combined serving measurements, not isolated codec-only speedups. A100 resident-worker results and slow cold-start/observer limitations are disclosed in the evidence. Metal and Windows are unqualified.

The earlier TBE1.x API and artifacts below remain available under their original name.

## Previous TBE1.x Release Scope (`Qwen3.8-27B-GeoRefine-TBE`)

For `Qwen/Qwen3.8-27B` at upstream revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, the complete TBE1.x bundle ([Qwen3.8-27B-GeoRefine-TBE](https://huggingface.co/Tsotchke-Corporation/Qwen3.8-27B-GeoRefine-TBE)) has `39,832,462,895` encoded tensor bytes versus `55,562,855,904` BF16 tensor bytes (`1.395x` smaller). The independent verifier matched **1,199/1,199** tensors and **10/10** sidecars, checking all parent and bundle shard hashes. The [complete verifier receipt](proofs/qwen38-27b/bit_exact_receipt.json) is in this repository.

An installed `glc-loader` wheel with its bundled SM120 tune ran the model on one NVIDIA RTX PRO 6000 Blackwell Server Edition card. Its `FastSession` path matched the BF16 parent's token IDs on eight fixed text prompts and one synthetic image. Batch-1 decode measured **37.880 versus 28.288 tok/s** (`1.339x`); end-to-end throughput measured **32.314 versus 25.762 tok/s** (`1.254x`). One 128-token text probe measured **68.820 tok/s** with MTP k=5 versus **37.743 tok/s** plain, with identical text and image token sequences in those probes. See the [full runtime result](proofs/qwen38-27b/FASTSESSION_RESULT.json) and linked receipts for the exact conditions and limitations.

The compressed PyTorch reference loader also ran the full model's text and minimal image forwards on Linux CPU. It is a compatibility path and is too slow for practical 27B serving. Fast decode has been measured in this package only on the RTX PRO 6000 SM120. Other NVIDIA GPUs require an explicit tune and their own correctness and speed tests; a fast Metal path for this model has not been verified. The standard `glc-serve` HTTP generation route has a different performance contract from `FastSession`.

## Packages

| Path | Distribution | Purpose |
|---|---|---|
| [`georefine-runtime/`](georefine-runtime/) | `georefine-runtime` 0.1.0 | Unified zero-lock-in plugin & Metal/CUDA codec runtime (`E4M8` Clear + `BW16-Pack6` Facet) for stock vLLM, SGLang, `mlx-lm`, and `transformers` |
| [`upstream/llama_cpp_e4m8_bw16/`](upstream/llama_cpp_e4m8_bw16/) | `llama.cpp` GGML patch kit | Native `GGML_TYPE_Q_E4M8` & `GGML_TYPE_Q_BW16_PACK6` CPU, CUDA, and Metal kernels for `llama.cpp`, Ollama, and LM Studio |
| [`glc-uni-runtime/`](glc-uni-runtime/) | `glc_uni_core` / `glc_uni_cuda` | Standalone C17, CUDA, HIP, and Eshkol v1.4.0-connection decode runtime for `.glcu` (`GLC-UNI1`), `BW16`, `mixed128`, `GDN`, and compressed GLC KV-cache (`Facet` / `Focal` tiers) |
| [`context-runtime/`](context-runtime/) | `georefine-context-fast-runtime` 0.1.1+cu129 | Linux CUDA Context codec v2 source and reproducible build (`Clear` tier) |
| [`release/`](release/) | `glc-loader` 1.1.1 | Portable TBE1.x loader, CUDA FastSession, CPU reference, model tooling (`Qwen3.8-27B-GeoRefine-TBE`) |
| [`release/georefine-verify/`](release/georefine-verify/) | `georefine-verify` 1.1.2 | Independent CPU bit-exact verifier and BF16 exporter |

Install in an isolated environment with the hardware and Python dependencies listed in each package's README. From this source checkout:

```sh
python -m pip install ./release
python -m pip install ./release/georefine-verify
```

For the measured RTX path, use `FastSession.load` with the model bundle's manifest pinned. The full [SM120 example](release/README.md) shows the call; the model repository provides version-pinned wheels, source archives, and checksums. A JIT build needs a CUDA toolkit, C++ compiler, Python headers, and Ninja. The bundled tune is selected only for the measured RTX PRO 6000; other GPU names fail closed until an explicit tune is supplied.

## Verification and Boundaries

The `georefine-verify` package checks the bundle against Qwen's published revision without relying on GeoRefine's serving engine. Runtime receipts in [`proofs/qwen38-27b/`](proofs/qwen38-27b/) retain original receipt digests; only machine-local paths were removed for publication. The eight prompts and one synthetic image establish a narrow runtime result, not a general capability certificate or a claim of equal speed on every device. The model card identifies additional unverified contexts and platforms.

The parent [Qwen3.8-27B model](https://huggingface.co/Qwen/Qwen3.8-27B) is Apache-2.0. Its LICENSE and notice are retained with the encoded model. GeoRefine's source packages are Apache-2.0 as well.

## Predictive BF16 Packages (`Clear` Tier Format)

Predictive packages combine `BCTX` frames with reference-conditioned `PPCX` frames. Readers verify the package inventory, reference dependencies, and tensor hashes. The CUDA loader keeps weight frames compressed and decodes matrices for model operations. Decoder caches live outside the model package.

Verify a package and restore its original checkpoint files:

```bash
python -m scripts.bitexact_predictive_package verify /path/to/package
python -m scripts.bitexact_predictive_package restore /path/to/package /path/to/restored
```

Serve the package through the chat-completions API:

```bash
python -m scripts.serve_bitexact_predictive \
  --package /path/to/package --loader-workers 4 \
  --host 127.0.0.1 --port 8000
```

GPU serving uses CUDA-enabled PyTorch, Triton, Transformers, and Accelerate. The HTTP endpoint also uses FastAPI, Uvicorn, Pillow, and PyAV. Use a separate Python environment for these dependencies. Set `BITEXACT_PREDICTIVE_CACHE_DIR` to choose the external native-build cache location.

The Python interface exposes `load_predictive_model` and `load_predictive_mtp` in `scripts.bitexact_predictive_serving`. The MTP head can be used with `MTPSpeculator` from `scripts.bitexact_context_mtp`.

To generate candidate frames and build a package from a BCTX package, see `python -m scripts.bitexact_predictive_package --help`. Candidate generation checks exact reconstruction and resumes from receipts whose hashes match.

### Blackwell `sm_120` Cold-HBM M = 1 Decode Measurements (7/7 Matrix Classes Faster Than cuBLAS BF16)

Measured on **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, `sm_120`, CUDA 12.9)** with 192 MB L2 cache flushes between iterations (`bi_gemv_m1_tbe2_kernel` + `TBE2::start r==0` fast-path, `BI_TBE2_OPT=1`):

| Matrix Class (`Qwen/Qwen4-35B-A3B`) | Shape (`N x K`) | Bit-Exact | Cold-HBM `M = 1` (GeoRefine vs cuBLAS BF16) | Speedup | Effective BF16 BW |
|---|---|:---:|:---:|:---:|:---:|
| `lm_head.weight` | `248320 x 2048` | **100% exact** | **544.77 us** vs 695.45 us | **1.277x faster** | **1,867.1 GB/s** |
| `linear_attn.in_proj_qkv` (GDN) | `8192 x 2048` | **100% exact** | **41.80 us** vs 50.16 us | **1.200x faster** | **802.8 GB/s** |
| `self_attn.q_proj` (Attention) | `8192 x 2048` | **100% exact** | **40.94 us** vs 50.08 us | **1.223x faster** | **819.6 GB/s** |
| `mlp.experts.gate_up` (8x grouped) | `8192 x 2048` | **100% exact** | **42.18 us** vs 50.33 us | **1.193x faster** | **795.5 GB/s** |
| `mlp.experts.down` (8x grouped) | `16384 x 512` | **100% exact** | **26.59 us** vs 28.98 us | **1.090x faster** | **630.9 GB/s** |
| `mlp.shared.gate_up` (fused) | `1024 x 2048` | **100% exact** | **16.49 us** vs 21.95 us | **1.331x faster** | **254.3 GB/s** |
| `mlp.shared.down` | `2048 x 512` | **100% exact** | **12.26 us** vs 12.73 us | **1.039x faster** | **171.1 GB/s** |

Receipt: `docs/qwen4_35b_a3b_clear_v3_blackwell_bench.json`.

#### 9-Slot Fused Grouped MoE Decode (8 Routed + 1 Shared Expert in 1 Launch)

Fusing the shared expert as the 9th slot of the grouped MoE launch (`bi_gemv_m1_moe_grouped_tbe2_kernel`, `__grid_constant__ BiMoEBatch`, `NW=4`, 0 bytes stack/spill, 0 differing bits vs 9 separate launches) eliminates the standalone shared-expert launch floor on cold-HBM `M = 1` decode:

| Grouped MoE Op (8 Routed + 1 Shared) | Shape (`Slots x N x K`) | Bit-Exact | Cold-HBM `M = 1` (GeoRefine vs cuBLAS BF16) | Speedup vs cuBLAS | Marginal Shared Expert Cost |
|---|---|:---:|:---:|:---:|:---:|
| `mlp.experts+shared.down` (9x fused, `S=1`) | `9 x 2048 x 512` | **100% exact** | **28.63 us** vs 72.51 us | **2.532x faster** | **2.17 us** (5.07x faster vs 11.01 us standalone) |
| `mlp.experts+shared.gate_up` (9x fused, `S=1`) | `9 x 1024 x 2048` | **100% exact** | **41.79 us** vs 93.91 us | **2.247x faster** | **0.73 us** vs 8x `S=2` (3.06 us at matched `S=2`, 4.77x faster vs 14.61 us standalone) |

Receipt: `docs/qwen4_35b_a3b_clear_v4_moe9_blackwell_bench.json`.

