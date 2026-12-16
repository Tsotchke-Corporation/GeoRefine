# GeoRefine v1.2.0 Release Guide (GLC-UNI1 Runtime)

GeoRefine v1.2.0 adds the standalone C17, CUDA, HIP, and Eshkol v1.4.0-connection decode runtime in [`glc-uni-runtime/`](../glc-uni-runtime/) for unified GeoRefine containers (`.glcu`, header `GLC-UNI1`), mixed-precision weight decoding, and compressed key-value (KV) cache attention.

## Runtime Architecture

The runtime separates container parsing, weight decoding, KV-cache quantization, and linear-attention kernels into independent shared libraries with no Python runtime requirement.

| Target | Source Files | Function |
|---|---|---|
| `glc_uni_core` | `glc_uni_core.c`, `glc_uni_eshkol.c`, `glc_mixed128.c`, `glc_kv_cache.c` | C17 `.glcu` container parser, verifier, `BW16` and `mixed128` CPU decoders, group-32 KV-cache reference, and Eshkol v1.4.0-connection FFI |
| `glc_uni_cuda` | `cuda_hip/glc_uni_kernels.cu`, `cuda_hip/glc_kv_cache.cu` | CUDA `BW16` matrix-vector decode (`bw16_gsr64`) and fused group-32 GLC KV-cache GQA flash-decode |
| `glc_mixed128_gpu` | `cuda_hip/glc_mixed128.cu` | CUDA and HIP `mixed128` matrix-vector decode and fused SwiGLU projection kernels |
| `glc_uni_bidec_gdn` | `cuda_hip/glc_uni_bidec_gdn.cu` | CUDA bidirectional decode kernels for Gated DeltaNet (`GDN`) linear-attention layers |

## Verified Reference Artifact

`Selenite-Qwen3.8-27B-Facet` is the reference multimodal `.glcu` archive verified against this runtime.

| Metric | Measured Value |
|---|---|
| Parent checkpoint | `Qwen/Qwen3.8-27B` (`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`) |
| Archive size | `20,943,842,243 bytes` (`20.944 GB`) against `54,713,457,120 bytes` (`54.713 GB`) in BF16 (`2.6124x` smaller, `5.47 bits per weight`) |
| Roundtrip verification | `1,184 of 1,184` tensors bit-exact in `640.24 s` (`400` BW16 language, `451` uncompressed language, `333` uncompressed vision) |
| SAE preservation gate | `63 of 63` layers passed (`L1` through `L63 >= 0.975`, `L64` telemetry) |
| Bundle SHA-256 | `d0f82755b126a09cb42d15780c842bfd4ed8bd58a9ba90c165509a6edbaa8052` |
| Container SHA-256 | `b9395c288199fc6c24624fe2c7238b2cc99f54f07fc6c1ba06ce9c3f818eeb85` |
| Index SHA-256 | `4fab1c0e2eecb721e96323687989fedd2be40f77eabe25f0845b3cb0d2511272` |

Full receipts are stored in [`proofs/selenite-qwen38-27b-facet/`](../proofs/selenite-qwen38-27b-facet/).

## Selenite Release Tiers

Tsotchke Corporation publishes compressed models under the naming convention `Selenite-{Parent}-{Tier}`:

- `Clear`: Bit-exact lossless restoration of the parent model via GeoRefine Context codec v2 (`BCTX`/`PPCX`) ([Selenite-Qwen3.8-27B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Clear), `36.314 GB`, `1.530696x` smaller; [Selenite-Qwen3.8-27B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear), `36.320 GB`, `1.530448x` smaller).
- `Facet`: `63 of 63` FP32 SAE-certified and formally witnessed `.glcu` (`BW16`) compression ([Selenite-Qwen3.8-27B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet), `20.944 GB`, `2.6124x` smaller).
- `Focal`: Compact, surgically weakpoint-repaired, and constitutionally aligned checkpoint targeting local and edge hardware (`.glcu` `mixed128`).
- `Prism`: Native non-Euclidean mixed-curvature `qLLM` architecture.

The earlier TBE1.x bit-exact release remains preserved under its original name [Qwen3.8-27B-GeoRefine-TBE](https://huggingface.co/Tsotchke-Corporation/Qwen3.8-27B-GeoRefine-TBE).

## Build and Verification

See [`glc-uni-runtime/README.md`](../glc-uni-runtime/README.md) for CMake commands for CPU, NVIDIA CUDA, and AMD HIP targets and measured kernel verification results.
