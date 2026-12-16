# GLC-UNI1 Native Decode Runtime

`glc-uni-runtime` is the standalone C17, CUDA, HIP, and Eshkol v1.4.0-connection decode runtime for GeoRefine unified containers (`.glcu`, header `GLC-UNI1`) and mixed-precision tensor formats. The library decodes compressed model weights and key-value (KV) caches without requiring a Python runtime or keeping dense BF16 weight copies resident in memory.

## Components

| File | Role |
|---|---|
| `glc_uni_core.h`, `glc_uni_core.c` | C17 container parser, verifier, and CPU decoders for `GLC-UNI1` archives, including block-width 16 (`BW16`) weights |
| `glc_mixed128.c`, `glc_mixed128_word.h` | CPU decoder and word-layout definitions for `mixed128` ternary and sub-byte block weight formats |
| `glc_kv_cache.h`, `glc_kv_cache.c` | Group-32 mixed-precision GLC KV-cache encoder, decoder, and fused grouped-query attention (GQA) decode reference in C17 |
| `glc_uni_eshkol.h`, `glc_uni_eshkol.c` | C17 foreign-function interface (FFI) entry points for official Eshkol v1.4.0-connection (`inc/eshkol/runtime_kernels.h` `EshkolKernelAlloc` ABI), including `BW16`, `RMSNorm+FWHT64`, `eshkol_glc_mixed128_linear_f64`, and `eshkol_glc_mixed128_embedding_f64` |
| `cuda_hip/glc_uni_kernels.cu`, `cuda_hip/glc_uni_kernels.cuh` | CUDA kernels for `GLC-UNI1` and `BW16` matrix-vector decode (`bw16_gsr64`) |
| `cuda_hip/glc_mixed128.cu` | CUDA and HIP kernels for `mixed128` matrix-vector decode and fused SwiGLU projections |
| `cuda_hip/glc_kv_cache.cu` | CUDA kernel for fused group-32 mixed-precision GLC KV-cache GQA flash-decode |
| `cuda_hip/glc_uni_bidec_gdn.cu`, `cuda_hip/glc_uni_bidec_gdn.cuh` | CUDA bidirectional decode kernels for Gated DeltaNet (`GDN`) linear-attention layers |
| `CMakeLists.txt` | CMake build configuration for CPU, CUDA, and HIP targets |

## Build Instructions

The C17 core library compiles with strict warnings (`-Wall -Wextra -Werror -ffp-contract=off` on GCC and Clang, or `/W4 /WX /fp:precise` on MSVC) and has no external dependencies beyond the C standard library.

### CPU Shared and Static Libraries

```bash
cmake -S glc-uni-runtime -B build-glc-uni \
  -DGLC_UNI_BUILD_SHARED=ON \
  -DGLC_UNI_BUILD_STATIC=ON
cmake --build build-glc-uni -j
```

This build produces `libglc_uni_core` (shared) and `libglc_uni_core_static` (static).

### NVIDIA CUDA Libraries

```bash
cmake -S glc-uni-runtime -B build-glc-uni-cuda \
  -DGLC_UNI_BUILD_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120"
cmake --build build-glc-uni-cuda -j
```

Enabling `GLC_UNI_BUILD_CUDA=ON` builds three additional shared libraries alongside `libglc_uni_core`.

- `libglc_mixed128_gpu` (`cuda_hip/glc_mixed128.cu`)
- `libglc_uni_cuda` (`cuda_hip/glc_uni_kernels.cu` and `cuda_hip/glc_kv_cache.cu`)
- `libglc_uni_bidec_gdn` (`cuda_hip/glc_uni_bidec_gdn.cu`)

### AMD HIP Library

```bash
cmake -S glc-uni-runtime -B build-glc-uni-hip \
  -DGLC_UNI_BUILD_HIP=ON
cmake --build build-glc-uni-hip -j
```

Enabling `GLC_UNI_BUILD_HIP=ON` requires CMake 3.21 or newer and builds `libglc_mixed128_gpu` for HIP targets. Selecting both `GLC_UNI_BUILD_CUDA=ON` and `GLC_UNI_BUILD_HIP=ON` in the same build directory fails at configuration time.

## Measured Kernel Verification

- **BW16 CUDA decode (`bw16_gsr64`):** On an NVIDIA A100 GPU, the four-warp vectorized GEMV kernel measured `0.1034 ms` against cuBLAS BF16 on the same matrix geometry, corresponding to a `1.37x` speedup.
- **GLC KV-cache fused GQA decode (`glc_kv_cache`):** On `Qwen3.8-27B` GQA geometry (`24` query heads, `4` KV heads, head dimension `256`), `K4/V4` quantization measured a maximum fused error of `3.58e-7` relative to dequantized reference decode and a cosine similarity of `0.99175` against FP32 attention, reducing 262K-context KV storage by `3.56x` (`17.18 GB` to `4.83 GB`). Under `K4/V2`, maximum fused error measured `3.87e-7`.
- **Eshkol v1.4.0-connection FFI (`glc_uni_eshkol`):** Header coexistence and `EshkolKernelArena` / `EshkolKernelAlloc(void *context, size_t bytes)` ABI verified under `-O3 -std=c17 -Wall -Wextra -Werror -ffp-contract=off` against official `Eshkol v1.4.0-connection` `inc/eshkol/runtime_kernels.h` in both include orders (`eshkol_glc_uni_rmsnorm_fwht64_f64` orthogonality error `9.82e-5`); host verification of `eshkol_glc_mixed128_linear_f64` measured a maximum absolute error of `3.81e-6`, and `eshkol_glc_mixed128_embedding_f64` measured `0.0` error against the reference decoder.

## License

Apache-2.0. See [../LICENSE](../LICENSE) and [../NOTICE](../NOTICE).
