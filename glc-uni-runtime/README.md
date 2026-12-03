# GLC-UNI1 Native Decode Runtime

`glc-uni-runtime` is the standalone C17, CUDA, AMD ROCm/HIP, Vulkan 1.1 Compute, Apple Metal, and Eshkol v1.4.0 decode runtime for GeoRefine unified containers (`.glcu`, header `GLC-UNI1`) and mixed-precision tensor formats. The library decodes compressed model weights and key-value (KV) caches without requiring a Python runtime or keeping dense BF16 weight copies resident in memory.

## Components

| File | Role |
|---|---|
| `glc_uni_core.h`, `glc_uni_core.c` | C17 container parser, verifier, and CPU decoders for `GLC-UNI1` archives, including block-width 16 (`BW16`) weights |
| `glc_mixed128.c`, `glc_mixed128_word.h` | CPU decoder and word-layout definitions for `mixed128` ternary and sub-byte block weight formats |
| `glc_kv_cache.h`, `glc_kv_cache.c` | Group-32 mixed-precision GLC KV-cache encoder, decoder, and fused grouped-query attention (GQA) decode reference in C17 |
| `glc_uni_eshkol.h`, `glc_uni_eshkol.c` | C17 foreign-function interface (FFI) entry points for Eshkol v1.4.0, including `eshkol_glc_mixed128_linear_f64` and `eshkol_glc_mixed128_embedding_f64` |
| `cuda_hip/glc_uni_kernels.cu`, `cuda_hip/glc_uni_kernels.cuh` | Dual-compile NVIDIA CUDA and AMD ROCm/HIP kernels for `GLC-UNI1`, `BW16` (`bw16_gsr64`), and `BW16-Huff2` decode |
| `cuda_hip/glc_mixed128.cu` | Dual-compile NVIDIA CUDA and AMD ROCm/HIP kernels for `mixed128` matrix-vector decode and fused SwiGLU projections |
| `cuda_hip/glc_kv_cache.cu` | Dual-compile NVIDIA CUDA and AMD ROCm/HIP kernels for fused group-32 mixed-precision GLC KV-cache GQA flash-decode |
| `cuda_hip/glc_uni_bidec_gdn.cu`, `cuda_hip/glc_uni_bidec_gdn.cuh` | Dual-compile NVIDIA CUDA and AMD ROCm/HIP bidirectional decode kernels for Gated DeltaNet (`GDN`) linear-attention layers |
| `vulkan/glc_uni_vulkan.h`, `vulkan/glc_uni_vulkan.c` | Vendor-agnostic Vulkan 1.1 Compute runtime targeting Intel (Arc, Iris Xe, Battlemage), AMD (Linux and Windows), NVIDIA, and Apple Silicon (MoltenVK) |
| `vulkan/shaders/*.comp` | GLSL 450 compute shaders for `bw16_gsr64_gemv`, `bw16_huff_gsr64_gemv`, `glc_kv_flash_decode_gqa`, and `mixed128_gemv` |
| `vulkan/tests/test_vulkan_parity.c` | End-to-end Vulkan Compute numerical parity test suite against C17 reference decoders |
| `metal/glc_uni_metal.h`, `metal/glc_uni_metal.mm`, `metal/glc_uni_metal.metal` | Native Apple Silicon Metal compute runtime and MSL shaders for `bw16_gsr64_gemv`, `bw16_huff_gsr64_gemv`, `glc_kv_flash_decode_gqa`, and `mixed128_gemv` |
| `metal/tests/test_metal_parity.c` | End-to-end Apple Metal numerical parity test suite against C17 reference decoders |
| `CMakeLists.txt` | CMake build configuration for CPU, CUDA, AMD ROCm/HIP, Vulkan 1.1 Compute, and Apple Metal targets |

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

### AMD ROCm / HIP Libraries

```bash
cmake -S glc-uni-runtime -B build-glc-uni-hip \
  -DGLC_UNI_BUILD_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES="gfx90a;gfx942;gfx1030;gfx1100"
cmake --build build-glc-uni-hip -j
```

Enabling `GLC_UNI_BUILD_HIP=ON` requires CMake 3.21 or newer and builds the full AMD GPU kernel suite alongside `libglc_uni_core` using fixed 32-lane sub-warp reductions that run identically on both RDNA (wave32) and CDNA (wave64) GPUs:

- `libglc_mixed128_gpu` (`cuda_hip/glc_mixed128.cu`)
- `libglc_uni_hip` (`cuda_hip/glc_uni_kernels.cu` and `cuda_hip/glc_kv_cache.cu`)
- `libglc_uni_bidec_gdn` (`cuda_hip/glc_uni_bidec_gdn.cu`)

Selecting both `GLC_UNI_BUILD_CUDA=ON` and `GLC_UNI_BUILD_HIP=ON` in the same build directory fails at configuration time.

### Intel, AMD, NVIDIA, and Apple (MoltenVK) Vulkan 1.1 Compute Library

```bash
cmake -S glc-uni-runtime -B build-glc-uni-vulkan \
  -DGLC_UNI_BUILD_VULKAN=ON
cmake --build build-glc-uni-vulkan -j
./build-glc-uni-vulkan/glc_uni_vulkan_parity_test
```

Enabling `GLC_UNI_BUILD_VULKAN=ON` compiles all four GLSL 450 compute shaders (`bw16_gsr64_gemv`, `bw16_huff_gsr64_gemv`, `glc_kv_flash_decode_gqa`, and `mixed128_gemv`) to embedded SPIR-V via `glslangValidator`, builds `libglc_uni_vulkan`, and builds `glc_uni_vulkan_parity_test`. The shaders use portable 32-bit storage-buffer loads and shared-memory reductions with no vendor-specific extensions, running on Intel Arc and Iris Xe GPUs, AMD Radeon and Instinct GPUs, NVIDIA GPUs, and Apple Silicon via MoltenVK.

### Native Apple Silicon Metal Library (macOS)

```bash
cmake -S glc-uni-runtime -B build-glc-uni-metal \
  -DGLC_UNI_BUILD_METAL=ON
cmake --build build-glc-uni-metal -j
./build-glc-uni-metal/glc_uni_metal_parity_test
```

Enabling `GLC_UNI_BUILD_METAL=ON` on macOS embeds `metal/glc_uni_metal.metal` (using native `simd_sum` hardware reductions and unified `MTLResourceStorageModeShared` memory), builds `libglc_uni_metal.dylib`, and builds `glc_uni_metal_parity_test`.

## Measured Kernel Verification

- **BW16 CUDA decode (`bw16_gsr64`):** On an NVIDIA A100 GPU, the four-warp vectorized GEMV kernel measured `0.1034 ms` against cuBLAS BF16 on the same matrix geometry, corresponding to a `1.37x` speedup.
- **GLC KV-cache fused GQA decode (`glc_kv_cache`):** On `Qwen3.8-27B` GQA geometry (`24` query heads, `4` KV heads, head dimension `256`), `K4/V4` quantization measured a maximum fused error of `3.58e-7` relative to dequantized reference decode and a cosine similarity of `0.99175` against FP32 attention, reducing 262K-context KV storage by `3.56x` (`17.18 GB` to `4.83 GB`). Under `K4/V2`, maximum fused error measured `3.87e-7`.
- **AMD ROCm / HIP build verification:** All four GPU source files (`glc_uni_kernels.cu`, `glc_kv_cache.cu`, `glc_uni_bidec_gdn.cu`, and `glc_mixed128.cu`) compiled and linked into shared libraries (`libglc_uni_hip.so`, `libglc_uni_bidec_gdn.so`, `libglc_mixed128_gpu.so`) via `hipcc` for both `gfx90a` (CDNA wave64) and `gfx1030` (RDNA wave32).
- **Vulkan 1.1 Compute parity (`glc_uni_vulkan_parity_test`):** Executed end-to-end on Vulkan 1.3 (`llvmpipe` LLVM 15.0.6) against C17 reference implementations with `4/4 PASS`: `bw16_gsr64_gemv` (`max_abs_err = 4.768e-7`), `bw16_huff_gsr64_gemv` (`max_abs_err = 9.537e-7`), `glc_kv_flash_decode_gqa` (`max_abs_err = 7.451e-8`), and `mixed128_gemv` modes 0/1/2 (`max_abs_err = 5.960e-7`).
- **Apple Silicon Metal parity (`glc_uni_metal_parity_test`):** Executed end-to-end on physical `Apple M2 Ultra` (`144.0 GiB` unified working set) against C17 reference implementations with `4/4 PASS`: `bw16_gsr64_gemv` (`max_abs_err = 4.768e-7`), `bw16_huff_gsr64_gemv` (`max_abs_err = 4.768e-7`), `glc_kv_flash_decode_gqa` (`max_abs_err = 5.960e-8`), and `mixed128_gemv` modes 0/1/2 (`max_abs_err = 7.153e-7`).
- **Eshkol v1.4.0 FFI (`glc_uni_eshkol`):** Host verification of `eshkol_glc_mixed128_linear_f64` measured a maximum absolute error of `3.81e-6`, and `eshkol_glc_mixed128_embedding_f64` measured `0.0` error against the reference decoder.

## License

Apache-2.0. See [../LICENSE](../LICENSE) and [../NOTICE](../NOTICE).
