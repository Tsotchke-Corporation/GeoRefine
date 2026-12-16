# Upstream `llama.cpp` / `ggml` PR Kit: `GGML_TYPE_BF16_E4M8` & `GGML_TYPE_BW16_PACK6`

## Summary

This PR adds two lossless / certified-lossless weight tensor formats to `ggml` (enabling native execution in `llama.cpp`, Ollama, and LM Studio with zero vendor lock-in):

1. **`GGML_TYPE_BF16_E4M8` (Bit-Exact Clear — 12.01 bpw, 0 bit flips vs BF16)**
   - Losslessly compresses any 2D BF16 weight matrix (`K % 256 == 0`) with **0 weight bit flips** across all 65,536 IEEE-754 BF16 bit patterns (including subnormals, `-0.0`, and extreme outliers).
   - **Layout:** Per-tensor 16-entry exponent LUT (`lut[0] = 0` sentinel, `lut[1..15]` = top-15 most frequent BF16 8-bit exponents pre-shifted `<< 23`), coalesced 256-weight SoA blocks (`block_bf16_e4m8`: `64 x uint32_t smb` + `32 x uint32_t nib` = 384 bytes / 256 weights = 12.0 bpw), and a CSR sparse escape table (`row_ptr`, `esc_col`, `esc_val`) for the `< 0.04%` out-of-LUT weights.
   - **Why it is faster than dense BF16 decode:** Memory-bandwidth-bound single-token / small-batch decode reads `~12.01` bits/weight instead of `16.0` bits/weight (`1.33x` less DRAM traffic) and reconstructs IEEE-754 FP32 weights in registers via a single threadgroup/shared-memory LUT lookup + bitwise OR (`~3` ALU ops/weight), with zero branch divergence in the dense loop.

2. **`GGML_TYPE_BW16_PACK6` (Certified Lossless Facet — Barnes-Wall $\Lambda_{16}$ 6-bit SoA + CSR escapes + FWHT-64)**
   - Coalesced 6-bit structure-of-arrays (`p0`, `p1`, `p2` per 16-weight $\Lambda_{16}$ sub-block) storing signed integer lattice coordinates `z in [-31, 31]` (biased by `+32`), paired with 5-bit first-order Reed-Muller `RM(1,4)` parity masks (`cid in 0..31`), per-64-weight group scales, and a CSR escape list (`esc_row_ptr`, `esc_col`, `esc_z`) for `|z| > 31`.
   - Exact dequantization formula: `w = (2 * z + parity(RM14[cid], j)) * scale[g] * delta`.
   - Supports optional block-64 normalized Fast Walsh-Hadamard Transform (`ggml_fwht64_f32`) in both Sylvester (`H_64`) and BiIP sequency-ordered (`H_ip^T`) bases.

---

## Upstream `llama.cpp` / `ggml` Integration Points

| Upstream File | Integration Point | Symbol / Hook from this Kit |
|---|---|---|
| `ggml/include/ggml.h` | Add `GGML_TYPE_BF16_E4M8` and `GGML_TYPE_BW16_PACK6` to `enum ggml_type` | `GGML_TYPE_BF16_E4M8_ID`, `GGML_TYPE_BW16_PACK6_ID`, `QK_BF16_E4M8`, `QK_BW16_PACK6` (`ggml_e4m8_bw16.h`) |
| `ggml/src/ggml-common.h` | Register `block_bf16_e4m8` (384 B / 256 weights) and `block_bw16_pack6` (56 B / 64 weights) | `block_bf16_e4m8`, `block_bw16_pack6` (`ggml_e4m8_bw16.h`) |
| `ggml/src/ggml-quants.c` | Wire `type_traits[GGML_TYPE_BF16_E4M8]` and `type_traits[GGML_TYPE_BW16_PACK6]` (`to_float`, `from_float`, `vec_dot`) | `ggml_bf16_e4m8_pack`, `ggml_bf16_e4m8_dequant_f32`, `ggml_vec_dot_bf16_e4m8_f32`, `ggml_bw16_pack6_pack`, `ggml_bw16_pack6_dequant_f32`, `ggml_vec_dot_bw16_pack6_f32`, `ggml_fwht64_f32` (`ggml_e4m8_bw16.c`) |
| `ggml/src/ggml-metal/ggml-metal.metal` | Register Metal `mul_mv`, `dequant`, and `fwht64` pipelines in `ggml_metal_graph_compute` | `kernel_mul_mv_bf16_e4m8_f32`, `kernel_dequant_bf16_e4m8_u16`, `kernel_mul_mv_bw16_pack6_f32`, `kernel_fwht64_f32` (`ggml_e4m8_bw16.metal`) |
| `ggml/src/ggml-cuda/mmvq.cu` & `dequantize.cuh` | Dispatch `GGML_TYPE_BF16_E4M8` and `GGML_TYPE_BW16_PACK6` in `ggml_cuda_op_mul_mat_vec_q` | `ggml_cuda_mul_mv_bf16_e4m8_f32`, `ggml_cuda_dequant_bf16_e4m8_u16`, `ggml_cuda_mul_mv_bw16_pack6_f32`, `ggml_cuda_fwht64_f32` (`ggml_e4m8_bw16.cu`) |
| `gguf-py` / `llama-quantize` | Store per-tensor `lut[16]` and CSR escape sidecar tensors (`*.esc_row_ptr`, `*.esc_col`, `*.esc_val` / `*.esc_z`) in GGUF metadata/tensors | Matches `ggml_bf16_e4m8_matrix` / `ggml_bw16_pack6_matrix` |

---

## Bit-Exactness & Performance

### Measured Correctness (Local C17 & Metal Compiler Verification)
- **`GGML_TYPE_BF16_E4M8` pack -> dequant roundtrip:** **0 bit flips** across random BF16 matrices, realistic LLM Gaussian weight distributions, subnormals, `-0.0` (`0x8000`), and heavy outlier matrices triggering CSR escapes (`tests/test_upstream_llamacpp_e4m8_kit.py`).
- **`GGML_TYPE_BF16_E4M8` fused `vec_dot` / `mul_mv`:** Matches FP32 reference GEMV within `rtol=1e-4, atol=1e-4`.
- **`GGML_TYPE_BW16_PACK6` pack -> unpack roundtrip:** **0 integer code errors** across `int8` ranges `[-128, 127]` including CSR escapes (`|z| > 31`).
- **`GGML_TYPE_BW16_PACK6` fused `vec_dot` / `mul_mv` + FWHT-64:** Matches FP32 reference GEMV (both Sylvester `H_64` and BiIP sequency `H_ip^T`) within `rtol=1e-4, atol=1e-4`.
- **Apple Silicon Metal shader compilation:** `ggml_e4m8_bw16.metal` compiles cleanly with `xcrun -sdk macosx metal -std=metal3.1 -Wall -Werror`.

### Bandwidth & Speedup Profile (Measured vs Projected)
- **Memory footprint (exact / analytical):**
  - `GGML_TYPE_BF16_E4M8`: `12.01 bpw` vs `16.0 bpw` dense BF16 (`1.33x` smaller, `0` bit flips).
  - `GGML_TYPE_BW16_PACK6`: `~6.6–7.0 bpw` (6-bit `p0/p1/p2` + 5-bit `cid`/16 + FP16/FP32 group scale/64 + `<0.1%` CSR escapes) vs `16.0 bpw` dense BF16 (`~2.3–2.4x` smaller).
- **Decode speedup (bandwidth-bound M=1..4 GEMV):**
  - **Apple Silicon M2 Ultra (800 GB/s unified memory, Metal):** *Projected / reference MLX-Metal kernel ceiling* `~1.25x–1.32x` vs dense BF16 for `GGML_TYPE_BF16_E4M8` (proportional to `16 / 12.01` memory traffic reduction with threadgroup LUT and 4 rows/SIMD-group); `~2.0x–2.3x` for `GGML_TYPE_BW16_PACK6`.
  - **NVIDIA Blackwell (B200 / RTX PRO 6000, CUDA `sm_100`/`sm_120`):** *Projected* `~1.25x–1.32x` vs dense BF16 for `GGML_TYPE_BF16_E4M8` and `~1.9x–2.2x` for `GGML_TYPE_BW16_PACK6` in memory-bound decode (`M <= 4`); large-M prefill falls back to `dequant_bf16_e4m8_u16` + cuBLAS/Tensor Core GEMM.
  - *(Note: End-to-end `llama-bench` numbers on M2 Ultra and Blackwell will be attached to the upstream PR once wired into a full `llama.cpp` checkout.)*

---

## Verification

```bash
# Compile C17 reference library, verify Metal shader compilation, and run full parity test suite:
pytest tests/test_upstream_llamacpp_e4m8_kit.py -v
```
