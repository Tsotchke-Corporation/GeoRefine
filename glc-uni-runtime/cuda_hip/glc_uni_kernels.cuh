/*
 * GLC-U (GLC-UNI1) Single-Source Portable CUDA & AMD ROCm/HIP Header
 *
 * Compiles identically on:
 *   - Linux & Windows NVIDIA CUDA (nvcc, sm_80 / sm_89 / sm_90 / sm_100, MSVC or GCC)
 *   - Linux & Windows AMD ROCm/HIP (hipcc, gfx90a / gfx942 / gfx1100)
 */
#ifndef GLC_UNI_CUDA_HIP_CUH
#define GLC_UNI_CUDA_HIP_CUH

#include <stdint.h>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  #include <hip/hip_runtime.h>
  #define GLC_GPU_STREAM_T hipStream_t
  /* Fixed 32-lane sub-warp width runs identically on AMD RDNA (wave32) and CDNA (wave64). */
  #define GLC_GPU_WARP_SIZE 32
  #define GLC_SHFL_DOWN(val, offset) __shfl_down((val), (offset), 32)
  #define GLC_SHFL_XOR(val, offset)  __shfl_xor((val), (offset), 32)
  #define GLC_GPU_GET_LAST_ERROR()   hipGetLastError()
  #define GLC_GPU_SUCCESS            hipSuccess
#else
  #include <cuda_runtime.h>
  #define GLC_GPU_STREAM_T cudaStream_t
  #define GLC_GPU_WARP_SIZE 32
  #define GLC_SHFL_DOWN(val, offset) __shfl_down_sync(0xFFFFFFFFu, (val), (offset))
  #define GLC_SHFL_XOR(val, offset)  __shfl_xor_sync(0xFFFFFFFFu, (val), (offset))
  #define GLC_GPU_GET_LAST_ERROR()   cudaGetLastError()
  #define GLC_GPU_SUCCESS            cudaSuccess
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
  #define GLC_GPU_EXPORT __declspec(dllexport)
#else
  #define GLC_GPU_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Mixed group-128 package v1, using directory planes admitted by the C17
 * validator. Inputs and outputs reside on device, on the supplied stream. */
GLC_GPU_EXPORT int glc_mixed128_gpu(
    const uint8_t *data, const uint8_t *modes, const uint32_t *offsets,
    uint32_t rows, uint32_t cols, unsigned layout, const void *input,
    size_t count, float *out, int embedding, GLC_GPU_STREAM_T stream);

/* Fast GPU dequantization of a single mixed128 matrix to BF16 (uint16_t)
 * for Tensor Core prefill GEMM (batch >= 16). */
GLC_GPU_EXPORT int glc_mixed128_gpu_dequant_bf16(
    const uint8_t *data, const uint8_t *modes, const uint32_t *offsets,
    uint32_t rows, uint32_t cols, unsigned layout, uint16_t *out_bf16,
    GLC_GPU_STREAM_T stream);

GLC_GPU_EXPORT int glc_uni_gpu_launch_palette4_bf16_gemv(
    const uint8_t *d_exp_nibbles,
    const uint8_t *d_sign_mant,
    const uint8_t *d_exp_lut,
    const float *d_x,
    float *d_y,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features,
    GLC_GPU_STREAM_T stream
);

GLC_GPU_EXPORT int glc_uni_gpu_launch_bw16_gsr64_gemv(
    const int8_t *d_z_codes,
    const uint8_t *d_cid,
    const float *d_scales,
    float delta,
    const float *d_x,
    float *d_y,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features,
    GLC_GPU_STREAM_T stream
);

GLC_GPU_EXPORT int glc_uni_gpu_launch_quaternion_bf16_gemv(
    const uint8_t *d_en_all,
    const uint8_t *d_sm_all,
    const uint8_t *d_lut_all,
    const float *d_x,
    float *d_y,
    uint32_t batch,
    uint32_t out_q,
    uint32_t in_q,
    GLC_GPU_STREAM_T stream
);

GLC_GPU_EXPORT int glc_uni_gpu_launch_palette4_esc_bf16_gemv(
    const uint8_t *d_exp_nibbles,
    const uint8_t *d_sign_mant,
    const uint8_t *d_exp_lut15,
    const uint32_t *d_esc_row_offsets,
    const uint32_t *d_esc_cols,
    const uint8_t *d_esc_exps,
    const float *d_x,
    float *d_y,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features,
    GLC_GPU_STREAM_T stream
);

GLC_GPU_EXPORT int glc_uni_gpu_launch_bw16_huff_gsr64_gemv(
    const uint8_t *d_huff_stream,
    uint32_t stream_len,
    const uint32_t *d_grp_bit_off,
    const uint16_t *d_huff_lut,
    const uint8_t *d_cid,
    const float *d_scales,
    float delta,
    const float *d_x,
    float *d_y,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features,
    GLC_GPU_STREAM_T stream
);

/*
 * Phase 1 (F1): Fused RMSNorm + GSR-64 FWHT64 on device (BF16 stored as uint16_t bit-patterns).
 * Eliminates an entire VRAM pass per layer before BW16-Huff2 projections.
 */
GLC_GPU_EXPORT int glc_uni_gpu_launch_rmsnorm_fwht64_bf16(
    const uint16_t *d_x_bf16,
    const uint16_t *d_norm_w_bf16,
    const int8_t *d_signs_64,
    uint16_t *d_y_bf16,
    uint32_t batch,
    uint32_t hidden_dim,
    float eps,
    int unit_offset,
    GLC_GPU_STREAM_T stream
);

/*
 * Phase 1 (F1): Deterministic Split-K (SPLIT_K=8, NO atomicAdd -> G3a-BI batch invariant)
 * Warp-Specialized BW16-Huff2 Decode GEMV (M=1..4) with BF16 activations and optional
 * fused low-rank surgical/constitutional residual epilogue: y = (W_bw16 + lr_scale * U * V^T) * x.
 *   d_splitk_buf : float32 workspace of size [batch * out_features * 8] (caller-owned)
 *   d_lr_tmp     : float32 workspace of size [batch * rank] (may be NULL when rank == 0)
 */
GLC_GPU_EXPORT int glc_uni_gpu_launch_bw16_huff_splitk_lowrank_bf16_gemv(
    const uint8_t *d_huff_stream,
    uint32_t stream_len,
    const uint32_t *d_grp_bit_off,
    const uint16_t *d_huff_lut,
    const uint8_t *d_cid,
    const float *d_scales,
    float delta,
    const float *d_lr_u,
    const float *d_lr_v,
    uint32_t rank,
    float lr_scale,
    const uint16_t *d_x_bf16,
    uint16_t *d_y_bf16,
    float *d_splitk_buf,
    float *d_lr_tmp,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features,
    GLC_GPU_STREAM_T stream
);

/*
 * Phase 1 (F1): Fused Dequant-to-Shared-Memory Tiled GEMM (M >= 8, Prefill & Batching)
 * with fixed K-tile reduction order (G3a-BI batch-invariant) and optional low-rank epilogue.
 */
GLC_GPU_EXPORT int glc_uni_gpu_launch_bw16_huff_tiled_bf16_gemm(
    const uint8_t *d_huff_stream,
    uint32_t stream_len,
    const uint32_t *d_grp_bit_off,
    const uint16_t *d_huff_lut,
    const uint8_t *d_cid,
    const float *d_scales,
    float delta,
    const uint16_t *d_x_bf16,
    uint16_t *d_y_bf16,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features,
    GLC_GPU_STREAM_T stream
);

/*
 * Phase 1 (F1): Compressed Embedding Row-Decode directly from BW16-Huff2 storage into BF16.
 */
GLC_GPU_EXPORT int glc_uni_gpu_launch_bw16_huff_embed_row_bf16(
    const uint8_t *d_huff_stream,
    uint32_t stream_len,
    const uint32_t *d_grp_bit_off,
    const uint16_t *d_huff_lut,
    const uint8_t *d_cid,
    const float *d_scales,
    float delta,
    const uint32_t *d_token_ids,
    uint32_t n_tokens,
    uint32_t vocab_size,
    uint32_t hidden_dim,
    uint16_t *d_out_bf16,
    GLC_GPU_STREAM_T stream
);

GLC_GPU_EXPORT int glc_mixed128_gpu_dequant_bf16(
    const uint8_t *data,
    const uint8_t *modes,
    const uint32_t *offsets,
    uint32_t rows,
    uint32_t cols,
    unsigned layout,
    uint16_t *out_bf16,
    GLC_GPU_STREAM_T stream
);

GLC_GPU_EXPORT int glc_mixed128_gpu_linear_bf16(
    const uint8_t *data,
    const uint8_t *modes,
    const uint32_t *offsets,
    uint32_t rows,
    uint32_t cols,
    unsigned layout,
    const uint16_t *x_bf16,
    size_t count,
    uint16_t *out_bf16,
    GLC_GPU_STREAM_T stream
);

GLC_GPU_EXPORT int glc_mixed128_gpu_swiglu_bf16(
    const uint8_t *gate_data,
    const uint8_t *gate_modes,
    const uint32_t *gate_offsets,
    unsigned gate_layout,
    const uint8_t *up_data,
    const uint8_t *up_modes,
    const uint32_t *up_offsets,
    unsigned up_layout,
    uint32_t rows,
    uint32_t cols,
    const uint16_t *x_bf16,
    size_t count,
    uint16_t *out_bf16,
    GLC_GPU_STREAM_T stream
);

#ifdef __cplusplus
}
#endif

#endif /* GLC_UNI_CUDA_HIP_CUH */
