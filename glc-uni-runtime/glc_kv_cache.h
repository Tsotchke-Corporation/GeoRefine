/*
 * GLC-KV: Production C17 + CUDA/HIP Paged Mixed-Precision KV-Cache Codec & Fused Flash-Decode
 *
 * Compresses K/V tensors in group-32 blocks:
 *   - K: 4-bit symmetric signed [-7, +7] (2 values/byte) + fp16 scale/group (4.5 bits/elem, 3.56x vs BF16)
 *   - V: 4-bit (4.5 bits/elem) or 2-bit signed [-1, +1] (2.5 bits/elem, 6.4x vs BF16)
 *
 * Fused GQA online-softmax decode computes softmax(Q K^T / sqrt(D)) V directly from
 * compressed K/V buffers in registers without ever materializing BF16 K/V in HBM.
 */
#ifndef GLC_KV_CACHE_H
#define GLC_KV_CACHE_H

#include "glc_uni_core.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GLC_KV_GROUP_SIZE 32u

/* Return packed byte count for one vector of length head_dim (must be multiple of 32). */
static inline size_t glc_kv_packed_bytes(uint32_t head_dim, uint32_t bits) {
    if (bits == 4u) return (size_t)head_dim / 2u;
    if (bits == 2u) return (size_t)head_dim / 4u;
    return 0u;
}

static inline size_t glc_kv_scales_count(uint32_t head_dim) {
    return (size_t)head_dim / (size_t)GLC_KV_GROUP_SIZE;
}

/* Quantize [n_vecs, head_dim] float32 vectors into packed int4/int2 + fp32 scales (stored as fp16 bits). */
GLC_UNI_API int glc_kv_quantize_f32(
    const float *src_f32,
    uint8_t *dst_packed,
    uint16_t *dst_scales_f16,
    uint32_t n_vecs,
    uint32_t head_dim,
    uint32_t bits
);

/* Dequantize [n_vecs, head_dim] packed int4/int2 + fp16 scales back to float32. */
GLC_UNI_API int glc_kv_dequantize_f32(
    const uint8_t *src_packed,
    const uint16_t *src_scales_f16,
    float *dst_f32,
    uint32_t n_vecs,
    uint32_t head_dim,
    uint32_t bits
);

/*
 * CPU C17 reference: Fused online-softmax GQA M=1 decode directly over compressed K/V cache.
 *   q_f32:       [n_q_heads, head_dim]
 *   k_packed:    [seq_len, n_kv_heads, head_dim / 2] (4-bit)
 *   k_scales:    [seq_len, n_kv_heads, head_dim / 32] (fp16 bits)
 *   v_packed:    [seq_len, n_kv_heads, head_dim / (8 / v_bits)]
 *   v_scales:    [seq_len, n_kv_heads, head_dim / 32] (fp16 bits)
 *   out_f32:     [n_q_heads, head_dim]
 */
GLC_UNI_API int glc_kv_flash_decode_gqa_f32(
    const float *q_f32,
    const uint8_t *k_packed,
    const uint16_t *k_scales_f16,
    const uint8_t *v_packed,
    const uint16_t *v_scales_f16,
    float *out_f32,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t v_bits,
    float sm_scale
);

/* CUDA/HIP entry points (compiled in libglc_uni_cuda.so when GLC_UNI_BUILD_CUDA=ON). */
GLC_UNI_API int glc_kv_gpu_quantize_bf16(
    const void *d_src_bf16,
    void *d_dst_packed,
    void *d_dst_scales_f16,
    uint32_t n_vecs,
    uint32_t head_dim,
    uint32_t bits,
    void *stream
);

GLC_UNI_API int glc_kv_gpu_flash_decode_gqa_bf16(
    const void *d_q_bf16,
    const void *d_k_packed,
    const void *d_k_scales_f16,
    const void *d_v_packed,
    const void *d_v_scales_f16,
    void *d_out_bf16,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t v_bits,
    float sm_scale,
    void *stream
);

#ifdef __cplusplus
}
#endif

#endif /* GLC_KV_CACHE_H */
