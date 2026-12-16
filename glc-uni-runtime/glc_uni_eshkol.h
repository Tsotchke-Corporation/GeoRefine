/*
 * GLC-U (GLC-UNI1) <-> Eshkol v1.4.0-connection Native C ABI Bridge
 *
 * Zero-Python, zero-JAX extern "C" entry points matching Eshkol v1.4.0-connection's
 * lib/core/runtime_tensor_quant.cpp tensor element convention (int64_t*
 * carrying IEEE-754 f64 bit patterns) and inc/eshkol/runtime_kernels.h
 * EshkolKernelAlloc allocator ABI for LLVM-generated Eshkol code and
 * semiclassical_qllm runtimes.
 */
#ifndef GLC_UNI_ESHKOL_H
#define GLC_UNI_ESHKOL_H

#include "glc_uni_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Dequantize BW_16 GSR64 canonical-Huffman tensor straight into Eshkol f64 tensor storage. */
GLC_UNI_API int eshkol_glc_uni_dequant_bw16_huff_f64(
    const uint8_t *huff_stream,
    size_t huff_stream_len,
    const uint32_t *grp_bit_off,
    const uint16_t *huff_lut,
    const uint8_t *cid,
    const float *scales,
    float delta,
    int64_t *out_f64_bits,
    uint32_t out_features,
    uint32_t in_features
);

/* Dequantize zero-refusal PALETTE4-ESC BF16 tensor straight into Eshkol f64 tensor storage. */
GLC_UNI_API int eshkol_glc_uni_dequant_palette4_esc_bf16_f64(
    const uint8_t *exp_nibbles,
    const uint8_t *sign_mant,
    const uint8_t *exp_lut15,
    const uint32_t *esc_row_offsets,
    const uint32_t *esc_cols,
    const uint8_t *esc_exps,
    int64_t *out_f64_bits,
    uint32_t out_features,
    uint32_t in_features
);

/* Fused BW_16 Huff2 GEMV operating directly on Eshkol f64 tensor bit buffers (zero dense weights). */
GLC_UNI_API int eshkol_glc_uni_gemv_bw16_huff_f64(
    const uint8_t *huff_stream,
    size_t huff_stream_len,
    const uint32_t *grp_bit_off,
    const uint16_t *huff_lut,
    const uint8_t *cid,
    const float *scales,
    float delta,
    const int64_t *x_f64_bits,
    int64_t *y_f64_bits,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features
);

/* Fused zero-refusal PALETTE4-ESC BF16 GEMV operating directly on Eshkol f64 tensor bit buffers. */
GLC_UNI_API int eshkol_glc_uni_gemv_palette4_esc_bf16_f64(
    const uint8_t *exp_nibbles,
    const uint8_t *sign_mant,
    const uint8_t *exp_lut15,
    const uint32_t *esc_row_offsets,
    const uint32_t *esc_cols,
    const uint8_t *esc_exps,
    const int64_t *x_f64_bits,
    int64_t *y_f64_bits,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features
);

/*
 * Arena allocator callback matching official Eshkol v1.4.0-connection
 * inc/eshkol/runtime_kernels.h (returns storage aligned for any scalar, or NULL;
 * zero bytes are never requested; no kernel retains context). Caller may pass
 * NULL to fall back to scoped malloc scratch freed before return.
 */
#ifndef ESHKOL_RUNTIME_KERNELS_H
typedef void *(*EshkolKernelAlloc)(void *context, size_t bytes);
#endif

/* Fused qLLM Hamilton Quaternion GEMV operating directly on Eshkol f64 tensor bit buffers. */
GLC_UNI_API int eshkol_glc_uni_gemv_quaternion_bf16_f64(
    const uint8_t *const exp_nibbles[4],
    const uint8_t *const sign_mant[4],
    const uint8_t *const exp_lut[4],
    const int64_t *x_f64_bits,
    int64_t *y_f64_bits,
    uint32_t batch,
    uint32_t out_q,
    uint32_t in_q
);

/*
 * Phase 1 Eshkol FFI: Fused RMSNorm + GSR-64 FWHT64 over IEEE-754 f64 bit patterns.
 * Matches Eshkol v1.4.0-connection object ABI v1 (-fno-exceptions, -ffp-contract=off).
 */
GLC_UNI_API int eshkol_glc_uni_rmsnorm_fwht64_f64(
    const int64_t *x_f64_bits,
    const int64_t *norm_w_f64_bits,
    const int8_t *signs_64,
    int64_t *y_f64_bits,
    const uint64_t *dims_2,
    double eps,
    int unit_offset,
    EshkolKernelAlloc alloc_fn,
    void *alloc_ctx
);

/*
 * Phase 1 Eshkol FFI: Fused BW_16 Huff2 + Low-Rank Surgical/Constitutional Residual GEMV
 * over IEEE-754 f64 bit patterns (y = (W_bw16 + lr_scale * U * V^T) * x).
 * dims_3 = {batch, out_features, in_features}.
 */
GLC_UNI_API int eshkol_glc_uni_gemv_bw16_huff_lowrank_f64(
    const uint8_t *huff_stream,
    size_t huff_stream_len,
    const uint32_t *grp_bit_off,
    const uint16_t *huff_lut,
    const uint8_t *cid,
    const float *scales,
    float delta,
    const float *lr_u,
    const float *lr_v,
    uint32_t rank,
    float lr_scale,
    const int64_t *x_f64_bits,
    int64_t *y_f64_bits,
    const uint64_t *dims_3,
    EshkolKernelAlloc alloc_fn,
    void *alloc_ctx
);

/*
 * Eshkol FFI: Native group-128 mixed-ternary linear projection over IEEE-754 f64 bit buffers.
 * Zero-Python, zero-dense-weight path for Selenite (<6.2 GB) mixed128 models in Eshkol v1.4.0-connection.
 * dims_3 = {batch, rows (out_features), cols (in_features)}.
 */
GLC_UNI_API int eshkol_glc_mixed128_linear_f64(
    const uint8_t *payload,
    size_t payload_len,
    const uint8_t *modes,
    const uint32_t *offsets,
    size_t n_tiles,
    unsigned layout,
    const int64_t *x_f64_bits,
    int64_t *y_f64_bits,
    const uint64_t *dims_3,
    EshkolKernelAlloc alloc_fn,
    void *alloc_ctx
);

/*
 * Eshkol FFI: Native group-128 mixed-ternary embedding gather into IEEE-754 f64 bit buffers.
 * dims_3 = {n_tokens, rows (vocab_size), cols (hidden_size)}.
 */
GLC_UNI_API int eshkol_glc_mixed128_embedding_f64(
    const uint8_t *payload,
    size_t payload_len,
    const uint8_t *modes,
    const uint32_t *offsets,
    size_t n_tiles,
    unsigned layout,
    const int64_t *token_ids,
    int64_t *y_f64_bits,
    const uint64_t *dims_3,
    EshkolKernelAlloc alloc_fn,
    void *alloc_ctx
);

#ifdef __cplusplus
}
#endif

#endif /* GLC_UNI_ESHKOL_H */
