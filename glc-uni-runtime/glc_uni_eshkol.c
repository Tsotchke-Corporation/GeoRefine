/*
 * GLC-U (GLC-UNI1) <-> Eshkol v1.4.0-connection Native C ABI Bridge Implementation
 * ISO C17, zero external dependencies, matches lib/core/runtime_tensor_quant.cpp
 * and inc/eshkol/runtime_kernels.h.
 */
#include "glc_uni_eshkol.h"

#include <stdlib.h>
#include <string.h>

static inline double bits_to_f64(int64_t bits) {
    double v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static inline int64_t f64_to_bits(double v) {
    int64_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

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
) {
    if (!out_f64_bits || out_features == 0u || in_features == 0u) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    const size_t n = (size_t)out_features * (size_t)in_features;
    float *tmp = (float *)malloc(n * sizeof(float));
    if (!tmp) return GLC_UNI_ERR_OOM;

    int rc = glc_uni_bw16_huff_dequant_f32(
        huff_stream, huff_stream_len, grp_bit_off, huff_lut,
        cid, scales, delta, tmp, out_features, in_features
    );
    if (rc == GLC_UNI_OK) {
        for (size_t i = 0; i < n; ++i) {
            out_f64_bits[i] = f64_to_bits((double)tmp[i]);
        }
    }
    free(tmp);
    return rc;
}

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
) {
    if (!out_f64_bits || out_features == 0u || in_features == 0u) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    const size_t n = (size_t)out_features * (size_t)in_features;
    float *tmp = (float *)malloc(n * sizeof(float));
    if (!tmp) return GLC_UNI_ERR_OOM;

    int rc = glc_uni_palette4_esc_bf16_dequant_f32(
        exp_nibbles, sign_mant, exp_lut15, esc_row_offsets,
        esc_cols, esc_exps, tmp, out_features, in_features
    );
    if (rc == GLC_UNI_OK) {
        for (size_t i = 0; i < n; ++i) {
            out_f64_bits[i] = f64_to_bits((double)tmp[i]);
        }
    }
    free(tmp);
    return rc;
}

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
) {
    if (!x_f64_bits || !y_f64_bits || batch == 0u || out_features == 0u || in_features == 0u) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    const size_t nx = (size_t)batch * (size_t)in_features;
    const size_t ny = (size_t)batch * (size_t)out_features;
    float *xf = (float *)malloc(nx * sizeof(float));
    float *yf = (float *)malloc(ny * sizeof(float));
    if (!xf || !yf) {
        free(xf);
        free(yf);
        return GLC_UNI_ERR_OOM;
    }
    for (size_t i = 0; i < nx; ++i) xf[i] = (float)bits_to_f64(x_f64_bits[i]);

    int rc = glc_uni_fused_gemv_bw16_huff_gsr64(
        huff_stream, huff_stream_len, grp_bit_off, huff_lut,
        cid, scales, delta, xf, yf, batch, out_features, in_features
    );
    if (rc == GLC_UNI_OK) {
        for (size_t i = 0; i < ny; ++i) y_f64_bits[i] = f64_to_bits((double)yf[i]);
    }
    free(xf);
    free(yf);
    return rc;
}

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
) {
    if (!x_f64_bits || !y_f64_bits || batch == 0u || out_features == 0u || in_features == 0u) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    const size_t nx = (size_t)batch * (size_t)in_features;
    const size_t ny = (size_t)batch * (size_t)out_features;
    float *xf = (float *)malloc(nx * sizeof(float));
    float *yf = (float *)malloc(ny * sizeof(float));
    if (!xf || !yf) {
        free(xf);
        free(yf);
        return GLC_UNI_ERR_OOM;
    }
    for (size_t i = 0; i < nx; ++i) xf[i] = (float)bits_to_f64(x_f64_bits[i]);

    int rc = glc_uni_fused_gemv_palette4_esc_bf16(
        exp_nibbles, sign_mant, exp_lut15, esc_row_offsets,
        esc_cols, esc_exps, xf, yf, batch, out_features, in_features
    );
    if (rc == GLC_UNI_OK) {
        for (size_t i = 0; i < ny; ++i) y_f64_bits[i] = f64_to_bits((double)yf[i]);
    }
    free(xf);
    free(yf);
    return rc;
}

GLC_UNI_API int eshkol_glc_uni_gemv_quaternion_bf16_f64(
    const uint8_t *const exp_nibbles[4],
    const uint8_t *const sign_mant[4],
    const uint8_t *const exp_lut[4],
    const int64_t *x_f64_bits,
    int64_t *y_f64_bits,
    uint32_t batch,
    uint32_t out_q,
    uint32_t in_q
) {
    if (!x_f64_bits || !y_f64_bits || batch == 0u || out_q == 0u || in_q == 0u) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    const size_t nx = (size_t)batch * (size_t)in_q * 4u;
    const size_t ny = (size_t)batch * (size_t)out_q * 4u;
    float *xf = (float *)malloc(nx * sizeof(float));
    float *yf = (float *)malloc(ny * sizeof(float));
    if (!xf || !yf) {
        free(xf);
        free(yf);
        return GLC_UNI_ERR_OOM;
    }
    for (size_t i = 0; i < nx; ++i) xf[i] = (float)bits_to_f64(x_f64_bits[i]);

    int rc = glc_uni_fused_gemv_quaternion_bf16_palette4(
        exp_nibbles, sign_mant, exp_lut, xf, yf, batch, out_q, in_q
    );
    if (rc == GLC_UNI_OK) {
        for (size_t i = 0; i < ny; ++i) y_f64_bits[i] = f64_to_bits((double)yf[i]);
    }
    free(xf);
    free(yf);
    return rc;
}

static inline void *eshkol_scratch_alloc(EshkolKernelAlloc alloc_fn, void *alloc_ctx, size_t bytes, int *used_malloc) {
    if (alloc_fn) {
        *used_malloc = 0;
        return alloc_fn(alloc_ctx, bytes);
    }
    *used_malloc = 1;
    return malloc(bytes);
}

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
) {
    if (!x_f64_bits || !y_f64_bits || !dims_2) return GLC_UNI_ERR_INVALID_ARG;
    uint32_t batch = (uint32_t)dims_2[0];
    uint32_t hidden_dim = (uint32_t)dims_2[1];
    if (batch == 0u || hidden_dim == 0u || (hidden_dim & 63u) != 0u) return GLC_UNI_ERR_INVALID_ARG;

    const size_t n = (size_t)batch * (size_t)hidden_dim;
    int um_x = 0, um_y = 0, um_w = 0;
    float *xf = (float *)eshkol_scratch_alloc(alloc_fn, alloc_ctx, n * sizeof(float), &um_x);
    float *yf = (float *)eshkol_scratch_alloc(alloc_fn, alloc_ctx, n * sizeof(float), &um_y);
    float *wf = norm_w_f64_bits
        ? (float *)eshkol_scratch_alloc(alloc_fn, alloc_ctx, (size_t)hidden_dim * sizeof(float), &um_w)
        : NULL;
    if (!xf || !yf || (norm_w_f64_bits && !wf)) {
        if (um_x) free(xf);
        if (um_y) free(yf);
        if (um_w) free(wf);
        return GLC_UNI_ERR_OOM;
    }
    for (size_t i = 0; i < n; ++i) xf[i] = (float)bits_to_f64(x_f64_bits[i]);
    if (wf) {
        for (uint32_t j = 0; j < hidden_dim; ++j) wf[j] = (float)bits_to_f64(norm_w_f64_bits[j]);
    }

    int rc = glc_uni_rmsnorm_fwht64_f32(xf, wf, signs_64, yf, batch, hidden_dim, (float)eps, unit_offset);
    if (rc == GLC_UNI_OK) {
        for (size_t i = 0; i < n; ++i) y_f64_bits[i] = f64_to_bits((double)yf[i]);
    }
    if (um_x) free(xf);
    if (um_y) free(yf);
    if (um_w) free(wf);
    return rc;
}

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
) {
    if (!x_f64_bits || !y_f64_bits || !dims_3) return GLC_UNI_ERR_INVALID_ARG;
    uint32_t batch = (uint32_t)dims_3[0];
    uint32_t out_features = (uint32_t)dims_3[1];
    uint32_t in_features = (uint32_t)dims_3[2];
    if (batch == 0u || out_features == 0u || in_features == 0u) return GLC_UNI_ERR_INVALID_ARG;

    const size_t nx = (size_t)batch * (size_t)in_features;
    const size_t ny = (size_t)batch * (size_t)out_features;
    int um_x = 0, um_y = 0;
    float *xf = (float *)eshkol_scratch_alloc(alloc_fn, alloc_ctx, nx * sizeof(float), &um_x);
    float *yf = (float *)eshkol_scratch_alloc(alloc_fn, alloc_ctx, ny * sizeof(float), &um_y);
    if (!xf || !yf) {
        if (um_x) free(xf);
        if (um_y) free(yf);
        return GLC_UNI_ERR_OOM;
    }
    for (size_t i = 0; i < nx; ++i) xf[i] = (float)bits_to_f64(x_f64_bits[i]);

    int rc = glc_uni_fused_gemv_bw16_huff_gsr64_lowrank(
        huff_stream, huff_stream_len, grp_bit_off, huff_lut, cid, scales, delta,
        lr_u, lr_v, rank, lr_scale, xf, yf, batch, out_features, in_features
    );
    if (rc == GLC_UNI_OK) {
        for (size_t i = 0; i < ny; ++i) y_f64_bits[i] = f64_to_bits((double)yf[i]);
    }
    if (um_x) free(xf);
    if (um_y) free(yf);
    return rc;
}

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
) {
    if (!payload || !modes || !offsets || !x_f64_bits || !y_f64_bits || !dims_3) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    const size_t batch = (size_t)dims_3[0];
    const uint32_t rows = (uint32_t)dims_3[1];
    const uint32_t cols = (uint32_t)dims_3[2];
    if (batch == 0u || rows == 0u || cols == 0u) return GLC_UNI_ERR_INVALID_ARG;

    const size_t nx = batch * (size_t)cols;
    const size_t ny = batch * (size_t)rows;
    int um_x = 0, um_y = 0;
    float *xf = (float *)eshkol_scratch_alloc(alloc_fn, alloc_ctx, nx * sizeof(float), &um_x);
    float *yf = (float *)eshkol_scratch_alloc(alloc_fn, alloc_ctx, ny * sizeof(float), &um_y);
    if (!xf || !yf) {
        if (um_x) free(xf);
        if (um_y) free(yf);
        return GLC_UNI_ERR_OOM;
    }
    for (size_t i = 0; i < nx; ++i) xf[i] = (float)bits_to_f64(x_f64_bits[i]);

    int rc = glc_mixed128_linear(
        payload, payload_len, modes, offsets, n_tiles, rows, cols, layout, xf, batch, yf
    );
    if (rc == GLC_UNI_OK) {
        for (size_t i = 0; i < ny; ++i) y_f64_bits[i] = f64_to_bits((double)yf[i]);
    }
    if (um_x) free(xf);
    if (um_y) free(yf);
    return rc;
}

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
) {
    if (!payload || !modes || !offsets || !token_ids || !y_f64_bits || !dims_3) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    const size_t n_tokens = (size_t)dims_3[0];
    const uint32_t rows = (uint32_t)dims_3[1];
    const uint32_t cols = (uint32_t)dims_3[2];
    if (n_tokens == 0u || rows == 0u || cols == 0u) return GLC_UNI_ERR_INVALID_ARG;

    const size_t ny = n_tokens * (size_t)cols;
    int um_y = 0;
    float *yf = (float *)eshkol_scratch_alloc(alloc_fn, alloc_ctx, ny * sizeof(float), &um_y);
    if (!yf) return GLC_UNI_ERR_OOM;

    int rc = glc_mixed128_embedding(
        payload, payload_len, modes, offsets, n_tiles, rows, cols, layout, token_ids, n_tokens, yf
    );
    if (rc == GLC_UNI_OK) {
        for (size_t i = 0; i < ny; ++i) y_f64_bits[i] = f64_to_bits((double)yf[i]);
    }
    if (um_y) free(yf);
    return rc;
}
