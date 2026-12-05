/*
 * GLC-U (GLC-UNI1) Native Apple Silicon Metal Compute Runtime API
 *
 * Runs fused BW16, BW16-Huff2 (Selenite-Facet), GLC-KV K4/V4/V2, and mixed128
 * (Selenite-Focal) decode kernels natively on Apple Silicon GPUs via Metal.
 */
#ifndef GLC_UNI_METAL_H
#define GLC_UNI_METAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct glc_mtl_ctx glc_mtl_ctx;

typedef struct {
    char     device_name[256];
    uint64_t recommended_working_set_bytes;
    int      has_unified_memory;
} glc_mtl_device_info;

int  glc_mtl_ctx_create(glc_mtl_ctx **out_ctx);
void glc_mtl_ctx_destroy(glc_mtl_ctx *ctx);
int  glc_mtl_ctx_device_info(const glc_mtl_ctx *ctx, glc_mtl_device_info *out_info);

int glc_mtl_bw16_gsr64_gemv(
    glc_mtl_ctx *ctx,
    const int8_t *z_codes,
    const uint8_t *cid,
    const float *scales,
    float delta,
    const float *x,
    float *y,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features
);

int glc_mtl_bw16_huff_gsr64_gemv(
    glc_mtl_ctx *ctx,
    const uint8_t *huff_stream,
    uint32_t stream_len,
    const uint32_t *grp_bit_off,
    const uint16_t *huff_lut,
    const uint8_t *cid,
    const float *scales,
    float delta,
    const float *x,
    float *y,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features
);

int glc_mtl_kv_flash_decode_gqa(
    glc_mtl_ctx *ctx,
    const float *q,
    const uint8_t *k_packed,
    const uint16_t *k_scales_f16,
    const uint8_t *v_packed,
    const uint16_t *v_scales_f16,
    float *out,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t v_bits,
    float sm_scale
);

int glc_mtl_mixed128_gemv(
    glc_mtl_ctx *ctx,
    const uint8_t *data,
    size_t data_bytes,
    const uint8_t *modes,
    size_t modes_bytes,
    const uint32_t *offsets,
    const float *x,
    float *y,
    uint32_t batch,
    uint32_t rows,
    uint32_t cols
);

#ifdef __cplusplus
}
#endif

#endif /* GLC_UNI_METAL_H */
