/*
 * GLC-U (GLC-UNI1) Vendor-Agnostic Vulkan 1.1 Compute Runtime API
 *
 * Runs fused BW16, BW16-Huff2 (Selenite-Facet), GLC-KV K4/V4/V2, and mixed128
 * (Selenite-Focal) decode kernels natively on Intel (Arc / Iris Xe / Battlemage),
 * AMD (RDNA / CDNA on Linux & Windows), NVIDIA, and Apple Silicon (MoltenVK).
 */
#ifndef GLC_UNI_VULKAN_H
#define GLC_UNI_VULKAN_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
  #define GLC_VK_API __declspec(dllexport)
#else
  #define GLC_VK_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct glc_vk_ctx glc_vk_ctx;

typedef struct {
    char     device_name[256];
    uint32_t vendor_id;      /* 0x8086 Intel, 0x1002 AMD, 0x10DE NVIDIA, 0x106B Apple */
    uint32_t device_type;    /* VkPhysicalDeviceType */
    uint32_t api_version;
} glc_vk_device_info;

/* Create a Vulkan compute context (device_index < 0 auto-selects best GPU). */
GLC_VK_API int glc_vk_ctx_create(int device_index, glc_vk_ctx **out_ctx);
GLC_VK_API void glc_vk_ctx_destroy(glc_vk_ctx *ctx);
GLC_VK_API int glc_vk_ctx_device_info(const glc_vk_ctx *ctx, glc_vk_device_info *out_info);

/* Fused BW16 GSR-64 GEMV (host-visible staging dispatch; y = W_bw16 * x). */
GLC_VK_API int glc_vk_bw16_gsr64_gemv(
    glc_vk_ctx *ctx,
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

/* Fused BW16-Huff2 GSR-64 Decode GEMV (Selenite-Facet .glcu format). */
GLC_VK_API int glc_vk_bw16_huff_gsr64_gemv(
    glc_vk_ctx *ctx,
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

/* Fused GLC-KV K4/V4 (or K4/V2) GQA M=1 Flash-Decode. */
GLC_VK_API int glc_vk_kv_flash_decode_gqa(
    glc_vk_ctx *ctx,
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

/* Fused mixed128 3-mode ternary Decode GEMV (Selenite-Focal format). */
GLC_VK_API int glc_vk_mixed128_gemv(
    glc_vk_ctx *ctx,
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

#endif /* GLC_UNI_VULKAN_H */
