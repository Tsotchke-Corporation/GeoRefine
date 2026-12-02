/*
 * GLC-KV: Production C17 Group-32 Mixed-Precision KV-Cache Codec & Fused GQA Online-Softmax Decode
 */
#include "glc_kv_cache.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x03FFu;
    uint32_t out;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            float v = ldexpf((float)mant, -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

GLC_UNI_API int glc_kv_quantize_f32(
    const float *src_f32,
    uint8_t *dst_packed,
    uint16_t *dst_scales_f16,
    uint32_t n_vecs,
    uint32_t head_dim,
    uint32_t bits
) {
    if (!src_f32 || !dst_packed || !dst_scales_f16) return GLC_UNI_ERR_INVALID_ARG;
    if (head_dim == 0u || (head_dim % GLC_KV_GROUP_SIZE) != 0u) return GLC_UNI_ERR_INVALID_ARG;
    if (bits != 4u && bits != 2u) return GLC_UNI_ERR_INVALID_ARG;

    const uint32_t n_groups = head_dim / GLC_KV_GROUP_SIZE;
    const size_t vec_bytes = glc_kv_packed_bytes(head_dim, bits);
    const float qmax = (bits == 4u) ? 7.0f : 1.0f;

    for (uint32_t v = 0; v < n_vecs; ++v) {
        const float *row = src_f32 + (size_t)v * head_dim;
        uint8_t *p = dst_packed + (size_t)v * vec_bytes;
        uint16_t *sc = dst_scales_f16 + (size_t)v * n_groups;

        for (uint32_t g = 0; g < n_groups; ++g) {
            const float *grp = row + (size_t)g * GLC_KV_GROUP_SIZE;
            float amax = 0.0f;
            for (uint32_t i = 0; i < GLC_KV_GROUP_SIZE; ++i) {
                float a = fabsf(grp[i]);
                if (a > amax) amax = a;
            }
            float scale = (amax > 1e-12f) ? (amax / qmax) : 1.0f;
            uint16_t sh = f32_to_f16_bits(scale);
            sc[g] = sh;
            float s_eff = f16_bits_to_f32(sh);
            float inv = (s_eff > 1e-12f) ? (1.0f / s_eff) : 0.0f;

            if (bits == 4u) {
                uint8_t *pg = p + (size_t)g * 16u;
                for (uint32_t i = 0; i < 16u; ++i) {
                    int q0 = (int)lrintf(grp[2u * i] * inv);
                    int q1 = (int)lrintf(grp[2u * i + 1u] * inv);
                    if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
                    if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
                    pg[i] = (uint8_t)(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
                }
            } else {
                uint8_t *pg = p + (size_t)g * 8u;
                for (uint32_t i = 0; i < 8u; ++i) {
                    uint8_t b = 0u;
                    for (uint32_t k = 0; k < 4u; ++k) {
                        int q = (int)lrintf(grp[4u * i + k] * inv);
                        if (q < -1) q = -1; else if (q > 1) q = 1;
                        b |= (uint8_t)(((q + 1) & 0x03) << (2u * k));
                    }
                    pg[i] = b;
                }
            }
        }
    }
    return GLC_UNI_OK;
}

GLC_UNI_API int glc_kv_dequantize_f32(
    const uint8_t *src_packed,
    const uint16_t *src_scales_f16,
    float *dst_f32,
    uint32_t n_vecs,
    uint32_t head_dim,
    uint32_t bits
) {
    if (!src_packed || !src_scales_f16 || !dst_f32) return GLC_UNI_ERR_INVALID_ARG;
    if (head_dim == 0u || (head_dim % GLC_KV_GROUP_SIZE) != 0u) return GLC_UNI_ERR_INVALID_ARG;
    if (bits != 4u && bits != 2u) return GLC_UNI_ERR_INVALID_ARG;

    const uint32_t n_groups = head_dim / GLC_KV_GROUP_SIZE;
    const size_t vec_bytes = glc_kv_packed_bytes(head_dim, bits);

    for (uint32_t v = 0; v < n_vecs; ++v) {
        const uint8_t *p = src_packed + (size_t)v * vec_bytes;
        const uint16_t *sc = src_scales_f16 + (size_t)v * n_groups;
        float *row = dst_f32 + (size_t)v * head_dim;

        for (uint32_t g = 0; g < n_groups; ++g) {
            float s = f16_bits_to_f32(sc[g]);
            float *grp = row + (size_t)g * GLC_KV_GROUP_SIZE;
            if (bits == 4u) {
                const uint8_t *pg = p + (size_t)g * 16u;
                for (uint32_t i = 0; i < 16u; ++i) {
                    int q0 = (int)(pg[i] & 0x0Fu) - 8;
                    int q1 = (int)((pg[i] >> 4) & 0x0Fu) - 8;
                    grp[2u * i] = (float)q0 * s;
                    grp[2u * i + 1u] = (float)q1 * s;
                }
            } else {
                const uint8_t *pg = p + (size_t)g * 8u;
                for (uint32_t i = 0; i < 8u; ++i) {
                    uint8_t b = pg[i];
                    for (uint32_t k = 0; k < 4u; ++k) {
                        int q = (int)((b >> (2u * k)) & 0x03u) - 1;
                        grp[4u * i + k] = (float)q * s;
                    }
                }
            }
        }
    }
    return GLC_UNI_OK;
}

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
) {
    if (!q_f32 || !k_packed || !k_scales_f16 || !v_packed || !v_scales_f16 || !out_f32) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    if (n_q_heads == 0u || n_kv_heads == 0u || (n_q_heads % n_kv_heads) != 0u || seq_len == 0u) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    if (head_dim == 0u || (head_dim % GLC_KV_GROUP_SIZE) != 0u || (v_bits != 4u && v_bits != 2u)) {
        return GLC_UNI_ERR_INVALID_ARG;
    }

    const uint32_t n_groups = head_dim / GLC_KV_GROUP_SIZE;
    const size_t k_vec_bytes = glc_kv_packed_bytes(head_dim, 4u);
    const size_t v_vec_bytes = glc_kv_packed_bytes(head_dim, v_bits);
    const uint32_t gqa_ratio = n_q_heads / n_kv_heads;

    float *acc = (float *)malloc((size_t)head_dim * sizeof(float));
    if (!acc) return GLC_UNI_ERR_OOM;

    for (uint32_t qh = 0; qh < n_q_heads; ++qh) {
        const uint32_t kvh = qh / gqa_ratio;
        const float *q = q_f32 + (size_t)qh * head_dim;
        float *o = out_f32 + (size_t)qh * head_dim;

        float m_max = -1e30f;
        float l_sum = 0.0f;
        memset(acc, 0, (size_t)head_dim * sizeof(float));

        for (uint32_t t = 0; t < seq_len; ++t) {
            const size_t slot = (size_t)t * n_kv_heads + kvh;
            const uint8_t *kp = k_packed + slot * k_vec_bytes;
            const uint16_t *ks = k_scales_f16 + slot * n_groups;

            float dot = 0.0f;
            for (uint32_t g = 0; g < n_groups; ++g) {
                float s = f16_bits_to_f32(ks[g]);
                const uint8_t *pg = kp + (size_t)g * 16u;
                const float *qg = q + (size_t)g * GLC_KV_GROUP_SIZE;
                float gdot = 0.0f;
                for (uint32_t i = 0; i < 16u; ++i) {
                    int q0 = (int)(pg[i] & 0x0Fu) - 8;
                    int q1 = (int)((pg[i] >> 4) & 0x0Fu) - 8;
                    gdot += qg[2u * i] * (float)q0 + qg[2u * i + 1u] * (float)q1;
                }
                dot += gdot * s;
            }
            float score = dot * sm_scale;
            float m_new = (score > m_max) ? score : m_max;
            float alpha = expf(m_max - m_new);
            float beta = expf(score - m_new);
            l_sum = l_sum * alpha + beta;

            const uint8_t *vp = v_packed + slot * v_vec_bytes;
            const uint16_t *vs = v_scales_f16 + slot * n_groups;
            for (uint32_t g = 0; g < n_groups; ++g) {
                float s = f16_bits_to_f32(vs[g]) * beta;
                float *ag = acc + (size_t)g * GLC_KV_GROUP_SIZE;
                if (v_bits == 4u) {
                    const uint8_t *pg = vp + (size_t)g * 16u;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        int v0 = (int)(pg[i] & 0x0Fu) - 8;
                        int v1 = (int)((pg[i] >> 4) & 0x0Fu) - 8;
                        ag[2u * i] = ag[2u * i] * alpha + (float)v0 * s;
                        ag[2u * i + 1u] = ag[2u * i + 1u] * alpha + (float)v1 * s;
                    }
                } else {
                    const uint8_t *pg = vp + (size_t)g * 8u;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        uint8_t b = pg[i];
                        for (uint32_t k = 0; k < 4u; ++k) {
                            int vq = (int)((b >> (2u * k)) & 0x03u) - 1;
                            ag[4u * i + k] = ag[4u * i + k] * alpha + (float)vq * s;
                        }
                    }
                }
            }
            m_max = m_new;
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        for (uint32_t d = 0; d < head_dim; ++d) {
            o[d] = acc[d] * inv_l;
        }
    }
    free(acc);
    return GLC_UNI_OK;
}
