#include "../glc_uni_vulkan.h"
#include "../../glc_uni_core.h"
#include "../../glc_kv_cache.h"
#include "../../glc_mixed128_word.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint16_t RM14_MASKS[32] = {
    0x0000u, 0xAAAAu, 0xCCCCu, 0x6666u, 0xF0F0u, 0x5A5Au, 0x3C3Cu, 0x9696u,
    0xFF00u, 0x55AAu, 0x33CCu, 0x9966u, 0x0FF0u, 0xA55Au, 0xC33Cu, 0x6996u,
    0xFFFFu, 0x5555u, 0x3333u, 0x9999u, 0x0F0Fu, 0xA5A5u, 0xC3C3u, 0x6969u,
    0x00FFu, 0xAA55u, 0xCC33u, 0x6699u, 0xF00Fu, 0x5AA5u, 0x3CC3u, 0x9669u
};

static uint32_t lcg = 0x12345678u;
static uint32_t rng_u32(void) { lcg = lcg * 1664525u + 1013904223u; return lcg; }
static float rng_f32(void) { return ((float)(rng_u32() & 0xFFFFu) / 32768.0f) - 1.0f; }

static float f16_to_f32_ref(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0u) {
        if (m == 0u) f = s;
        else {
            float v = ldexpf((float)m, -24);
            return s ? -v : v;
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static uint16_t f32_to_f16_ref(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    uint32_t s = (u >> 16) & 0x8000u;
    int e = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = (u >> 13) & 0x3FFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | m);
}

static int test_bw16(glc_vk_ctx *ctx) {
    const uint32_t batch = 2, out_f = 19, in_f = 256;
    const uint32_t nb16 = in_f >> 4, ng64 = in_f >> 6;
    const float delta = 0.03125f;

    int8_t  *z  = (int8_t *)malloc((size_t)out_f * in_f);
    uint8_t *c  = (uint8_t *)malloc((size_t)out_f * nb16);
    float   *sc = (float *)malloc((size_t)out_f * ng64 * sizeof(float));
    float   *x  = (float *)malloc((size_t)batch * in_f * sizeof(float));
    float   *y_vk  = (float *)calloc((size_t)batch * out_f, sizeof(float));
    float   *y_ref = (float *)calloc((size_t)batch * out_f, sizeof(float));

    for (size_t i = 0; i < (size_t)out_f * in_f; ++i) z[i] = (int8_t)((int)(rng_u32() % 15u) - 7);
    for (size_t i = 0; i < (size_t)out_f * nb16; ++i) c[i] = (uint8_t)(rng_u32() & 31u);
    for (size_t i = 0; i < (size_t)out_f * ng64; ++i) sc[i] = 0.25f + fabsf(rng_f32());
    for (size_t i = 0; i < (size_t)batch * in_f; ++i) x[i] = rng_f32();

    for (uint32_t b = 0; b < batch; ++b) {
        for (uint32_t r = 0; r < out_f; ++r) {
            float acc = 0.0f;
            for (uint32_t blk = 0; blk < nb16; ++blk) {
                uint16_t mask = RM14_MASKS[c[r * nb16 + blk] & 31u];
                float s = sc[r * ng64 + (blk >> 2)] * delta;
                float ba = 0.0f;
                for (uint32_t j = 0; j < 16u; ++j) {
                    float w = 2.0f * (float)z[r * in_f + blk * 16u + j] + (float)((mask >> j) & 1u);
                    ba += w * x[b * in_f + blk * 16u + j];
                }
                acc += ba * s;
            }
            y_ref[b * out_f + r] = acc;
        }
    }

    int rc = glc_vk_bw16_gsr64_gemv(ctx, z, c, sc, delta, x, y_vk, batch, out_f, in_f);
    float max_err = 0.0f;
    for (size_t i = 0; i < (size_t)batch * out_f; ++i) {
        float e = fabsf(y_vk[i] - y_ref[i]);
        if (e > max_err) max_err = e;
    }
    printf("[TEST] bw16_gsr64_gemv: rc=%d max_abs_err=%.3e\n", rc, max_err);
    free(z); free(c); free(sc); free(x); free(y_vk); free(y_ref);
    return (rc == 0 && max_err < 1e-4f) ? 0 : 1;
}

static int test_bw16_huff(glc_vk_ctx *ctx) {
    /* Fixed 4-bit Huffman codebook for 16 signed z-values [-7..+8] */
    const uint32_t batch = 2, out_f = 13, in_f = 256;
    const uint32_t nb16 = in_f >> 4, ng64 = in_f >> 6;
    const float delta = 0.0625f;

    uint16_t lut[4096];
    for (uint32_t k = 0; k < 4096u; ++k) {
        int8_t zv = (int8_t)((int)((k >> 8) & 0xFu) - 7);
        lut[k] = (uint16_t)((4u << 8) | ((uint8_t)zv));
    }

    uint32_t total_syms = out_f * in_f;
    uint32_t stream_len = total_syms / 2u;
    uint8_t  *stream = (uint8_t *)calloc(stream_len, 1);
    uint32_t *goff   = (uint32_t *)malloc((size_t)out_f * ng64 * sizeof(uint32_t));
    int8_t   *z_ref  = (int8_t *)malloc(total_syms);
    uint8_t  *c      = (uint8_t *)malloc((size_t)out_f * nb16);
    float    *sc     = (float *)malloc((size_t)out_f * ng64 * sizeof(float));
    float    *x      = (float *)malloc((size_t)batch * in_f * sizeof(float));
    float    *y_vk   = (float *)calloc((size_t)batch * out_f, sizeof(float));
    float    *y_ref  = (float *)calloc((size_t)batch * out_f, sizeof(float));

    for (uint32_t r = 0; r < out_f; ++r) {
        for (uint32_t g = 0; g < ng64; ++g) {
            goff[r * ng64 + g] = (r * in_f + g * 64u) * 4u;
            sc[r * ng64 + g] = 0.2f + fabsf(rng_f32());
        }
        for (uint32_t blk = 0; blk < nb16; ++blk) c[r * nb16 + blk] = (uint8_t)(rng_u32() & 31u);
        for (uint32_t k = 0; k < in_f; ++k) {
            uint32_t sym = rng_u32() & 0xFu;
            z_ref[r * in_f + k] = (int8_t)((int)sym - 7);
            uint32_t idx = r * in_f + k;
            if ((idx & 1u) == 0u) stream[idx >> 1] |= (uint8_t)(sym << 4);
            else stream[idx >> 1] |= (uint8_t)sym;
        }
    }
    for (size_t i = 0; i < (size_t)batch * in_f; ++i) x[i] = rng_f32();

    for (uint32_t b = 0; b < batch; ++b) {
        for (uint32_t r = 0; r < out_f; ++r) {
            float acc = 0.0f;
            for (uint32_t blk = 0; blk < nb16; ++blk) {
                uint16_t mask = RM14_MASKS[c[r * nb16 + blk] & 31u];
                float s = sc[r * ng64 + (blk >> 2)] * delta;
                float ba = 0.0f;
                for (uint32_t j = 0; j < 16u; ++j) {
                    float w = 2.0f * (float)z_ref[r * in_f + blk * 16u + j] + (float)((mask >> j) & 1u);
                    ba += w * x[b * in_f + blk * 16u + j];
                }
                acc += ba * s;
            }
            y_ref[b * out_f + r] = acc;
        }
    }

    int rc = glc_vk_bw16_huff_gsr64_gemv(ctx, stream, stream_len, goff, lut, c, sc, delta, x, y_vk, batch, out_f, in_f);
    float max_err = 0.0f;
    for (size_t i = 0; i < (size_t)batch * out_f; ++i) {
        float e = fabsf(y_vk[i] - y_ref[i]);
        if (e > max_err) max_err = e;
    }
    printf("[TEST] bw16_huff_gsr64_gemv: rc=%d max_abs_err=%.3e\n", rc, max_err);
    free(stream); free(goff); free(z_ref); free(c); free(sc); free(x); free(y_vk); free(y_ref);
    return (rc == 0 && max_err < 1e-4f) ? 0 : 1;
}

static int test_kv_gqa(glc_vk_ctx *ctx) {
    const uint32_t n_q = 8, n_kv = 2, seq = 17, hd = 128, v_bits = 4;
    const uint32_t ng = hd >> 5;
    const float sm_scale = 1.0f / sqrtf((float)hd);
    const size_t slots = (size_t)seq * n_kv;

    float *q = (float *)malloc((size_t)n_q * hd * sizeof(float));
    uint8_t *kp = (uint8_t *)malloc(slots * (hd >> 1));
    uint8_t *vp = (uint8_t *)malloc(slots * (hd >> 1));
    uint16_t *ks = (uint16_t *)malloc(slots * ng * sizeof(uint16_t));
    uint16_t *vs = (uint16_t *)malloc(slots * ng * sizeof(uint16_t));
    float *o_vk = (float *)calloc((size_t)n_q * hd, sizeof(float));
    float *o_ref = (float *)calloc((size_t)n_q * hd, sizeof(float));

    for (size_t i = 0; i < (size_t)n_q * hd; ++i) q[i] = rng_f32() * 0.5f;
    for (size_t i = 0; i < slots * (hd >> 1); ++i) {
        kp[i] = (uint8_t)((((rng_u32() % 15u) + 1u) << 4) | ((rng_u32() % 15u) + 1u));
        vp[i] = (uint8_t)((((rng_u32() % 15u) + 1u) << 4) | ((rng_u32() % 15u) + 1u));
    }
    for (size_t i = 0; i < slots * ng; ++i) {
        ks[i] = f32_to_f16_ref(0.05f + 0.1f * fabsf(rng_f32()));
        vs[i] = f32_to_f16_ref(0.05f + 0.1f * fabsf(rng_f32()));
    }

    for (uint32_t qh = 0; qh < n_q; ++qh) {
        uint32_t kvh = qh / (n_q / n_kv);
        float scores[64], mx = -1e30f;
        for (uint32_t t = 0; t < seq; ++t) {
            size_t sl = (size_t)t * n_kv + kvh;
            float dot = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) {
                uint32_t g = d >> 5, ln = d & 31u;
                uint8_t b = kp[sl * (hd >> 1) + g * 16u + (ln >> 1)];
                int kq = (int)((ln & 1u) ? ((b >> 4) & 0xFu) : (b & 0xFu)) - 8;
                dot += q[qh * hd + d] * ((float)kq * f16_to_f32_ref(ks[sl * ng + g]));
            }
            scores[t] = dot * sm_scale;
            if (scores[t] > mx) mx = scores[t];
        }
        float lsum = 0.0f;
        for (uint32_t t = 0; t < seq; ++t) { scores[t] = expf(scores[t] - mx); lsum += scores[t]; }
        for (uint32_t d = 0; d < hd; ++d) {
            uint32_t g = d >> 5, ln = d & 31u;
            float acc = 0.0f;
            for (uint32_t t = 0; t < seq; ++t) {
                size_t sl = (size_t)t * n_kv + kvh;
                uint8_t b = vp[sl * (hd >> 1) + g * 16u + (ln >> 1)];
                int vq = (int)((ln & 1u) ? ((b >> 4) & 0xFu) : (b & 0xFu)) - 8;
                acc += scores[t] * ((float)vq * f16_to_f32_ref(vs[sl * ng + g]));
            }
            o_ref[qh * hd + d] = acc / lsum;
        }
    }

    int rc = glc_vk_kv_flash_decode_gqa(ctx, q, kp, ks, vp, vs, o_vk, n_q, n_kv, seq, hd, v_bits, sm_scale);
    float max_err = 0.0f;
    for (size_t i = 0; i < (size_t)n_q * hd; ++i) {
        float e = fabsf(o_vk[i] - o_ref[i]);
        if (e > max_err) max_err = e;
    }
    printf("[TEST] glc_kv_flash_decode_gqa: rc=%d max_abs_err=%.3e\n", rc, max_err);
    free(q); free(kp); free(vp); free(ks); free(vs); free(o_vk); free(o_ref);
    return (rc == 0 && max_err < 1e-4f) ? 0 : 1;
}

static int test_mixed128(glc_vk_ctx *ctx) {
    /* 1 row, 384 cols = 3 groups exercising mode 0 (21B), mode 1 (22B), mode 2 (28B) */
    const uint32_t batch = 2, rows = 4, cols = 384;
    const uint32_t gpr = 3;
    uint32_t offsets[4];
    uint8_t modes[4] = {0};
    uint8_t data[4 * (21 + 22 + 28)];
    memset(data, 0, sizeof(data));

    float x[2 * 384];
    float y_vk[2 * 4] = {0}, y_ref[2 * 4] = {0};
    for (uint32_t i = 0; i < 2 * 384; ++i) x[i] = rng_f32();

    uint32_t pos = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        offsets[r] = pos;
        for (uint32_t g = 0; g < gpr; ++g) {
            uint32_t mode = (r + g) % 3u;
            uint32_t gi = r * gpr + g;
            modes[gi >> 2] |= (uint8_t)(mode << ((gi & 3u) * 2u));
            uint16_t sf16 = f32_to_f16_ref(0.3f + 0.1f * (float)(r + g));
            data[pos] = (uint8_t)(sf16 & 0xFFu);
            data[pos + 1] = (uint8_t)(sf16 >> 8);
            float sc = f16_to_f32_ref(sf16);
            uint8_t *pay = data + pos + 2;
            uint32_t plen = (mode == 0u) ? 19u : ((mode == 1u) ? 20u : 26u);
            for (uint32_t p = 0; p < plen; ++p) pay[p] = (uint8_t)(rng_u32() % 243u);

            int8_t trits[128];
            if (mode == 1u) {
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    uint32_t bit = lane * 5u, bi = bit >> 3, sh = bit & 7u;
                    uint32_t word = (((uint32_t)pay[bi] | ((uint32_t)pay[bi + 1] << 8)) >> sh) & 31u;
                    uint32_t zero = word >> 3;
                    int8_t s0 = (word & 1u) ? 1 : -1, s1 = (word & 2u) ? 1 : -1, s2 = (word & 4u) ? 1 : -1;
                    trits[lane * 4 + 0] = (zero == 0u) ? 0 : s0;
                    trits[lane * 4 + 1] = (zero == 1u) ? 0 : ((zero == 0u) ? s0 : s1);
                    trits[lane * 4 + 2] = (zero == 2u) ? 0 : ((zero <= 1u) ? s1 : s2);
                    trits[lane * 4 + 3] = (zero == 3u) ? 0 : s2;
                }
            } else if (mode == 2u) {
                for (uint32_t k = 0; k < 128u; ++k) {
                    uint32_t b0 = k / 5u, r0 = k % 5u, v = pay[b0];
                    for (uint32_t s = 0; s < r0; ++s) v /= 3u;
                    trits[k] = (int8_t)((int)(v % 3u) - 1);
                }
            } else {
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    uint32_t blk = lane >> 2, sub = lane & 3u, bit = blk * 19u, bi = bit >> 3, sh = bit & 7u;
                    uint32_t raw = (uint32_t)pay[bi] | ((uint32_t)pay[bi + 1] << 8)
                                 | ((uint32_t)pay[bi + 2] << 16) | ((uint32_t)pay[bi + 3] << 24);
                    uint32_t rank = (raw >> sh) & 0x7FFFFu;
                    for (uint32_t s = 0; s < sub; ++s) rank /= 24u;
                    uint32_t id = rank % 24u, sup = id >> 2;
                    uint32_t first = (sup < 3u) ? 0u : ((sup < 5u) ? 1u : 2u);
                    uint32_t second = (sup < 3u) ? (sup + 1u) : ((sup < 5u) ? (sup - 1u) : 3u);
                    int8_t s0 = (id & 1u) ? 1 : -1, s1 = (id & 2u) ? 1 : -1;
                    trits[lane * 4 + 0] = (first == 0u) ? s0 : 0;
                    trits[lane * 4 + 1] = (first == 1u) ? s0 : ((second == 1u) ? s1 : 0);
                    trits[lane * 4 + 2] = (first == 2u) ? s0 : ((second == 2u) ? s1 : 0);
                    trits[lane * 4 + 3] = (second == 3u) ? s1 : 0;
                }
            }
            for (uint32_t b = 0; b < batch; ++b) {
                float d = 0.0f;
                for (uint32_t k = 0; k < 128u; ++k) d += (float)trits[k] * x[b * cols + g * 128u + k];
                y_ref[b * rows + r] += d * sc;
            }
            pos += 2u + plen;
        }
    }

    int rc = glc_vk_mixed128_gemv(ctx, data, pos, modes, sizeof(modes), offsets, x, y_vk, batch, rows, cols);
    float max_err = 0.0f;
    for (uint32_t i = 0; i < batch * rows; ++i) {
        float e = fabsf(y_vk[i] - y_ref[i]);
        if (e > max_err) max_err = e;
    }
    printf("[TEST] mixed128_gemv (modes 0/1/2): rc=%d max_abs_err=%.3e\n", rc, max_err);
    return (rc == 0 && max_err < 1e-4f) ? 0 : 1;
}

int main(void) {
    glc_vk_ctx *ctx = NULL;
    if (glc_vk_ctx_create(-1, &ctx) != 0) {
        fprintf(stderr, "FAIL: glc_vk_ctx_create failed\n");
        return 1;
    }
    glc_vk_device_info info;
    glc_vk_ctx_device_info(ctx, &info);
    printf("[VULKAN DEVICE] %s (vendor=0x%04x, type=%u)\n", info.device_name, info.vendor_id, info.device_type);

    int fail = 0;
    fail |= test_bw16(ctx);
    fail |= test_bw16_huff(ctx);
    fail |= test_kv_gqa(ctx);
    fail |= test_mixed128(ctx);
    glc_vk_ctx_destroy(ctx);
    if (!fail) printf("ALL_4_VULKAN_PARITY_TESTS_PASS\n");
    return fail;
}
