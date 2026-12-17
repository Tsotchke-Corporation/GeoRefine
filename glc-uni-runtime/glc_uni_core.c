/*
 * GLC-U (GLC-UNI1) Portable C17 Native Core Implementation
 *
 * Zero external dependencies. Compiles cleanly on Windows (MSVC/Clang/MinGW),
 * Linux (GCC/Clang), and macOS (Apple Clang).
 */
#include "glc_uni_core.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* 32-entry RM(1,4) first-order Reed-Muller codeword masks (16-bit each).
 * Row 0..15: even-weight codewords; Row 16..31: bitwise complements. */
static const uint16_t GLC_RM14_MASKS[32] = {
    0x0000u, 0xAAAAu, 0xCCCCu, 0x6666u, 0xF0F0u, 0x5A5Au, 0x3C3Cu, 0x9696u,
    0xFF00u, 0x55AAu, 0x33CCu, 0x9966u, 0x0FF0u, 0xA55Au, 0xC33Cu, 0x6996u,
    0xFFFFu, 0x5555u, 0x3333u, 0x9999u, 0x0F0Fu, 0xA5A5u, 0xC3C3u, 0x6969u,
    0x00FFu, 0xAA55u, 0xCC33u, 0x6699u, 0xF00Fu, 0x5AA5u, 0x3CC3u, 0x9669u
};

/* Little-endian serialization helpers (safe on any alignment/endianness). */
static inline void write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8));
}

static inline uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

/* Reconstruct exact IEEE float32 from BF16 (8-bit exponent + packed sign|mant7). */
static inline float bf16_from_planes(uint8_t exp_byte, uint8_t sm_byte) {
    uint32_t sign = (uint32_t)(sm_byte & 0x80u) << 24;
    uint32_t exp  = (uint32_t)exp_byte << 23;
    uint32_t man  = (uint32_t)(sm_byte & 0x7Fu) << 16;
    uint32_t bits = sign | exp | man;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

GLC_UNI_API const char *glc_uni_version(void) {
    return "glc-uni-core/1.0.0-c17";
}

GLC_UNI_API uint32_t glc_uni_cpu_caps(void) {
    uint32_t caps = 1u; /* bit 0: portable C17 */
#if defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
    caps |= (1u << 1);  /* bit 1: ARM64 NEON */
#endif
#if defined(__AVX2__)
    caps |= (1u << 2);  /* bit 2: x86_64 AVX2 */
#endif
#if defined(_WIN32)
    caps |= (1u << 8);  /* bit 8: Windows */
#elif defined(__APPLE__)
    caps |= (1u << 9);  /* bit 9: macOS */
#else
    caps |= (1u << 10); /* bit 10: Linux/POSIX */
#endif
    return caps;
}

/* =========================================================================
 * 16-Lane Interleaved Static Byte-rANS (Exact Wire Parity with Python)
 * ========================================================================= */
static void normalize_freqs(const uint64_t counts[256], uint16_t freqs[256]) {
    uint32_t present[256];
    uint32_t n_present = 0;
    uint64_t total = 0;

    memset(freqs, 0, 256u * sizeof(uint16_t));
    for (uint32_t s = 0; s < 256u; ++s) {
        if (counts[s] > 0u) {
            present[n_present++] = s;
            total += counts[s];
        }
    }
    if (n_present == 0u) {
        return;
    }
    if (n_present == 1u) {
        freqs[present[0]] = (uint16_t)GLC_UNI_RANS_M;
        return;
    }

    int32_t scaled[256];
    int32_t sum = 0;
    double scale = (double)GLC_UNI_RANS_M / (double)total;
    for (uint32_t i = 0; i < n_present; ++i) {
        int32_t v = (int32_t)floor((double)counts[present[i]] * scale);
        if (v < 1) v = 1;
        scaled[i] = v;
        sum += v;
    }

    /* Sort indices by descending raw count for surplus, or descending scaled for deficit. */
    uint32_t order[256];
    for (uint32_t i = 0; i < n_present; ++i) order[i] = i;

    int32_t diff = (int32_t)GLC_UNI_RANS_M - sum;
    if (diff > 0) {
        for (uint32_t i = 0; i < n_present; ++i) {
            for (uint32_t j = i + 1u; j < n_present; ++j) {
                if (counts[present[order[j]]] > counts[present[order[i]]]) {
                    uint32_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
                }
            }
        }
        uint32_t lim = ((uint32_t)diff < n_present) ? (uint32_t)diff : n_present;
        for (uint32_t i = 0; i < lim; ++i) {
            scaled[order[i]] += 1;
        }
        if ((uint32_t)diff > n_present) {
            scaled[order[0]] += (int32_t)((uint32_t)diff - n_present);
        }
    } else if (diff < 0) {
        for (uint32_t i = 0; i < n_present; ++i) {
            for (uint32_t j = i + 1u; j < n_present; ++j) {
                if (scaled[order[j]] > scaled[order[i]]) {
                    uint32_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
                }
            }
        }
        int32_t need = -diff;
        uint32_t idx_i = 0;
        while (need > 0) {
            uint32_t k = order[idx_i % n_present];
            if (scaled[k] > 1) {
                int32_t take = (need < (scaled[k] - 1)) ? need : (scaled[k] - 1);
                scaled[k] -= take;
                need -= take;
            }
            idx_i++;
        }
    }

    for (uint32_t i = 0; i < n_present; ++i) {
        freqs[present[i]] = (uint16_t)scaled[i];
    }
}

GLC_UNI_API int glc_uni_rans16_encode(
    const uint8_t *src,
    size_t n_symbols,
    uint8_t *dst,
    size_t dst_cap,
    size_t *out_written
) {
    if (!dst || !out_written) return GLC_UNI_ERR_INVALID_ARG;
    if (n_symbols == 0u) {
        if (dst_cap < 6u) return GLC_UNI_ERR_BUFFER_SMALL;
        write_u16_le(dst, 0u);
        write_u32_le(dst + 2, 0u);
        *out_written = 6u;
        return GLC_UNI_OK;
    }
    if (!src || n_symbols > 0xFFFFFFFFu) return GLC_UNI_ERR_INVALID_ARG;

    uint64_t counts[256];
    memset(counts, 0, sizeof(counts));
    for (size_t i = 0; i < n_symbols; ++i) {
        counts[src[i]]++;
    }

    uint16_t freqs[256];
    normalize_freqs(counts, freqs);

    uint16_t cums[257];
    uint16_t acc = 0;
    uint16_t n_present = 0;
    for (uint32_t s = 0; s < 256u; ++s) {
        cums[s] = acc;
        if (freqs[s] > 0u) {
            acc = (uint16_t)(acc + freqs[s]);
            n_present++;
        }
    }
    cums[256] = acc;

    /* Worst-case temporary byte stream buffer: 2 * n_symbols + 64 */
    size_t stream_cap = n_symbols * 2u + 64u;
    uint8_t *stream = (uint8_t *)malloc(stream_cap);
    if (!stream) return GLC_UNI_ERR_OOM;

    uint32_t states[GLC_UNI_RANS_LANES];
    for (uint32_t l = 0; l < GLC_UNI_RANS_LANES; ++l) {
        states[l] = GLC_UNI_RANS_L;
    }

    size_t sp = 0;
    for (size_t i = n_symbols; i > 0u; --i) {
        size_t idx = i - 1u;
        uint32_t lane = (uint32_t)(idx & (GLC_UNI_RANS_LANES - 1u));
        uint8_t s = src[idx];
        uint32_t freq = freqs[s];
        uint32_t cum = cums[s];
        uint32_t x = states[lane];
        uint32_t x_max = ((GLC_UNI_RANS_L >> GLC_UNI_RANS_PROB_BITS) << 8) * freq;
        while (x >= x_max) {
            if (sp >= stream_cap) {
                free(stream);
                return GLC_UNI_ERR_BUFFER_SMALL;
            }
            stream[sp++] = (uint8_t)(x & 0xFFu);
            x >>= 8;
        }
        states[lane] = ((x / freq) << GLC_UNI_RANS_PROB_BITS) + (x % freq) + cum;
    }

    size_t header_len = 6u + (size_t)n_present * 3u + GLC_UNI_RANS_LANES * 4u;
    size_t total_len = header_len + sp;
    if (total_len > dst_cap) {
        free(stream);
        return GLC_UNI_ERR_BUFFER_SMALL;
    }

    size_t pos = 0;
    write_u16_le(dst + pos, n_present); pos += 2u;
    write_u32_le(dst + pos, (uint32_t)n_symbols); pos += 4u;
    for (uint32_t s = 0; s < 256u; ++s) {
        if (freqs[s] > 0u) {
            dst[pos++] = (uint8_t)s;
            write_u16_le(dst + pos, freqs[s]);
            pos += 2u;
        }
    }
    for (uint32_t l = 0; l < GLC_UNI_RANS_LANES; ++l) {
        write_u32_le(dst + pos, states[l]);
        pos += 4u;
    }
    /* Reverse stream bytes into dst */
    for (size_t k = 0; k < sp; ++k) {
        dst[pos + k] = stream[sp - 1u - k];
    }

    free(stream);
    *out_written = total_len;
    return GLC_UNI_OK;
}

GLC_UNI_API int glc_uni_rans16_decode(
    const uint8_t *blob,
    size_t blob_len,
    uint8_t *dst,
    size_t dst_cap,
    size_t *out_symbols
) {
    if (!blob || !out_symbols || blob_len < 6u) return GLC_UNI_ERR_CORRUPT_STREAM;
    uint16_t n_present = read_u16_le(blob);
    uint32_t n = read_u32_le(blob + 2);
    if (n == 0u) {
        *out_symbols = 0u;
        return GLC_UNI_OK;
    }
    if (!dst || dst_cap < (size_t)n) return GLC_UNI_ERR_BUFFER_SMALL;

    size_t header_need = 6u + (size_t)n_present * 3u + GLC_UNI_RANS_LANES * 4u;
    if (blob_len < header_need) return GLC_UNI_ERR_CORRUPT_STREAM;

    uint16_t freqs[256];
    memset(freqs, 0, sizeof(freqs));
    size_t pos = 6u;
    uint32_t freq_sum = 0;
    for (uint16_t i = 0; i < n_present; ++i) {
        uint8_t s = blob[pos++];
        uint16_t f = read_u16_le(blob + pos);
        pos += 2u;
        freqs[s] = f;
        freq_sum += f;
    }
    if (freq_sum != GLC_UNI_RANS_M) return GLC_UNI_ERR_CORRUPT_STREAM;

    /* L1-resident 4096-entry O(1) decode LUT */
    uint8_t slot_sym[GLC_UNI_RANS_M];
    uint16_t slot_freq[GLC_UNI_RANS_M];
    uint16_t slot_bias[GLC_UNI_RANS_M];
    uint32_t cum = 0;
    for (uint32_t s = 0; s < 256u; ++s) {
        uint16_t f = freqs[s];
        for (uint16_t b = 0; b < f; ++b) {
            slot_sym[cum + b] = (uint8_t)s;
            slot_freq[cum + b] = f;
            slot_bias[cum + b] = b;
        }
        cum += f;
    }

    uint32_t states[GLC_UNI_RANS_LANES];
    for (uint32_t l = 0; l < GLC_UNI_RANS_LANES; ++l) {
        states[l] = read_u32_le(blob + pos);
        pos += 4u;
    }

    const uint32_t mask = GLC_UNI_RANS_M - 1u;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t lane = i & (GLC_UNI_RANS_LANES - 1u);
        uint32_t x = states[lane];
        uint32_t slot = x & mask;
        dst[i] = slot_sym[slot];
        x = (uint32_t)slot_freq[slot] * (x >> GLC_UNI_RANS_PROB_BITS) + (uint32_t)slot_bias[slot];
        while (x < GLC_UNI_RANS_L && pos < blob_len) {
            x = (x << 8) | (uint32_t)blob[pos++];
        }
        states[lane] = x;
    }

    *out_symbols = (size_t)n;
    return GLC_UNI_OK;
}

/* =========================================================================
 * PALETTE4 Encode / Decode
 * ========================================================================= */
GLC_UNI_API int glc_uni_palette4_encode(
    const uint8_t *src,
    size_t n_symbols,
    uint8_t *dst,
    size_t dst_cap,
    size_t *out_written
) {
    if (!dst || !out_written) return GLC_UNI_ERR_INVALID_ARG;
    if (n_symbols == 0u || n_symbols > 0xFFFFFFFFu) return GLC_UNI_ERR_INVALID_ARG;
    if (!src) return GLC_UNI_ERR_INVALID_ARG;

    uint8_t seen[256];
    memset(seen, 0, sizeof(seen));
    for (size_t i = 0; i < n_symbols; ++i) {
        seen[src[i]] = 1u;
    }
    uint8_t uniq[16];
    uint8_t rev[256];
    memset(rev, 0, sizeof(rev));
    uint8_t k = 0;
    for (uint32_t s = 0; s < 256u; ++s) {
        if (seen[s]) {
            if (k >= 16u) return GLC_UNI_ERR_PALETTE_FULL;
            uniq[k] = (uint8_t)s;
            rev[s] = k;
            k++;
        }
    }

    size_t packed_len = (n_symbols + 1u) / 2u;
    size_t total_len = 5u + (size_t)k + packed_len;
    if (total_len > dst_cap) return GLC_UNI_ERR_BUFFER_SMALL;

    dst[0] = k;
    write_u32_le(dst + 1, (uint32_t)n_symbols);
    memcpy(dst + 5, uniq, k);
    uint8_t *out = dst + 5u + (size_t)k;
    size_t pairs = n_symbols / 2u;
    for (size_t p = 0; p < pairs; ++p) {
        uint8_t lo = rev[src[2u * p]];
        uint8_t hi = rev[src[2u * p + 1u]];
        out[p] = (uint8_t)(lo | (hi << 4));
    }
    if (n_symbols & 1u) {
        out[pairs] = rev[src[n_symbols - 1u]];
    }

    *out_written = total_len;
    return GLC_UNI_OK;
}

GLC_UNI_API int glc_uni_palette4_decode(
    const uint8_t *blob,
    size_t blob_len,
    uint8_t *dst,
    size_t dst_cap,
    size_t *out_symbols
) {
    if (!blob || !out_symbols || blob_len < 5u) return GLC_UNI_ERR_CORRUPT_STREAM;
    uint8_t k = blob[0];
    uint32_t n = read_u32_le(blob + 1);
    if (k == 0u || k > 16u) return GLC_UNI_ERR_CORRUPT_STREAM;
    size_t packed_len = ((size_t)n + 1u) / 2u;
    if (blob_len < 5u + (size_t)k + packed_len) return GLC_UNI_ERR_CORRUPT_STREAM;
    if (!dst || dst_cap < (size_t)n) return GLC_UNI_ERR_BUFFER_SMALL;

    const uint8_t *uniq = blob + 5u;
    const uint8_t *packed = blob + 5u + (size_t)k;
    size_t pairs = (size_t)n / 2u;
    for (size_t p = 0; p < pairs; ++p) {
        uint8_t b = packed[p];
        dst[2u * p]      = uniq[b & 0x0Fu];
        dst[2u * p + 1u] = uniq[b >> 4];
    }
    if (n & 1u) {
        dst[n - 1u] = uniq[packed[pairs] & 0x0Fu];
    }

    *out_symbols = (size_t)n;
    return GLC_UNI_OK;
}

/* =========================================================================
 * Fused Zero-Materialization GEMV Kernels (Portable C17)
 * ========================================================================= */
GLC_UNI_API int glc_uni_fused_gemv_palette4_bf16(
    const uint8_t *exp_nibbles,
    const uint8_t *sign_mant,
    const uint8_t *exp_lut,
    const float *x,
    float *y,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features
) {
    if (!exp_nibbles || !sign_mant || !exp_lut || !x || !y) return GLC_UNI_ERR_INVALID_ARG;
    if ((in_features & 1u) != 0u) return GLC_UNI_ERR_INVALID_ARG;

    const uint32_t half_k = in_features / 2u;
    for (uint32_t b = 0; b < batch; ++b) {
        const float *xb = x + (size_t)b * in_features;
        float *yb = y + (size_t)b * out_features;
        for (uint32_t row = 0; row < out_features; ++row) {
            const uint8_t *en = exp_nibbles + (size_t)row * half_k;
            const uint8_t *sm = sign_mant + (size_t)row * in_features;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (uint32_t p = 0; p < half_k; ++p) {
                uint8_t nib = en[p];
                float w0 = bf16_from_planes(exp_lut[nib & 0x0Fu], sm[2u * p]);
                float w1 = bf16_from_planes(exp_lut[nib >> 4],    sm[2u * p + 1u]);
                acc0 += w0 * xb[2u * p];
                acc1 += w1 * xb[2u * p + 1u];
            }
            yb[row] = acc0 + acc1;
        }
    }
    return GLC_UNI_OK;
}

GLC_UNI_API int glc_uni_fused_gemv_palette4_lut16(
    const uint8_t *code_nibbles,
    const float *val_lut16,
    const float *x,
    float *y,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features
) {
    if (!code_nibbles || !val_lut16 || !x || !y) return GLC_UNI_ERR_INVALID_ARG;
    if ((in_features & 1u) != 0u) return GLC_UNI_ERR_INVALID_ARG;

    const uint32_t half_k = in_features / 2u;
    for (uint32_t b = 0; b < batch; ++b) {
        const float *xb = x + (size_t)b * in_features;
        float *yb = y + (size_t)b * out_features;
        for (uint32_t row = 0; row < out_features; ++row) {
            const uint8_t *cn = code_nibbles + (size_t)row * half_k;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (uint32_t p = 0; p < half_k; ++p) {
                uint8_t nib = cn[p];
                acc0 += val_lut16[nib & 0x0Fu] * xb[2u * p];
                acc1 += val_lut16[nib >> 4]    * xb[2u * p + 1u];
            }
            yb[row] = acc0 + acc1;
        }
    }
    return GLC_UNI_OK;
}

GLC_UNI_API int glc_uni_fused_gemv_bw16_gsr64(
    const int8_t *z_codes,
    const uint8_t *cid,
    const float *scales,
    float delta,
    const float *x,
    float *y,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features
) {
    if (!z_codes || !cid || !scales || !x || !y) return GLC_UNI_ERR_INVALID_ARG;
    if ((in_features & 63u) != 0u) return GLC_UNI_ERR_INVALID_ARG;

    const uint32_t n_blocks16 = in_features / 16u;
    const uint32_t n_groups64 = in_features / 64u;

    for (uint32_t b = 0; b < batch; ++b) {
        const float *xb = x + (size_t)b * in_features;
        float *yb = y + (size_t)b * out_features;
        for (uint32_t row = 0; row < out_features; ++row) {
            const int8_t *zr = z_codes + (size_t)row * in_features;
            const uint8_t *cr = cid + (size_t)row * n_blocks16;
            const float *sr = scales + (size_t)row * n_groups64;
            float total = 0.0f;

            for (uint32_t g = 0; g < n_groups64; ++g) {
                float grp_acc = 0.0f;
                const uint32_t base_blk = g * 4u;
                for (uint32_t sb = 0; sb < 4u; ++sb) {
                    uint32_t blk = base_blk + sb;
                    uint16_t mask = GLC_RM14_MASKS[cr[blk] & 31u];
                    const int8_t *zb = zr + (size_t)blk * 16u;
                    const float *xb16 = xb + (size_t)blk * 16u;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        float parity = (float)((mask >> j) & 1u);
                        float coord = 2.0f * (float)zb[j] + parity;
                        grp_acc += coord * xb16[j];
                    }
                }
                total += grp_acc * (sr[g] * delta);
            }
            yb[row] = total;
        }
    }
    return GLC_UNI_OK;
}

GLC_UNI_API int glc_uni_fused_gemv_quaternion_bf16_palette4(
    const uint8_t *const exp_nibbles[4],
    const uint8_t *const sign_mant[4],
    const uint8_t *const exp_lut[4],
    const float *x,
    float *y,
    uint32_t batch,
    uint32_t out_q,
    uint32_t in_q
) {
    if (!exp_nibbles || !sign_mant || !exp_lut || !x || !y) return GLC_UNI_ERR_INVALID_ARG;
    if ((in_q & 1u) != 0u) return GLC_UNI_ERR_INVALID_ARG;
    for (int k = 0; k < 4; ++k) {
        if (!exp_nibbles[k] || !sign_mant[k] || !exp_lut[k]) return GLC_UNI_ERR_INVALID_ARG;
    }

    const uint32_t half_in = in_q / 2u;
    for (uint32_t b = 0; b < batch; ++b) {
        const float *xb = x + (size_t)b * in_q * 4u;
        float *yb = y + (size_t)b * out_q * 4u;
        for (uint32_t row = 0; row < out_q; ++row) {
            float aw = 0.0f, ai = 0.0f, aj = 0.0f, ak = 0.0f;
            for (uint32_t p = 0; p < half_in; ++p) {
                const uint32_t cols[2] = { 2u * p, 2u * p + 1u };
                uint8_t n0 = exp_nibbles[0][(size_t)row * half_in + p];
                uint8_t n1 = exp_nibbles[1][(size_t)row * half_in + p];
                uint8_t n2 = exp_nibbles[2][(size_t)row * half_in + p];
                uint8_t n3 = exp_nibbles[3][(size_t)row * half_in + p];
                uint8_t idx0[2] = { (uint8_t)(n0 & 0x0Fu), (uint8_t)(n0 >> 4) };
                uint8_t idx1[2] = { (uint8_t)(n1 & 0x0Fu), (uint8_t)(n1 >> 4) };
                uint8_t idx2[2] = { (uint8_t)(n2 & 0x0Fu), (uint8_t)(n2 >> 4) };
                uint8_t idx3[2] = { (uint8_t)(n3 & 0x0Fu), (uint8_t)(n3 >> 4) };

                for (int s = 0; s < 2; ++s) {
                    uint32_t c = cols[s];
                    size_t off = (size_t)row * in_q + c;
                    float ww = bf16_from_planes(exp_lut[0][idx0[s]], sign_mant[0][off]);
                    float wi = bf16_from_planes(exp_lut[1][idx1[s]], sign_mant[1][off]);
                    float wj = bf16_from_planes(exp_lut[2][idx2[s]], sign_mant[2][off]);
                    float wk = bf16_from_planes(exp_lut[3][idx3[s]], sign_mant[3][off]);

                    const float *xq = xb + (size_t)c * 4u;
                    float xw = xq[0], xi = xq[1], xj = xq[2], xk = xq[3];

                    /* Hamilton product: (ww + wi*i + wj*j + wk*k) * (xw + xi*i + xj*j + xk*k) */
                    aw += ww * xw - wi * xi - wj * xj - wk * xk;
                    ai += ww * xi + wi * xw + wj * xk - wk * xj;
                    aj += ww * xj - wi * xk + wj * xw + wk * xi;
                    ak += ww * xk + wi * xj - wj * xi + wk * xw;
                }
            }
            float *yq = yb + (size_t)row * 4u;
            yq[0] = aw;
            yq[1] = ai;
            yq[2] = aj;
            yq[3] = ak;
        }
    }
    return GLC_UNI_OK;
}

/* =========================================================================
 * Zero-Refusal BF16 PALETTE4 + Sparse Escape Lane Fused GEMV
 * ========================================================================= */
GLC_UNI_API int glc_uni_fused_gemv_palette4_esc_bf16(
    const uint8_t *exp_nibbles,
    const uint8_t *sign_mant,
    const uint8_t *exp_lut15,
    const uint32_t *esc_row_offsets,
    const uint32_t *esc_cols,
    const uint8_t *esc_exps,
    const float *x,
    float *y,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features
) {
    if (!exp_nibbles || !sign_mant || !exp_lut15 || !esc_row_offsets || !x || !y) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    if ((in_features & 1u) != 0u) return GLC_UNI_ERR_INVALID_ARG;

    const uint32_t half_k = in_features / 2u;
    for (uint32_t b = 0; b < batch; ++b) {
        const float *xb = x + (size_t)b * in_features;
        float *yb = y + (size_t)b * out_features;
        for (uint32_t row = 0; row < out_features; ++row) {
            const uint8_t *en = exp_nibbles + (size_t)row * half_k;
            const uint8_t *sm = sign_mant + (size_t)row * in_features;
            uint32_t esc_ptr = esc_row_offsets[row];
            uint32_t esc_end = esc_row_offsets[row + 1u];
            float acc = 0.0f;

            for (uint32_t p = 0; p < half_k; ++p) {
                uint8_t nib = en[p];
                uint8_t idx0 = (uint8_t)(nib & 0x0Fu);
                uint8_t idx1 = (uint8_t)(nib >> 4);
                uint32_t c0 = 2u * p;
                uint32_t c1 = c0 + 1u;

                uint8_t e0;
                if (idx0 == 15u) {
                    while (esc_ptr < esc_end && esc_cols[esc_ptr] < c0) esc_ptr++;
                    e0 = (esc_ptr < esc_end && esc_cols[esc_ptr] == c0) ? esc_exps[esc_ptr++] : 0u;
                } else {
                    e0 = exp_lut15[idx0];
                }
                uint8_t e1;
                if (idx1 == 15u) {
                    while (esc_ptr < esc_end && esc_cols[esc_ptr] < c1) esc_ptr++;
                    e1 = (esc_ptr < esc_end && esc_cols[esc_ptr] == c1) ? esc_exps[esc_ptr++] : 0u;
                } else {
                    e1 = exp_lut15[idx1];
                }
                acc += bf16_from_planes(e0, sm[c0]) * xb[c0];
                acc += bf16_from_planes(e1, sm[c1]) * xb[c1];
            }
            yb[row] = acc;
        }
    }
    return GLC_UNI_OK;
}

static inline uint32_t peek_bits12_msb(const uint8_t *stream, size_t stream_len, uint32_t bit_pos) {
    size_t byte_pos = (size_t)(bit_pos >> 3);
    uint32_t bit_off = bit_pos & 7u;
    uint32_t b0 = (byte_pos < stream_len) ? (uint32_t)stream[byte_pos] : 0u;
    uint32_t b1 = (byte_pos + 1u < stream_len) ? (uint32_t)stream[byte_pos + 1u] : 0u;
    uint32_t b2 = (byte_pos + 2u < stream_len) ? (uint32_t)stream[byte_pos + 2u] : 0u;
    uint32_t w24 = (b0 << 16) | (b1 << 8) | b2;
    return (w24 >> (12u - bit_off)) & 0xFFFu;
}

GLC_UNI_API int glc_uni_fused_gemv_bw16_huff_gsr64(
    const uint8_t *huff_stream,
    size_t huff_stream_len,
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
) {
    if (!huff_stream || !grp_bit_off || !huff_lut || !cid || !scales || !x || !y) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    if ((in_features & 63u) != 0u) return GLC_UNI_ERR_INVALID_ARG;

    const uint32_t n_blocks16 = in_features / 16u;
    const uint32_t n_groups64 = in_features / 64u;

    for (uint32_t b = 0; b < batch; ++b) {
        const float *xb = x + (size_t)b * in_features;
        float *yb = y + (size_t)b * out_features;
        for (uint32_t row = 0; row < out_features; ++row) {
            const uint32_t *goff = grp_bit_off + (size_t)row * n_groups64;
            const uint8_t *cr = cid + (size_t)row * n_blocks16;
            const float *sr = scales + (size_t)row * n_groups64;
            float total = 0.0f;

            for (uint32_t g = 0; g < n_groups64; ++g) {
                uint32_t bpos = goff[g];
                float grp_acc = 0.0f;
                const uint32_t base_blk = g * 4u;
                for (uint32_t sb = 0; sb < 4u; ++sb) {
                    uint32_t blk = base_blk + sb;
                    uint16_t mask = GLC_RM14_MASKS[cr[blk] & 31u];
                    const float *xb16 = xb + (size_t)blk * 16u;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        uint32_t key = peek_bits12_msb(huff_stream, huff_stream_len, bpos);
                        uint16_t entry = huff_lut[key];
                        int8_t z_val = (int8_t)(entry & 0xFFu);
                        bpos += (uint32_t)(entry >> 8);
                        float parity = (float)((mask >> j) & 1u);
                        grp_acc += (2.0f * (float)z_val + parity) * xb16[j];
                    }
                }
                total += grp_acc * (sr[g] * delta);
            }
            yb[row] = total;
        }
    }
    return GLC_UNI_OK;
}

GLC_UNI_API int glc_uni_bw16_huff_pack_bits(
    const uint8_t *symbols_u8,
    const uint16_t *code_arr256,
    const uint8_t *len_arr256,
    uint32_t out_features,
    uint32_t in_features,
    uint8_t *out_stream,
    size_t out_stream_cap,
    size_t *out_stream_len,
    uint32_t *grp_bit_off
) {
    if (!symbols_u8 || !code_arr256 || !len_arr256 || !out_stream_len) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    if ((in_features & 63u) != 0u) return GLC_UNI_ERR_INVALID_ARG;

    const size_t n_groups = (size_t)out_features * (size_t)(in_features / 64u);
    uint64_t total_bits = 0;

    for (size_t g = 0; g < n_groups; ++g) {
        if (grp_bit_off) {
            if (total_bits >= ((uint64_t)1u << 32)) return GLC_UNI_ERR_BUFFER_SMALL;
            grp_bit_off[g] = (uint32_t)total_bits;
        }
        const uint8_t *sg = symbols_u8 + g * 64u;
        uint64_t gbits = 0;
        for (size_t k = 0; k < 64u; ++k) {
            uint8_t l = len_arr256[sg[k]];
            if (l == 0u || l > 12u) return GLC_UNI_ERR_CORRUPT_STREAM;
            gbits += (uint64_t)l;
        }
        total_bits += gbits;
    }
    if (total_bits >= ((uint64_t)1u << 32)) return GLC_UNI_ERR_BUFFER_SMALL;

    /* +4 trailing guard bytes for safe 24-bit MSB peek in all CPU/Metal/CUDA decoders */
    const size_t req_bytes = (size_t)((total_bits + 7u) >> 3) + 4u;
    *out_stream_len = req_bytes;
    if (!out_stream) return GLC_UNI_OK;
    if (out_stream_cap < req_bytes) return GLC_UNI_ERR_BUFFER_SMALL;

    memset(out_stream, 0, req_bytes);
    uint64_t acc = 0;
    uint32_t acc_bits = 0;
    size_t out_idx = 0;
    const size_t n_elem = (size_t)out_features * (size_t)in_features;

    for (size_t i = 0; i < n_elem; ++i) {
        uint8_t sym = symbols_u8[i];
        uint32_t cl = (uint32_t)len_arr256[sym];
        uint32_t code = (uint32_t)code_arr256[sym];
        acc = (acc << cl) | (uint64_t)code;
        acc_bits += cl;
        while (acc_bits >= 8u) {
            acc_bits -= 8u;
            out_stream[out_idx++] = (uint8_t)((acc >> acc_bits) & 0xFFu);
        }
    }
    if (acc_bits > 0u) {
        out_stream[out_idx++] = (uint8_t)((acc << (8u - acc_bits)) & 0xFFu);
    }
    return GLC_UNI_OK;
}

GLC_UNI_API int glc_uni_bw16_huff_dequant_f32(
    const uint8_t *huff_stream,
    size_t huff_stream_len,
    const uint32_t *grp_bit_off,
    const uint16_t *huff_lut,
    const uint8_t *cid,
    const float *scales,
    float delta,
    float *out_w,
    uint32_t out_features,
    uint32_t in_features
) {
    if (!huff_stream || !grp_bit_off || !huff_lut || !cid || !scales || !out_w) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    if ((in_features & 63u) != 0u) return GLC_UNI_ERR_INVALID_ARG;

    const uint32_t n_blocks16 = in_features / 16u;
    const uint32_t n_groups64 = in_features / 64u;

    for (uint32_t row = 0; row < out_features; ++row) {
        const uint32_t *goff = grp_bit_off + (size_t)row * n_groups64;
        const uint8_t *cr = cid + (size_t)row * n_blocks16;
        const float *sr = scales + (size_t)row * n_groups64;
        float *wr = out_w + (size_t)row * in_features;

        for (uint32_t g = 0; g < n_groups64; ++g) {
            uint32_t bpos = goff[g];
            float gs = sr[g] * delta;
            const uint32_t base_blk = g * 4u;
            for (uint32_t sb = 0; sb < 4u; ++sb) {
                uint32_t blk = base_blk + sb;
                uint16_t mask = GLC_RM14_MASKS[cr[blk] & 31u];
                float *wb = wr + (size_t)blk * 16u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    uint32_t key = peek_bits12_msb(huff_stream, huff_stream_len, bpos);
                    uint16_t entry = huff_lut[key];
                    int8_t z_val = (int8_t)(entry & 0xFFu);
                    bpos += (uint32_t)(entry >> 8);
                    float parity = (float)((mask >> j) & 1u);
                    wb[j] = (2.0f * (float)z_val + parity) * gs;
                }
            }
        }
    }
    return GLC_UNI_OK;
}

GLC_UNI_API int glc_uni_palette4_esc_bf16_dequant_f32(
    const uint8_t *exp_nibbles,
    const uint8_t *sign_mant,
    const uint8_t *exp_lut15,
    const uint32_t *esc_row_offsets,
    const uint32_t *esc_cols,
    const uint8_t *esc_exps,
    float *out_w,
    uint32_t out_features,
    uint32_t in_features
) {
    if (!exp_nibbles || !sign_mant || !exp_lut15 || !esc_row_offsets || !out_w) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    if ((in_features & 1u) != 0u) return GLC_UNI_ERR_INVALID_ARG;

    const uint32_t half_k = in_features / 2u;
    for (uint32_t row = 0; row < out_features; ++row) {
        const uint8_t *en = exp_nibbles + (size_t)row * half_k;
        const uint8_t *sm = sign_mant + (size_t)row * in_features;
        float *wr = out_w + (size_t)row * in_features;
        uint32_t esc_ptr = esc_row_offsets[row];
        uint32_t esc_end = esc_row_offsets[row + 1u];

        for (uint32_t p = 0; p < half_k; ++p) {
            uint8_t nib = en[p];
            uint8_t idx0 = (uint8_t)(nib & 0x0Fu);
            uint8_t idx1 = (uint8_t)(nib >> 4);
            uint32_t c0 = 2u * p;
            uint32_t c1 = c0 + 1u;

            uint8_t e0;
            if (idx0 == 15u) {
                while (esc_ptr < esc_end && esc_cols[esc_ptr] < c0) esc_ptr++;
                e0 = (esc_ptr < esc_end && esc_cols[esc_ptr] == c0) ? esc_exps[esc_ptr++] : 0u;
            } else {
                e0 = exp_lut15[idx0];
            }
            uint8_t e1;
            if (idx1 == 15u) {
                while (esc_ptr < esc_end && esc_cols[esc_ptr] < c1) esc_ptr++;
                e1 = (esc_ptr < esc_end && esc_cols[esc_ptr] == c1) ? esc_exps[esc_ptr++] : 0u;
            } else {
                e1 = exp_lut15[idx1];
            }
            wr[c0] = bf16_from_planes(e0, sm[c0]);
            wr[c1] = bf16_from_planes(e1, sm[c1]);
        }
    }
    return GLC_UNI_OK;
}

/* =========================================================================
 * Phase 1 (F1): Fused RMSNorm + GSR-64 FWHT64, Low-Rank Epilogue, Embed Row
 * ========================================================================= */
static void fwht64_inplace_f32(float v[64]) {
    for (uint32_t stride = 1u; stride < 64u; stride <<= 1) {
        uint32_t step = stride << 1;
        for (uint32_t i = 0u; i < 64u; i += step) {
            for (uint32_t j = 0u; j < stride; ++j) {
                float a = v[i + j];
                float b = v[i + j + stride];
                v[i + j]          = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 64u; ++i) {
        v[i] *= 0.125f; /* 1 / sqrt(64) */
    }
}

GLC_UNI_API int glc_uni_rmsnorm_fwht64_f32(
    const float *x,
    const float *norm_w,
    const int8_t *signs_64,
    float *y,
    uint32_t batch,
    uint32_t hidden_dim,
    float eps,
    int unit_offset
) {
    if (!x || !y || batch == 0u || hidden_dim == 0u || (hidden_dim & 63u) != 0u) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    const uint32_t n_blocks = hidden_dim / 64u;
    for (uint32_t b = 0u; b < batch; ++b) {
        const float *xb = x + (size_t)b * hidden_dim;
        float *yb = y + (size_t)b * hidden_dim;

        double ss = 0.0;
        for (uint32_t j = 0u; j < hidden_dim; ++j) {
            double v = (double)xb[j];
            ss += v * v;
        }
        float inv_rms = (float)(1.0 / sqrt(ss / (double)hidden_dim + (double)eps));

        for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
            uint32_t base = blk * 64u;
            float buf[64];
            for (uint32_t j = 0u; j < 64u; ++j) {
                float val = xb[base + j] * inv_rms;
                if (norm_w) {
                    float w = unit_offset ? (1.0f + norm_w[base + j]) : norm_w[base + j];
                    val *= w;
                }
                if (signs_64) {
                    val *= (signs_64[base + j] < 0) ? -1.0f : 1.0f;
                }
                buf[j] = val;
            }
            fwht64_inplace_f32(buf);
            memcpy(yb + base, buf, 64u * sizeof(float));
        }
    }
    return GLC_UNI_OK;
}

GLC_UNI_API int glc_uni_fused_gemv_bw16_huff_gsr64_lowrank(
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
    const float *x,
    float *y,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features
) {
    int rc = glc_uni_fused_gemv_bw16_huff_gsr64(
        huff_stream, huff_stream_len, grp_bit_off, huff_lut,
        cid, scales, delta, x, y, batch, out_features, in_features
    );
    if (rc != GLC_UNI_OK) return rc;
    if (rank == 0u || !lr_u || !lr_v || lr_scale == 0.0f) {
        return GLC_UNI_OK;
    }

    float *tmp_r = (float *)malloc((size_t)rank * sizeof(float));
    if (!tmp_r) return GLC_UNI_ERR_OOM;

    for (uint32_t b = 0u; b < batch; ++b) {
        const float *xb = x + (size_t)b * in_features;
        float *yb = y + (size_t)b * out_features;

        /* tmp_r[r] = dot(lr_v[r, :], xb) */
        for (uint32_t r = 0u; r < rank; ++r) {
            const float *vr = lr_v + (size_t)r * in_features;
            double acc = 0.0;
            for (uint32_t k = 0u; k < in_features; ++k) {
                acc += (double)vr[k] * (double)xb[k];
            }
            tmp_r[r] = (float)(acc * (double)lr_scale);
        }
        /* yb[row] += dot(lr_u[row, :], tmp_r) */
        for (uint32_t row = 0u; row < out_features; ++row) {
            const float *ur = lr_u + (size_t)row * rank;
            double acc = 0.0;
            for (uint32_t r = 0u; r < rank; ++r) {
                acc += (double)ur[r] * (double)tmp_r[r];
            }
            yb[row] += (float)acc;
        }
    }
    free(tmp_r);
    return GLC_UNI_OK;
}

GLC_UNI_API int glc_uni_bw16_huff_embed_row_f32(
    const uint8_t *huff_stream,
    size_t huff_stream_len,
    const uint32_t *grp_bit_off,
    const uint16_t *huff_lut,
    const uint8_t *cid,
    const float *scales,
    float delta,
    const uint32_t *token_ids,
    uint32_t n_tokens,
    uint32_t vocab_size,
    uint32_t hidden_dim,
    float *out_rows
) {
    if (!huff_stream || !grp_bit_off || !huff_lut || !cid || !scales || !token_ids || !out_rows) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    if (hidden_dim == 0u || (hidden_dim & 63u) != 0u || vocab_size == 0u) {
        return GLC_UNI_ERR_INVALID_ARG;
    }

    const uint32_t n_blocks16 = hidden_dim / 16u;
    const uint32_t n_groups64 = hidden_dim / 64u;

    for (uint32_t t = 0u; t < n_tokens; ++t) {
        uint32_t row = token_ids[t];
        if (row >= vocab_size) return GLC_UNI_ERR_INVALID_ARG;

        const uint32_t *goff = grp_bit_off + (size_t)row * n_groups64;
        const uint8_t *cr    = cid         + (size_t)row * n_blocks16;
        const float *sr      = scales      + (size_t)row * n_groups64;
        float *dst           = out_rows    + (size_t)t   * hidden_dim;

        for (uint32_t g = 0u; g < n_groups64; ++g) {
            uint32_t bpos = goff[g];
            float gs = sr[g] * delta;
            const uint32_t base_blk = g * 4u;
            for (uint32_t sb = 0u; sb < 4u; ++sb) {
                uint32_t blk = base_blk + sb;
                uint16_t mask = GLC_RM14_MASKS[cr[blk] & 31u];
                float *wb = dst + (size_t)blk * 16u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    uint32_t key = peek_bits12_msb(huff_stream, huff_stream_len, bpos);
                    uint16_t entry = huff_lut[key];
                    int8_t z_val = (int8_t)(entry & 0xFFu);
                    bpos += (uint32_t)(entry >> 8);
                    float parity = (float)((mask >> j) & 1u);
                    wb[j] = (2.0f * (float)z_val + parity) * gs;
                }
            }
        }
    }
    return GLC_UNI_OK;
}

int glc_uni_bw16_huff_decode_z_i8(
    const uint8_t *huff_stream,
    size_t huff_stream_len,
    const uint32_t *grp_bit_off,
    const uint16_t *huff_lut,
    int8_t *out_z,
    uint32_t out_features,
    uint32_t in_features
) {
    if (!huff_stream || !grp_bit_off || !huff_lut || !out_z) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    if (out_features == 0u || in_features == 0u || (in_features & 63u) != 0u) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    const uint32_t n_groups = in_features >> 6;
    for (uint32_t row = 0u; row < out_features; ++row) {
        const uint32_t *go_row = grp_bit_off + (size_t)row * n_groups;
        int8_t *z_row = out_z + (size_t)row * in_features;
        for (uint32_t g = 0u; g < n_groups; ++g) {
            uint32_t bpos = go_row[g];
            int8_t *zg = z_row + (size_t)g * 64u;
            for (uint32_t j = 0u; j < 64u; ++j) {
                size_t byte_pos = (size_t)(bpos >> 3);
                uint32_t bit_off = bpos & 7u;
                uint32_t b0 = (byte_pos < huff_stream_len) ? (uint32_t)huff_stream[byte_pos] : 0u;
                uint32_t b1 = (byte_pos + 1u < huff_stream_len) ? (uint32_t)huff_stream[byte_pos + 1u] : 0u;
                uint32_t b2 = (byte_pos + 2u < huff_stream_len) ? (uint32_t)huff_stream[byte_pos + 2u] : 0u;
                uint32_t key = (((b0 << 16) | (b1 << 8) | b2) >> (12u - bit_off)) & 0xFFFu;
                uint16_t entry = huff_lut[key];
                zg[j] = (int8_t)(uint8_t)(entry & 0xFFu);
                bpos += (uint32_t)(entry >> 8);
            }
        }
    }
    return GLC_UNI_OK;
}

typedef struct {
    uint64_t freq;
    int left;
    int right;
    int sym;
} bw16_huff_node_t;

static void bw16_huff_walk_depths(
    const bw16_huff_node_t *nodes,
    int idx,
    int depth,
    uint8_t *lens
) {
    if (nodes[idx].sym >= 0) {
        lens[nodes[idx].sym] = (uint8_t)(depth > 0 ? depth : 1);
        return;
    }
    if (nodes[idx].left >= 0) {
        bw16_huff_walk_depths(nodes, nodes[idx].left, depth + 1, lens);
    }
    if (nodes[idx].right >= 0) {
        bw16_huff_walk_depths(nodes, nodes[idx].right, depth + 1, lens);
    }
}

int glc_uni_bw16_huff_encode_z_i8(
    const int8_t *z_codes,
    uint32_t out_features,
    uint32_t in_features,
    uint8_t *out_stream,
    size_t out_stream_cap,
    size_t *out_stream_len,
    uint32_t *grp_bit_off,
    uint16_t *out_huff_lut
) {
    if (!z_codes || !out_stream_len || !grp_bit_off || !out_huff_lut) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    if (out_features == 0u || in_features == 0u || (in_features & 63u) != 0u) {
        return GLC_UNI_ERR_INVALID_ARG;
    }

    const uint8_t *u8 = (const uint8_t *)z_codes;
    const size_t total = (size_t)out_features * (size_t)in_features;
    uint64_t counts[256];
    memset(counts, 0, sizeof(counts));
    for (size_t i = 0u; i < total; ++i) {
        counts[u8[i]]++;
    }

    int present[256];
    memset(present, 0, sizeof(present));
    int n_present = 0;
    for (int s = 0; s < 256; ++s) {
        if (counts[s] > 0u) {
            present[n_present++] = s;
        }
    }

    uint8_t lens[256];
    memset(lens, 0, sizeof(lens));
    if (n_present == 0) {
        present[0] = 0;
        n_present = 1;
        lens[0] = 1u;
    } else if (n_present == 1) {
        lens[present[0]] = 1u;
    } else {
        /* Build standard Huffman tree (at most 511 nodes for 256 symbols) */
        bw16_huff_node_t nodes[512];
        int active[256];
        memset(nodes, 0, sizeof(nodes));
        memset(active, 0, sizeof(active));
        int n_nodes = 0;
        int n_active = 0;
        for (int i = 0; i < n_present; ++i) {
            int s = present[i];
            nodes[n_nodes].freq = counts[s];
            nodes[n_nodes].left = -1;
            nodes[n_nodes].right = -1;
            nodes[n_nodes].sym = s;
            active[n_active++] = n_nodes++;
        }
        while (n_active > 1 && n_nodes < 512) {
            int m1 = 0;
            for (int i = 1; i < n_active; ++i) {
                if (nodes[active[i]].freq < nodes[active[m1]].freq) {
                    m1 = i;
                }
            }
            int idx1 = active[m1];
            active[m1] = active[--n_active];

            int m2 = 0;
            for (int i = 1; i < n_active; ++i) {
                if (nodes[active[i]].freq < nodes[active[m2]].freq) {
                    m2 = i;
                }
            }
            int idx2 = active[m2];
            active[m2] = active[--n_active];

            nodes[n_nodes].freq = nodes[idx1].freq + nodes[idx2].freq;
            nodes[n_nodes].left = idx1;
            nodes[n_nodes].right = idx2;
            nodes[n_nodes].sym = -1;
            active[n_active++] = n_nodes++;
        }
        if (n_active > 0) {
            bw16_huff_walk_depths(nodes, active[0], 0, lens);
        }

        /* Enforce LMAX = 12 via Kraft budget repair */
        const uint32_t LMAX = 12u;
        const uint32_t budget = 1u << LMAX;
        uint32_t kraft = 0u;
        for (int i = 0; i < n_present; ++i) {
            int s = present[i];
            if (lens[s] > LMAX) {
                lens[s] = (uint8_t)LMAX;
            }
            kraft += (1u << (LMAX - lens[s]));
        }

        /* Sort present symbols ascending by frequency */
        for (int i = 1; i < n_present; ++i) {
            int key = present[i];
            int j = i - 1;
            while (j >= 0 && counts[present[j]] > counts[key]) {
                present[j + 1] = present[j];
                j--;
            }
            present[j + 1] = key;
        }

        while (kraft > budget) {
            int progressed = 0;
            for (int i = 0; i < n_present; ++i) {
                int s = present[i];
                if (lens[s] < LMAX) {
                    uint32_t old_w = 1u << (LMAX - lens[s]);
                    lens[s]++;
                    uint32_t new_w = 1u << (LMAX - lens[s]);
                    kraft -= (old_w - new_w);
                    progressed = 1;
                    if (kraft <= budget) break;
                }
            }
            if (!progressed) {
                return GLC_UNI_ERR_CORRUPT_STREAM;
            }
        }
        while (kraft < budget) {
            int progressed = 0;
            for (int i = n_present - 1; i >= 0; --i) {
                int s = present[i];
                if (lens[s] > 1u) {
                    uint32_t add = 1u << (LMAX - lens[s]);
                    if (kraft + add <= budget) {
                        lens[s]--;
                        kraft += add;
                        progressed = 1;
                    }
                }
            }
            if (!progressed) break;
        }
    }

    /* Assign canonical codes ordered by (length, symbol) and populate 4096-entry LUT */
    uint16_t code_u16[256];
    memset(code_u16, 0, sizeof(code_u16));
    memset(out_huff_lut, 0, 4096u * sizeof(uint16_t));

    uint32_t code_val = 0u;
    uint32_t prev_len = 0u;
    for (uint32_t clen = 1u; clen <= 12u; ++clen) {
        for (int s = 0; s < 256; ++s) {
            if (lens[s] == clen) {
                code_val <<= (clen - prev_len);
                code_u16[s] = (uint16_t)code_val;
                uint32_t shift = 12u - clen;
                uint32_t lo = code_val << shift;
                uint32_t hi = lo + (1u << shift);
                uint16_t lut_val = (uint16_t)((clen << 8) | (uint32_t)(s & 0xFF));
                for (uint32_t k = lo; k < hi; ++k) {
                    out_huff_lut[k] = lut_val;
                }
                code_val++;
                prev_len = clen;
            }
        }
    }

    return glc_uni_bw16_huff_pack_bits(
        u8,
        code_u16,
        lens,
        out_features,
        in_features,
        out_stream,
        out_stream_cap,
        out_stream_len,
        grp_bit_off
    );
}

static void bf16_write_u64_le(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = (uint8_t)((v >> (8 * i)) & 0xFFu);
    }
}

static uint64_t bf16_read_u64_le(const uint8_t *p) {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) {
        v |= ((uint64_t)p[i]) << (8 * i);
    }
    return v;
}

static int bf16_encode_plane(
    const uint8_t *plane,
    size_t n_elems,
    uint8_t *out_coder,
    uint8_t **out_buf,
    size_t *out_len
) {
    if (!plane || n_elems == 0u || !out_coder || !out_buf || !out_len) {
        return GLC_UNI_ERR_INVALID_ARG;
    }

    /* Check CONST (1 byte) */
    int is_const = 1;
    uint8_t first = plane[0];
    for (size_t i = 1u; i < n_elems; ++i) {
        if (plane[i] != first) {
            is_const = 0;
            break;
        }
    }
    if (is_const) {
        uint8_t *buf = (uint8_t *)malloc(1u);
        if (!buf) return GLC_UNI_ERR_OOM;
        buf[0] = first;
        *out_coder = (uint8_t)GLC_UNI_BF16_CODER_CONST;
        *out_buf = buf;
        *out_len = 1u;
        return GLC_UNI_OK;
    }

    /* Baseline: RAW */
    uint8_t best_coder = (uint8_t)GLC_UNI_BF16_CODER_RAW;
    size_t best_len = n_elems;
    uint8_t *best_buf = NULL;

    /* Candidate 1: PALETTE4 (strictly smaller than best_len) */
    if (n_elems <= UINT32_MAX) {
        size_t pal_cap = 5u + 16u + (n_elems + 1u) / 2u;
        if (pal_cap < best_len) {
            uint8_t *pal_buf = (uint8_t *)malloc(pal_cap);
            if (!pal_buf) return GLC_UNI_ERR_OOM;
            size_t pal_written = 0u;
            int rc = glc_uni_palette4_encode(plane, n_elems, pal_buf, pal_cap, &pal_written);
            if (rc == GLC_UNI_OK && pal_written < best_len) {
                best_coder = (uint8_t)GLC_UNI_BF16_CODER_PALETTE4;
                best_len = pal_written;
                best_buf = pal_buf;
            } else {
                free(pal_buf);
            }
        }
    }

    /* Candidate 2: RANS16 (strictly smaller than best_len) */
    if (n_elems <= UINT32_MAX) {
        /* Upper bound for rANS header + compressed bytes; only keep if < best_len */
        size_t rans_cap = n_elems + 2048u;
        uint8_t *rans_buf = (uint8_t *)malloc(rans_cap);
        if (!rans_buf) {
            free(best_buf);
            return GLC_UNI_ERR_OOM;
        }
        size_t rans_written = 0u;
        int rc = glc_uni_rans16_encode(plane, n_elems, rans_buf, rans_cap, &rans_written);
        if (rc == GLC_UNI_OK && rans_written < best_len) {
            free(best_buf);
            best_coder = (uint8_t)GLC_UNI_BF16_CODER_RANS16;
            best_len = rans_written;
            best_buf = rans_buf;
        } else {
            free(rans_buf);
        }
    }

    if (best_coder == (uint8_t)GLC_UNI_BF16_CODER_RAW) {
        uint8_t *raw_buf = (uint8_t *)malloc(n_elems);
        if (!raw_buf) return GLC_UNI_ERR_OOM;
        memcpy(raw_buf, plane, n_elems);
        best_buf = raw_buf;
        best_len = n_elems;
    }

    *out_coder = best_coder;
    *out_buf = best_buf;
    *out_len = best_len;
    return GLC_UNI_OK;
}

static int bf16_decode_plane(
    uint8_t coder,
    const uint8_t *blob,
    size_t blob_len,
    uint8_t *dst,
    size_t n_elems
) {
    if (!blob || !dst || n_elems == 0u) return GLC_UNI_ERR_INVALID_ARG;
    if (coder == (uint8_t)GLC_UNI_BF16_CODER_RAW) {
        if (blob_len != n_elems) return GLC_UNI_ERR_CORRUPT_STREAM;
        memcpy(dst, blob, n_elems);
        return GLC_UNI_OK;
    }
    if (coder == (uint8_t)GLC_UNI_BF16_CODER_CONST) {
        if (blob_len != 1u) return GLC_UNI_ERR_CORRUPT_STREAM;
        memset(dst, blob[0], n_elems);
        return GLC_UNI_OK;
    }
    if (coder == (uint8_t)GLC_UNI_BF16_CODER_PALETTE4) {
        size_t out_syms = 0u;
        int rc = glc_uni_palette4_decode(blob, blob_len, dst, n_elems, &out_syms);
        if (rc != GLC_UNI_OK || out_syms != n_elems) return GLC_UNI_ERR_CORRUPT_STREAM;
        return GLC_UNI_OK;
    }
    if (coder == (uint8_t)GLC_UNI_BF16_CODER_RANS16) {
        size_t out_syms = 0u;
        int rc = glc_uni_rans16_decode(blob, blob_len, dst, n_elems, &out_syms);
        if (rc != GLC_UNI_OK || out_syms != n_elems) return GLC_UNI_ERR_CORRUPT_STREAM;
        return GLC_UNI_OK;
    }
    return GLC_UNI_ERR_CORRUPT_STREAM;
}

GLC_UNI_API int glc_uni_bf16_encode(
    const uint8_t *src_bf16,
    size_t n_elems,
    uint8_t *dst,
    size_t dst_cap,
    size_t *out_written
) {
    if (!src_bf16 || n_elems == 0u || !dst || !out_written) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    if (n_elems > SIZE_MAX / 2u) {
        return GLC_UNI_ERR_INVALID_ARG;
    }

    uint8_t *exp_plane = (uint8_t *)malloc(n_elems);
    uint8_t *sm_plane = (uint8_t *)malloc(n_elems);
    if (!exp_plane || !sm_plane) {
        free(exp_plane);
        free(sm_plane);
        return GLC_UNI_ERR_OOM;
    }

    for (size_t i = 0u; i < n_elems; ++i) {
        uint16_t u = (uint16_t)((uint16_t)src_bf16[2u * i] | (uint16_t)((uint16_t)src_bf16[2u * i + 1u] << 8));
        exp_plane[i] = (uint8_t)((u >> 7) & 0xFFu);
        sm_plane[i] = (uint8_t)(((u >> 8) & 0x80u) | (u & 0x7Fu));
    }

    uint8_t exp_coder = 0u, sm_coder = 0u;
    uint8_t *exp_buf = NULL, *sm_buf = NULL;
    size_t exp_len = 0u, sm_len = 0u;

    int rc = bf16_encode_plane(exp_plane, n_elems, &exp_coder, &exp_buf, &exp_len);
    free(exp_plane);
    if (rc != GLC_UNI_OK) {
        free(sm_plane);
        return rc;
    }

    rc = bf16_encode_plane(sm_plane, n_elems, &sm_coder, &sm_buf, &sm_len);
    free(sm_plane);
    if (rc != GLC_UNI_OK) {
        free(exp_buf);
        return rc;
    }

    if (exp_len > SIZE_MAX - GLC_UNI_BF16_HEADER_BYTES ||
        sm_len > SIZE_MAX - GLC_UNI_BF16_HEADER_BYTES - exp_len) {
        free(exp_buf);
        free(sm_buf);
        return GLC_UNI_ERR_BUFFER_SMALL;
    }
    size_t total = GLC_UNI_BF16_HEADER_BYTES + exp_len + sm_len;
    if (total > dst_cap) {
        free(exp_buf);
        free(sm_buf);
        return GLC_UNI_ERR_BUFFER_SMALL;
    }

    static const uint8_t kMagic[8] = {'G', 'L', 'C', '-', 'B', 'F', '1', '6'};
    memcpy(dst, kMagic, 8u);
    dst[8] = 1u;
    dst[9] = exp_coder;
    dst[10] = sm_coder;
    dst[11] = 0u;
    memset(dst + 12u, 0, 4u);
    bf16_write_u64_le(dst + 16u, (uint64_t)n_elems);
    bf16_write_u64_le(dst + 24u, (uint64_t)exp_len);
    memcpy(dst + GLC_UNI_BF16_HEADER_BYTES, exp_buf, exp_len);
    memcpy(dst + GLC_UNI_BF16_HEADER_BYTES + exp_len, sm_buf, sm_len);

    free(exp_buf);
    free(sm_buf);
    *out_written = total;
    return GLC_UNI_OK;
}

GLC_UNI_API int glc_uni_bf16_decode(
    const uint8_t *frame,
    size_t frame_len,
    uint8_t *dst_bf16,
    size_t dst_cap,
    size_t *out_elems
) {
    if (!frame || !dst_bf16 || !out_elems) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    if (frame_len < GLC_UNI_BF16_HEADER_BYTES) {
        return GLC_UNI_ERR_CORRUPT_STREAM;
    }
    static const uint8_t kMagic[8] = {'G', 'L', 'C', '-', 'B', 'F', '1', '6'};
    if (memcmp(frame, kMagic, 8u) != 0) {
        return GLC_UNI_ERR_CORRUPT_STREAM;
    }
    if (frame[8] != 1u || frame[11] != 0u ||
        frame[12] != 0u || frame[13] != 0u || frame[14] != 0u || frame[15] != 0u) {
        return GLC_UNI_ERR_CORRUPT_STREAM;
    }

    uint8_t exp_coder = frame[9];
    uint8_t sm_coder = frame[10];
    uint64_t n_elems_u64 = bf16_read_u64_le(frame + 16u);
    uint64_t exp_len_u64 = bf16_read_u64_le(frame + 24u);
    if (n_elems_u64 == 0u || n_elems_u64 > SIZE_MAX / 2u) {
        return GLC_UNI_ERR_CORRUPT_STREAM;
    }
    size_t n_elems = (size_t)n_elems_u64;
    if (2u * n_elems > dst_cap) {
        return GLC_UNI_ERR_BUFFER_SMALL;
    }
    size_t body_len = frame_len - GLC_UNI_BF16_HEADER_BYTES;
    if (exp_len_u64 > body_len) {
        return GLC_UNI_ERR_CORRUPT_STREAM;
    }
    size_t exp_len = (size_t)exp_len_u64;
    size_t sm_len = body_len - exp_len;
    if (exp_len == 0u || sm_len == 0u) {
        return GLC_UNI_ERR_CORRUPT_STREAM;
    }

    uint8_t *exp_plane = (uint8_t *)malloc(n_elems);
    uint8_t *sm_plane = (uint8_t *)malloc(n_elems);
    if (!exp_plane || !sm_plane) {
        free(exp_plane);
        free(sm_plane);
        return GLC_UNI_ERR_OOM;
    }

    int rc = bf16_decode_plane(
        exp_coder, frame + GLC_UNI_BF16_HEADER_BYTES, exp_len, exp_plane, n_elems
    );
    if (rc != GLC_UNI_OK) {
        free(exp_plane);
        free(sm_plane);
        return rc;
    }
    rc = bf16_decode_plane(
        sm_coder, frame + GLC_UNI_BF16_HEADER_BYTES + exp_len, sm_len, sm_plane, n_elems
    );
    if (rc != GLC_UNI_OK) {
        free(exp_plane);
        free(sm_plane);
        return rc;
    }

    for (size_t i = 0u; i < n_elems; ++i) {
        uint16_t u = (uint16_t)(((uint16_t)(sm_plane[i] & 0x80u) << 8) |
                                ((uint16_t)exp_plane[i] << 7) |
                                (uint16_t)(sm_plane[i] & 0x7Fu));
        dst_bf16[2u * i] = (uint8_t)(u & 0xFFu);
        dst_bf16[2u * i + 1u] = (uint8_t)(u >> 8);
    }

    free(exp_plane);
    free(sm_plane);
    *out_elems = n_elems;
    return GLC_UNI_OK;
}
