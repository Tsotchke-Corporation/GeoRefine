/*
 * ggml_e4m8_bw16.c — C17 reference & CPU kernels for GGML_TYPE_BF16_E4M8 and GGML_TYPE_BW16_PACK6.
 *
 * Zero external dependencies beyond standard C17 headers.
 * Strict-aliasing safe, little-endian bit-exact parity with Metal and CUDA backends.
 */

#include "ggml_e4m8_bw16.h"

#include <stdlib.h>
#include <string.h>

/* 32-entry RM(1,4) first-order Reed-Muller codeword masks */
const uint16_t ggml_bw16_rm14_masks[32] = {
    0x0000u, 0xAAAAu, 0xCCCCu, 0x6666u, 0xF0F0u, 0x5A5Au, 0x3C3Cu, 0x9696u,
    0xFF00u, 0x55AAu, 0x33CCu, 0x9966u, 0x0FF0u, 0xA55Au, 0xC33Cu, 0x6996u,
    0xFFFFu, 0x5555u, 0x3333u, 0x9999u, 0x0F0Fu, 0xA5A5u, 0xC3C3u, 0x6969u,
    0x00FFu, 0xAA55u, 0xCC33u, 0x6699u, 0xF00Fu, 0x5AA5u, 0x3CC3u, 0x9669u,
};

/* 64-element sequency permutation: bitrev6(j ^ (j >> 1)) */
const uint8_t ggml_fwht64_sequency_perm[64] = {
     0u, 32u, 48u, 16u, 24u, 56u, 40u,  8u, 12u, 44u, 60u, 28u, 20u, 52u, 36u,  4u,
     6u, 38u, 54u, 22u, 30u, 62u, 46u, 14u, 10u, 42u, 58u, 26u, 18u, 50u, 34u,  2u,
     3u, 35u, 51u, 19u, 27u, 59u, 43u, 11u, 15u, 47u, 63u, 31u, 23u, 55u, 39u,  7u,
     5u, 37u, 53u, 21u, 29u, 61u, 45u, 13u,  9u, 41u, 57u, 25u, 17u, 49u, 33u,  1u,
};

static inline float ggml_u32_as_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float ggml_bf16_u16_to_f32(uint16_t b) {
    return ggml_u32_as_f32(((uint32_t)b) << 16);
}

/* =========================================================================
 * GGML_TYPE_BF16_E4M8 (Bit-Exact Clear)
 * ========================================================================= */

static void e4m8_build_top15_lut(
    const uint16_t *w_bf16,
    size_t          n_elem,
    uint32_t        lut_out[16],
    uint8_t         inv_out[256],
    uint32_t       *n_escapes_out)
{
    uint64_t counts[256];
    memset(counts, 0, sizeof(counts));

    for (size_t i = 0; i < n_elem; ++i) {
        uint8_t exp = (uint8_t)((w_bf16[i] >> 7) & 0xFFu);
        counts[exp] += 1u;
    }

    uint8_t used[256];
    memset(used, 0, sizeof(used));
    memset(inv_out, 0, 256);
    lut_out[0] = 0u;

    uint64_t covered = 0u;
    for (uint32_t slot = 1u; slot < 16u; ++slot) {
        int      best_e = -1;
        uint64_t best_c = 0u;
        for (int e = 0; e < 256; ++e) {
            if (!used[e] && (best_e < 0 || counts[e] > best_c)) {
                best_e = e;
                best_c = counts[e];
            }
        }
        if (best_e < 0) {
            lut_out[slot] = 0u;
            continue;
        }
        used[best_e]    = 1u;
        lut_out[slot]   = ((uint32_t)best_e) << 23;
        inv_out[best_e] = (uint8_t)slot;
        covered        += best_c;
    }

    if (n_escapes_out != NULL) {
        uint64_t esc = (uint64_t)n_elem - covered;
        *n_escapes_out = (esc > (uint64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)esc;
    }
}

uint32_t ggml_bf16_e4m8_count_escapes(
    const uint16_t *w_bf16,
    uint32_t        n_rows,
    uint32_t        n_cols,
    uint32_t        lut_out[16])
{
    if (w_bf16 == NULL || lut_out == NULL || n_rows == 0u || n_cols == 0u || (n_cols % QK_BF16_E4M8) != 0u) {
        return UINT32_MAX;
    }
    uint8_t  inv[256];
    uint32_t n_esc = 0u;
    e4m8_build_top15_lut(w_bf16, (size_t)n_rows * (size_t)n_cols, lut_out, inv, &n_esc);
    return n_esc;
}

int ggml_bf16_e4m8_pack(
    const uint16_t  *w_bf16,
    uint32_t         n_rows,
    uint32_t         n_cols,
    block_bf16_e4m8 *blocks_out,
    uint32_t         lut_out[16],
    uint32_t        *row_ptr_out,
    uint16_t        *esc_col_out,
    uint16_t        *esc_val_out,
    uint32_t         esc_cap,
    uint32_t        *n_escapes_out)
{
    if (w_bf16 == NULL || blocks_out == NULL || lut_out == NULL || row_ptr_out == NULL ||
        n_rows == 0u || n_cols == 0u || (n_cols % QK_BF16_E4M8) != 0u || n_cols > 65536u) {
        return -1;
    }

    uint8_t  inv[256];
    uint32_t n_esc_expected = 0u;
    e4m8_build_top15_lut(w_bf16, (size_t)n_rows * (size_t)n_cols, lut_out, inv, &n_esc_expected);

    if (n_esc_expected > 0u && (esc_col_out == NULL || esc_val_out == NULL || esc_cap < n_esc_expected)) {
        if (n_escapes_out != NULL) {
            *n_escapes_out = n_esc_expected;
        }
        return -2;
    }

    const uint32_t n_blk = n_cols / QK_BF16_E4M8;
    uint32_t       esc_cursor = 0u;
    row_ptr_out[0] = 0u;

    for (uint32_t r = 0u; r < n_rows; ++r) {
        const uint16_t  *w_row = w_bf16 + (size_t)r * (size_t)n_cols;
        block_bf16_e4m8 *b_row = blocks_out + (size_t)r * (size_t)n_blk;

        for (uint32_t blk = 0u; blk < n_blk; ++blk) {
            block_bf16_e4m8 *bp = &b_row[blk];
            const uint32_t   col_base = blk * QK_BF16_E4M8;

            /* 32 lanes x 8 weights = 256 weights per block */
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t c0 = col_base + lane * 8u;
                uint32_t       s0 = 0u;
                uint32_t       s1 = 0u;
                uint32_t       nb = 0u;

                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t col = c0 + j;
                    const uint16_t w   = w_row[col];
                    const uint8_t  exp = (uint8_t)((w >> 7) & 0xFFu);
                    const uint8_t  code = inv[exp];
                    uint8_t        smb_byte;

                    if (code == 0u) {
                        smb_byte = 0u;
                        esc_col_out[esc_cursor] = (uint16_t)col;
                        esc_val_out[esc_cursor] = w;
                        esc_cursor += 1u;
                    } else {
                        smb_byte = (uint8_t)(((w >> 8) & 0x80u) | (w & 0x7Fu));
                    }

                    if (j < 4u) {
                        s0 |= ((uint32_t)smb_byte) << (j * 8u);
                    } else {
                        s1 |= ((uint32_t)smb_byte) << ((j - 4u) * 8u);
                    }
                    nb |= ((uint32_t)(code & 0x0Fu)) << (j * 4u);
                }

                bp->smb[lane * 2u + 0u] = s0;
                bp->smb[lane * 2u + 1u] = s1;
                bp->nib[lane]           = nb;
            }
        }
        row_ptr_out[r + 1u] = esc_cursor;
    }

    if (n_escapes_out != NULL) {
        *n_escapes_out = esc_cursor;
    }
    return 0;
}

int ggml_bf16_e4m8_dequant_u16(
    const block_bf16_e4m8 *blocks,
    const uint32_t         lut[16],
    const uint32_t        *row_ptr,
    const uint16_t        *esc_col,
    const uint16_t        *esc_val,
    uint32_t               n_rows,
    uint32_t               n_cols,
    uint16_t              *out_bf16)
{
    if (blocks == NULL || lut == NULL || out_bf16 == NULL ||
        n_rows == 0u || n_cols == 0u || (n_cols % QK_BF16_E4M8) != 0u) {
        return -1;
    }

    uint16_t elut16[16];
    for (uint32_t i = 0u; i < 16u; ++i) {
        elut16[i] = (uint16_t)(lut[i] >> 16); /* exponent in BF16 bits [14:7] */
    }

    const uint32_t n_blk = n_cols / QK_BF16_E4M8;

    for (uint32_t r = 0u; r < n_rows; ++r) {
        const block_bf16_e4m8 *b_row = blocks + (size_t)r * (size_t)n_blk;
        uint16_t              *dst   = out_bf16 + (size_t)r * (size_t)n_cols;

        for (uint32_t blk = 0u; blk < n_blk; ++blk) {
            const block_bf16_e4m8 *bp = &b_row[blk];
            const uint32_t         col_base = blk * QK_BF16_E4M8;

            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t s0 = bp->smb[lane * 2u + 0u];
                const uint32_t s1 = bp->smb[lane * 2u + 1u];
                const uint32_t nb = bp->nib[lane];
                const uint32_t c0 = col_base + lane * 8u;

                dst[c0 + 0u] = (uint16_t)(((s0 & 0x00000080u) <<  8) | elut16[(nb >>  0) & 0xFu] | ((s0 >>  0) & 0x7Fu));
                dst[c0 + 1u] = (uint16_t)(((s0 & 0x00008000u)      ) | elut16[(nb >>  4) & 0xFu] | ((s0 >>  8) & 0x7Fu));
                dst[c0 + 2u] = (uint16_t)(((s0 & 0x00800000u) >>  8) | elut16[(nb >>  8) & 0xFu] | ((s0 >> 16) & 0x7Fu));
                dst[c0 + 3u] = (uint16_t)(((s0 & 0x80000000u) >> 16) | elut16[(nb >> 12) & 0xFu] | ((s0 >> 24) & 0x7Fu));
                dst[c0 + 4u] = (uint16_t)(((s1 & 0x00000080u) <<  8) | elut16[(nb >> 16) & 0xFu] | ((s1 >>  0) & 0x7Fu));
                dst[c0 + 5u] = (uint16_t)(((s1 & 0x00008000u)      ) | elut16[(nb >> 20) & 0xFu] | ((s1 >>  8) & 0x7Fu));
                dst[c0 + 6u] = (uint16_t)(((s1 & 0x00800000u) >>  8) | elut16[(nb >> 24) & 0xFu] | ((s1 >> 16) & 0x7Fu));
                dst[c0 + 7u] = (uint16_t)(((s1 & 0x80000000u) >> 16) | elut16[(nb >> 28) & 0xFu] | ((s1 >> 24) & 0x7Fu));
            }
        }

        if (row_ptr != NULL && esc_col != NULL && esc_val != NULL) {
            const uint32_t ea = row_ptr[r];
            const uint32_t eb = row_ptr[r + 1u];
            for (uint32_t ei = ea; ei < eb; ++ei) {
                dst[esc_col[ei]] = esc_val[ei];
            }
        }
    }

    return 0;
}

int ggml_bf16_e4m8_dequant_f32(
    const block_bf16_e4m8 *blocks,
    const uint32_t         lut[16],
    const uint32_t        *row_ptr,
    const uint16_t        *esc_col,
    const uint16_t        *esc_val,
    uint32_t               n_rows,
    uint32_t               n_cols,
    float                 *out_f32)
{
    if (blocks == NULL || lut == NULL || out_f32 == NULL ||
        n_rows == 0u || n_cols == 0u || (n_cols % QK_BF16_E4M8) != 0u) {
        return -1;
    }

    const uint32_t n_blk = n_cols / QK_BF16_E4M8;

    for (uint32_t r = 0u; r < n_rows; ++r) {
        const block_bf16_e4m8 *b_row = blocks + (size_t)r * (size_t)n_blk;
        float                 *dst   = out_f32 + (size_t)r * (size_t)n_cols;

        for (uint32_t blk = 0u; blk < n_blk; ++blk) {
            const block_bf16_e4m8 *bp = &b_row[blk];
            const uint32_t         col_base = blk * QK_BF16_E4M8;

            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t s0 = bp->smb[lane * 2u + 0u];
                const uint32_t s1 = bp->smb[lane * 2u + 1u];
                const uint32_t nb = bp->nib[lane];
                const uint32_t c0 = col_base + lane * 8u;

                dst[c0 + 0u] = ggml_u32_as_f32(((s0 & 0x00000080u) << 24) | lut[(nb >>  0) & 0xFu] | ((s0 & 0x0000007Fu) << 16));
                dst[c0 + 1u] = ggml_u32_as_f32(((s0 & 0x00008000u) << 16) | lut[(nb >>  4) & 0xFu] | ((s0 & 0x00007F00u) <<  8));
                dst[c0 + 2u] = ggml_u32_as_f32(((s0 & 0x00800000u) <<  8) | lut[(nb >>  8) & 0xFu] | ((s0 & 0x007F0000u)      ));
                dst[c0 + 3u] = ggml_u32_as_f32(((s0 & 0x80000000u)      ) | lut[(nb >> 12) & 0xFu] | ((s0 & 0x7F000000u) >>  8));
                dst[c0 + 4u] = ggml_u32_as_f32(((s1 & 0x00000080u) << 24) | lut[(nb >> 16) & 0xFu] | ((s1 & 0x0000007Fu) << 16));
                dst[c0 + 5u] = ggml_u32_as_f32(((s1 & 0x00008000u) << 16) | lut[(nb >> 20) & 0xFu] | ((s1 & 0x00007F00u) <<  8));
                dst[c0 + 6u] = ggml_u32_as_f32(((s1 & 0x00800000u) <<  8) | lut[(nb >> 24) & 0xFu] | ((s1 & 0x007F0000u)      ));
                dst[c0 + 7u] = ggml_u32_as_f32(((s1 & 0x80000000u)      ) | lut[(nb >> 28) & 0xFu] | ((s1 & 0x7F000000u) >>  8));
            }
        }

        if (row_ptr != NULL && esc_col != NULL && esc_val != NULL) {
            const uint32_t ea = row_ptr[r];
            const uint32_t eb = row_ptr[r + 1u];
            for (uint32_t ei = ea; ei < eb; ++ei) {
                dst[esc_col[ei]] = ggml_bf16_u16_to_f32(esc_val[ei]);
            }
        }
    }

    return 0;
}

void ggml_vec_dot_bf16_e4m8_f32(
    uint32_t               n_cols,
    float                 *s,
    const block_bf16_e4m8 *row_blocks,
    const uint32_t         lut[16],
    uint32_t               esc_begin,
    uint32_t               esc_end,
    const uint16_t        *esc_col,
    const uint16_t        *esc_val,
    const float           *x)
{
    const uint32_t n_blk = n_cols / QK_BF16_E4M8;
    float          acc0  = 0.0f;
    float          acc1  = 0.0f;
    float          acc2  = 0.0f;
    float          acc3  = 0.0f;

    for (uint32_t blk = 0u; blk < n_blk; ++blk) {
        const block_bf16_e4m8 *bp = &row_blocks[blk];
        const float           *xb = x + (size_t)blk * (size_t)QK_BF16_E4M8;

        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const uint32_t s0 = bp->smb[lane * 2u + 0u];
            const uint32_t s1 = bp->smb[lane * 2u + 1u];
            const uint32_t nb = bp->nib[lane];
            const float   *xl = xb + lane * 8u;

            const float fw0 = ggml_u32_as_f32(((s0 & 0x00000080u) << 24) | lut[(nb >>  0) & 0xFu] | ((s0 & 0x0000007Fu) << 16));
            const float fw1 = ggml_u32_as_f32(((s0 & 0x00008000u) << 16) | lut[(nb >>  4) & 0xFu] | ((s0 & 0x00007F00u) <<  8));
            const float fw2 = ggml_u32_as_f32(((s0 & 0x00800000u) <<  8) | lut[(nb >>  8) & 0xFu] | ((s0 & 0x007F0000u)      ));
            const float fw3 = ggml_u32_as_f32(((s0 & 0x80000000u)      ) | lut[(nb >> 12) & 0xFu] | ((s0 & 0x7F000000u) >>  8));
            const float fw4 = ggml_u32_as_f32(((s1 & 0x00000080u) << 24) | lut[(nb >> 16) & 0xFu] | ((s1 & 0x0000007Fu) << 16));
            const float fw5 = ggml_u32_as_f32(((s1 & 0x00008000u) << 16) | lut[(nb >> 20) & 0xFu] | ((s1 & 0x00007F00u) <<  8));
            const float fw6 = ggml_u32_as_f32(((s1 & 0x00800000u) <<  8) | lut[(nb >> 24) & 0xFu] | ((s1 & 0x007F0000u)      ));
            const float fw7 = ggml_u32_as_f32(((s1 & 0x80000000u)      ) | lut[(nb >> 28) & 0xFu] | ((s1 & 0x7F000000u) >>  8));

            acc0 += fw0 * xl[0] + fw4 * xl[4];
            acc1 += fw1 * xl[1] + fw5 * xl[5];
            acc2 += fw2 * xl[2] + fw6 * xl[6];
            acc3 += fw3 * xl[3] + fw7 * xl[7];
        }
    }

    float sum = (acc0 + acc1) + (acc2 + acc3);

    if (esc_col != NULL && esc_val != NULL) {
        for (uint32_t ei = esc_begin; ei < esc_end; ++ei) {
            sum += ggml_bf16_u16_to_f32(esc_val[ei]) * x[esc_col[ei]];
        }
    }

    *s = sum;
}

int ggml_mul_mv_bf16_e4m8_f32(
    const block_bf16_e4m8 *blocks,
    const uint32_t         lut[16],
    const uint32_t        *row_ptr,
    const uint16_t        *esc_col,
    const uint16_t        *esc_val,
    uint32_t               n_rows,
    uint32_t               n_cols,
    const float           *x,
    float                 *y)
{
    if (blocks == NULL || lut == NULL || x == NULL || y == NULL ||
        n_rows == 0u || n_cols == 0u || (n_cols % QK_BF16_E4M8) != 0u) {
        return -1;
    }

    const uint32_t n_blk = n_cols / QK_BF16_E4M8;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const uint32_t ea = (row_ptr != NULL) ? row_ptr[r] : 0u;
        const uint32_t eb = (row_ptr != NULL) ? row_ptr[r + 1u] : 0u;
        ggml_vec_dot_bf16_e4m8_f32(
            n_cols,
            &y[r],
            blocks + (size_t)r * (size_t)n_blk,
            lut,
            ea,
            eb,
            esc_col,
            esc_val,
            x);
    }
    return 0;
}

/* =========================================================================
 * GGML_TYPE_BW16_PACK6 (Certified Lossless Facet)
 * ========================================================================= */

uint32_t ggml_bw16_pack6_count_escapes(
    const int8_t *z_codes,
    uint32_t      n_rows,
    uint32_t      n_cols)
{
    if (z_codes == NULL || n_rows == 0u || n_cols == 0u || (n_cols % QK_BW16_PACK6) != 0u) {
        return UINT32_MAX;
    }
    const size_t n_elem = (size_t)n_rows * (size_t)n_cols;
    uint64_t     cnt    = 0u;
    for (size_t i = 0; i < n_elem; ++i) {
        if (z_codes[i] < -31 || z_codes[i] > 31) {
            cnt += 1u;
        }
    }
    return (cnt > (uint64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)cnt;
}

int ggml_bw16_pack6_pack(
    const int8_t *z_codes,
    uint32_t      n_rows,
    uint32_t      n_cols,
    uint32_t     *p0_out,
    uint32_t     *p1_out,
    uint32_t     *p2_out,
    uint32_t     *esc_row_ptr_out,
    uint16_t     *esc_col_out,
    int8_t       *esc_z_out,
    uint32_t      esc_cap,
    uint32_t     *n_escapes_out)
{
    if (z_codes == NULL || p0_out == NULL || p1_out == NULL || p2_out == NULL ||
        esc_row_ptr_out == NULL || n_rows == 0u || n_cols == 0u ||
        (n_cols % QK_BW16_PACK6) != 0u || n_cols > 65536u) {
        return -1;
    }

    const uint32_t n_esc_expected = ggml_bw16_pack6_count_escapes(z_codes, n_rows, n_cols);
    if (n_esc_expected > 0u && (esc_col_out == NULL || esc_z_out == NULL || esc_cap < n_esc_expected)) {
        if (n_escapes_out != NULL) {
            *n_escapes_out = n_esc_expected;
        }
        return -2;
    }

    const uint32_t n_sb = n_cols / QK_BW16_SUBBLOCK;
    uint32_t       esc_cursor = 0u;
    esc_row_ptr_out[0] = 0u;

    for (uint32_t r = 0u; r < n_rows; ++r) {
        const int8_t *z_row = z_codes + (size_t)r * (size_t)n_cols;
        const size_t  sb_row = (size_t)r * (size_t)n_sb;

        for (uint32_t sb = 0u; sb < n_sb; ++sb) {
            const uint32_t col0 = sb * 16u;
            uint32_t       q[16];

            for (uint32_t j = 0u; j < 16u; ++j) {
                const int8_t zv = z_row[col0 + j];
                if (zv < -31 || zv > 31) {
                    q[j] = 32u; /* dense slot = 0 */
                    esc_col_out[esc_cursor] = (uint16_t)(col0 + j);
                    esc_z_out[esc_cursor]   = zv;
                    esc_cursor += 1u;
                } else {
                    q[j] = (uint32_t)((int32_t)zv + 32);
                }
            }

            p0_out[sb_row + sb] =
                q[0] | (q[1] << 6) | (q[2] << 12) | (q[3] << 18) | (q[4] << 24) | ((q[5] & 3u) << 30);
            p1_out[sb_row + sb] =
                (q[5] >> 2) | (q[6] << 4) | (q[7] << 10) | (q[8] << 16) | (q[9] << 22) | ((q[10] & 15u) << 28);
            p2_out[sb_row + sb] =
                (q[10] >> 4) | (q[11] << 2) | (q[12] << 8) | (q[13] << 14) | (q[14] << 20) | (q[15] << 26);
        }
        esc_row_ptr_out[r + 1u] = esc_cursor;
    }

    if (n_escapes_out != NULL) {
        *n_escapes_out = esc_cursor;
    }
    return 0;
}

static inline void bw16_unpack16_z(uint32_t w0, uint32_t w1, uint32_t w2, int8_t z_out[16]) {
    z_out[0]  = (int8_t)((int32_t)( w0        & 0x3Fu) - 32);
    z_out[1]  = (int8_t)((int32_t)((w0 >>  6) & 0x3Fu) - 32);
    z_out[2]  = (int8_t)((int32_t)((w0 >> 12) & 0x3Fu) - 32);
    z_out[3]  = (int8_t)((int32_t)((w0 >> 18) & 0x3Fu) - 32);
    z_out[4]  = (int8_t)((int32_t)((w0 >> 24) & 0x3Fu) - 32);
    z_out[5]  = (int8_t)((int32_t)(((w0 >> 30) & 0x03u) | ((w1 & 0x0Fu) << 2)) - 32);
    z_out[6]  = (int8_t)((int32_t)((w1 >>  4) & 0x3Fu) - 32);
    z_out[7]  = (int8_t)((int32_t)((w1 >> 10) & 0x3Fu) - 32);
    z_out[8]  = (int8_t)((int32_t)((w1 >> 16) & 0x3Fu) - 32);
    z_out[9]  = (int8_t)((int32_t)((w1 >> 22) & 0x3Fu) - 32);
    z_out[10] = (int8_t)((int32_t)(((w1 >> 28) & 0x0Fu) | ((w2 & 0x03u) << 4)) - 32);
    z_out[11] = (int8_t)((int32_t)((w2 >>  2) & 0x3Fu) - 32);
    z_out[12] = (int8_t)((int32_t)((w2 >>  8) & 0x3Fu) - 32);
    z_out[13] = (int8_t)((int32_t)((w2 >> 14) & 0x3Fu) - 32);
    z_out[14] = (int8_t)((int32_t)((w2 >> 20) & 0x3Fu) - 32);
    z_out[15] = (int8_t)((int32_t)((w2 >> 26) & 0x3Fu) - 32);
}

int ggml_bw16_pack6_unpack_z(
    const uint32_t *p0,
    const uint32_t *p1,
    const uint32_t *p2,
    const uint32_t *esc_row_ptr,
    const uint16_t *esc_col,
    const int8_t   *esc_z,
    uint32_t        n_rows,
    uint32_t        n_cols,
    int8_t         *z_out)
{
    if (p0 == NULL || p1 == NULL || p2 == NULL || z_out == NULL ||
        n_rows == 0u || n_cols == 0u || (n_cols % QK_BW16_PACK6) != 0u) {
        return -1;
    }

    const uint32_t n_sb = n_cols / QK_BW16_SUBBLOCK;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const size_t sb_row = (size_t)r * (size_t)n_sb;
        int8_t      *dst    = z_out + (size_t)r * (size_t)n_cols;

        for (uint32_t sb = 0u; sb < n_sb; ++sb) {
            bw16_unpack16_z(p0[sb_row + sb], p1[sb_row + sb], p2[sb_row + sb], dst + sb * 16u);
        }

        if (esc_row_ptr != NULL && esc_col != NULL && esc_z != NULL) {
            const uint32_t ea = esc_row_ptr[r];
            const uint32_t eb = esc_row_ptr[r + 1u];
            for (uint32_t ei = ea; ei < eb; ++ei) {
                dst[esc_col[ei]] = esc_z[ei];
            }
        }
    }
    return 0;
}

int ggml_bw16_pack6_dequant_f32(
    const uint32_t *p0,
    const uint32_t *p1,
    const uint32_t *p2,
    const uint8_t  *cid,
    const float    *scales,
    float           delta,
    const uint32_t *esc_row_ptr,
    const uint16_t *esc_col,
    const int8_t   *esc_z,
    uint32_t        n_rows,
    uint32_t        n_cols,
    float          *out_f32)
{
    if (p0 == NULL || p1 == NULL || p2 == NULL || cid == NULL || out_f32 == NULL ||
        n_rows == 0u || n_cols == 0u || (n_cols % QK_BW16_PACK6) != 0u) {
        return -1;
    }

    const uint32_t n_grp = n_cols / QK_BW16_PACK6;
    const uint32_t n_sb  = n_cols / QK_BW16_SUBBLOCK;

    for (uint32_t r = 0u; r < n_rows; ++r) {
        const size_t sb_row  = (size_t)r * (size_t)n_sb;
        const size_t grp_row = (size_t)r * (size_t)n_grp;
        float       *dst     = out_f32 + (size_t)r * (size_t)n_cols;

        for (uint32_t g = 0u; g < n_grp; ++g) {
            const float gs = ((scales != NULL) ? scales[grp_row + g] : 1.0f) * delta;
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t sb   = g * 4u + k;
                const uint16_t mask = ggml_bw16_rm14_masks[cid[sb_row + sb] & 31u];
                int8_t         zv[16];
                bw16_unpack16_z(p0[sb_row + sb], p1[sb_row + sb], p2[sb_row + sb], zv);

                const uint32_t col0 = sb * 16u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const float parity = (float)((mask >> j) & 1u);
                    dst[col0 + j] = (2.0f * (float)zv[j] + parity) * gs;
                }
            }
        }

        if (esc_row_ptr != NULL && esc_col != NULL && esc_z != NULL) {
            const uint32_t ea = esc_row_ptr[r];
            const uint32_t eb = esc_row_ptr[r + 1u];
            for (uint32_t ei = ea; ei < eb; ++ei) {
                const uint32_t col = esc_col[ei];
                const uint32_t g   = col >> 6;
                const float    gs  = ((scales != NULL) ? scales[grp_row + g] : 1.0f) * delta;
                /* Dense slot had z = 0, so dst[col] already holds parity * gs. */
                dst[col] += (2.0f * (float)esc_z[ei]) * gs;
            }
        }
    }

    return 0;
}

int ggml_fwht64_f32(
    const float *x,
    float       *y,
    uint32_t     n,
    int          is_sequency_t)
{
    if (x == NULL || y == NULL || n == 0u || (n % 64u) != 0u) {
        return -1;
    }

    const uint32_t n_blk = n / 64u;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float *src = x + (size_t)b * 64u;
        float       *dst = y + (size_t)b * 64u;
        float        v[64];

        if (is_sequency_t) {
            for (uint32_t k = 0u; k < 64u; ++k) {
                v[ggml_fwht64_sequency_perm[k]] = src[k];
            }
        } else {
            memcpy(v, src, sizeof(v));
        }

        /* 6-stage radix-2 Walsh-Hadamard butterfly */
        for (uint32_t len = 1u; len < 64u; len <<= 1) {
            const uint32_t step = len << 1;
            for (uint32_t i = 0u; i < 64u; i += step) {
                for (uint32_t j = 0u; j < len; ++j) {
                    const float a = v[i + j];
                    const float c = v[i + j + len];
                    v[i + j]       = a + c;
                    v[i + j + len] = a - c;
                }
            }
        }

        for (uint32_t k = 0u; k < 64u; ++k) {
            dst[k] = v[k] * 0.125f;
        }
    }
    return 0;
}

void ggml_vec_dot_bw16_pack6_f32(
    uint32_t        n_cols,
    float          *s,
    const uint32_t *row_p0,
    const uint32_t *row_p1,
    const uint32_t *row_p2,
    const uint8_t  *row_cid,
    const float    *row_scales,
    float           delta,
    uint32_t        esc_begin,
    uint32_t        esc_end,
    const uint16_t *esc_col,
    const int8_t   *esc_z,
    const float    *x)
{
    const uint32_t n_grp = n_cols / QK_BW16_PACK6;
    float          total = 0.0f;

    for (uint32_t g = 0u; g < n_grp; ++g) {
        const float gs = ((row_scales != NULL) ? row_scales[g] : 1.0f) * delta;
        float       g_acc = 0.0f;

        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t sb   = g * 4u + k;
            const uint16_t mask = ggml_bw16_rm14_masks[row_cid[sb] & 31u];
            const float   *xs   = x + (size_t)sb * 16u;
            int8_t         zv[16];
            bw16_unpack16_z(row_p0[sb], row_p1[sb], row_p2[sb], zv);

            float sb_acc = 0.0f;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const float parity = (float)((mask >> j) & 1u);
                sb_acc += (2.0f * (float)zv[j] + parity) * xs[j];
            }
            g_acc += sb_acc;
        }
        total += g_acc * gs;
    }

    if (esc_col != NULL && esc_z != NULL) {
        for (uint32_t ei = esc_begin; ei < esc_end; ++ei) {
            const uint32_t col = esc_col[ei];
            const uint32_t g   = col >> 6;
            const float    gs  = ((row_scales != NULL) ? row_scales[g] : 1.0f) * delta;
            total += (2.0f * (float)esc_z[ei]) * gs * x[col];
        }
    }

    *s = total;
}

int ggml_mul_mv_bw16_pack6_f32(
    const uint32_t *p0,
    const uint32_t *p1,
    const uint32_t *p2,
    const uint8_t  *cid,
    const float    *scales,
    float           delta,
    const uint32_t *esc_row_ptr,
    const uint16_t *esc_col,
    const int8_t   *esc_z,
    uint32_t        n_rows,
    uint32_t        n_cols,
    const float    *x,
    float          *y,
    int             apply_fwht64,
    int             is_sequency_t)
{
    if (p0 == NULL || p1 == NULL || p2 == NULL || cid == NULL || x == NULL || y == NULL ||
        n_rows == 0u || n_cols == 0u || (n_cols % QK_BW16_PACK6) != 0u) {
        return -1;
    }

    float        stack_buf[8192];
    float       *heap_buf = NULL;
    const float *x_eff    = x;

    if (apply_fwht64) {
        float *x_rot = stack_buf;
        if (n_cols > (uint32_t)(sizeof(stack_buf) / sizeof(stack_buf[0]))) {
            heap_buf = (float *)malloc((size_t)n_cols * sizeof(float));
            if (heap_buf == NULL) {
                return -3;
            }
            x_rot = heap_buf;
        }
        int rc = ggml_fwht64_f32(x, x_rot, n_cols, is_sequency_t);
        if (rc != 0) {
            free(heap_buf);
            return rc;
        }
        x_eff = x_rot;
    }

    const uint32_t n_sb  = n_cols / QK_BW16_SUBBLOCK;
    const uint32_t n_grp = n_cols / QK_BW16_PACK6;

    for (uint32_t r = 0u; r < n_rows; ++r) {
        const size_t   sb_off  = (size_t)r * (size_t)n_sb;
        const size_t   grp_off = (size_t)r * (size_t)n_grp;
        const uint32_t ea      = (esc_row_ptr != NULL) ? esc_row_ptr[r] : 0u;
        const uint32_t eb      = (esc_row_ptr != NULL) ? esc_row_ptr[r + 1u] : 0u;

        ggml_vec_dot_bw16_pack6_f32(
            n_cols,
            &y[r],
            p0 + sb_off,
            p1 + sb_off,
            p2 + sb_off,
            cid + sb_off,
            (scales != NULL) ? (scales + grp_off) : NULL,
            delta,
            ea,
            eb,
            esc_col,
            esc_z,
            x_eff);
    }

    free(heap_buf);
    return 0;
}
