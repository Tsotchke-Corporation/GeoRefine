/*
 * ggml_e4m8_bw16.h — Upstream GGML/llama.cpp codec definitions for:
 *   - GGML_TYPE_BF16_E4M8  (Bit-Exact Clear: 12.01 bpw, 0 bit flips vs BF16)
 *   - GGML_TYPE_BW16_PACK6 (Certified Lossless Facet: Barnes-Wall Lambda_16 6-bit SoA + CSR escapes + FWHT-64)
 *
 * Designed as a self-contained C17 reference & drop-in PR kit for ggml.h / ggml-quants.c.
 */

#ifndef GGML_E4M8_BW16_H
#define GGML_E4M8_BW16_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * GGML type IDs & block constants (proposed upstream enum ggml_type slots)
 * ------------------------------------------------------------------------- */
#define GGML_TYPE_BF16_E4M8_ID   40
#define GGML_TYPE_BW16_PACK6_ID  41

#define QK_BF16_E4M8             256u  /* weights per E4M8 SoA block */
#define QK_BW16_PACK6            64u   /* weights per BW16 GSR-64 scale group */
#define QK_BW16_SUBBLOCK         16u   /* weights per Barnes-Wall Lambda_16 sub-block */

/* 32-entry first-order Reed-Muller RM(1,4) parity masks for Lambda_16 */
extern const uint16_t ggml_bw16_rm14_masks[32];

/* 64-element sequency permutation (Gray-code + 6-bit bit-reversal) for BiIP H_ip */
extern const uint8_t ggml_fwht64_sequency_perm[64];

/* -------------------------------------------------------------------------
 * Block & Matrix Layouts
 * ------------------------------------------------------------------------- */

/*
 * One 256-weight bit-exact BF16 E4M8 SoA block (96 x uint32_t = 384 bytes = 12.0 bpw):
 *   - smb[64]: 256 bytes of [sign (bit 7) | mantissa (bits 6..0)] packed 4 per uint32_t.
 *              Escaped entries (exponent not in top-15 LUT) store smb = 0.
 *   - nib[32]: 128 bytes of 4-bit exponent LUT codes packed 8 per uint32_t (even in low nibble).
 *              Code 0 denotes a CSR escape; codes 1..15 index lut[1..15].
 */
typedef struct {
    uint32_t smb[64];
    uint32_t nib[32];
} block_bf16_e4m8;

/*
 * One 64-weight (4 x Lambda_16) BW16-Pack6 group in AoS block form for GGML block tables.
 * In GPU/SoA execution, p0/p1/p2/cid/scales are stored in coalesced structure-of-arrays.
 */
typedef struct {
    uint32_t p0[4];
    uint32_t p1[4];
    uint32_t p2[4];
    uint8_t  cid[4];
    float    scale;
} block_bw16_pack6;

/* Host/device descriptor for a 2D (n_rows, n_cols) BF16 E4M8 matrix */
typedef struct {
    uint32_t         n_rows;
    uint32_t         n_cols;     /* must be divisible by QK_BF16_E4M8 (256) */
    uint32_t         lut[16];    /* lut[0] = 0; lut[1..15] = top15_exp << 23 */
    block_bf16_e4m8 *blocks;     /* [n_rows * (n_cols / 256)] */
    uint32_t        *row_ptr;    /* [n_rows + 1] CSR escape offsets */
    uint16_t        *esc_col;    /* [n_escapes] column indices */
    uint16_t        *esc_val;    /* [n_escapes] exact raw BF16 uint16 values */
    uint32_t         n_escapes;
} ggml_bf16_e4m8_matrix;

/* Host/device descriptor for a 2D (n_rows, n_cols) BW16-Pack6 matrix */
typedef struct {
    uint32_t  n_rows;
    uint32_t  n_cols;            /* must be divisible by QK_BW16_PACK6 (64) */
    uint32_t *p0;                /* [n_rows * (n_cols / 16)] */
    uint32_t *p1;                /* [n_rows * (n_cols / 16)] */
    uint32_t *p2;                /* [n_rows * (n_cols / 16)] */
    uint8_t  *cid;               /* [n_rows * (n_cols / 16)] values in 0..31 */
    float    *scales;            /* [n_rows * (n_cols / 64)] per-group scale (nullable -> 1.0f) */
    float     delta;             /* global lattice step (delta / COVOL in BiIP mode) */
    uint32_t *esc_row_ptr;       /* [n_rows + 1] CSR escape offsets (nullable if n_escapes == 0) */
    uint16_t *esc_col;           /* [n_escapes] column indices */
    int8_t   *esc_z;             /* [n_escapes] exact signed z_code where |z| > 31 */
    uint32_t  n_escapes;
    int       apply_fwht64;      /* 0 = rotated space, 1 = apply FWHT-64 to input x */
    int       is_sequency_t;     /* 0 = Sylvester H_64, 1 = BiIP sequency H_ip^T */
} ggml_bw16_pack6_matrix;

/* -------------------------------------------------------------------------
 * GGML_TYPE_BF16_E4M8 API (Bit-Exact Clear)
 * ------------------------------------------------------------------------- */

/*
 * Analyze w_bf16[n_rows, n_cols], build the top-15 exponent LUT (lut_out[0]=0,
 * lut_out[1..15]=exp<<23), and return the exact number of CSR escapes required.
 * Returns UINT32_MAX on invalid arguments.
 */
uint32_t ggml_bf16_e4m8_count_escapes(
    const uint16_t *w_bf16,
    uint32_t        n_rows,
    uint32_t        n_cols,
    uint32_t        lut_out[16]);

/*
 * Pack w_bf16[n_rows, n_cols] into bit-exact E4M8 blocks + LUT + CSR escape table.
 * Returns 0 on success, negative error code on failure.
 */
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
    uint32_t        *n_escapes_out);

/*
 * Bit-exact decode back to raw uint16_t BF16 (0 bit flips for all 65536 bit patterns).
 * Returns 0 on success, negative error code on failure.
 */
int ggml_bf16_e4m8_dequant_u16(
    const block_bf16_e4m8 *blocks,
    const uint32_t         lut[16],
    const uint32_t        *row_ptr,
    const uint16_t        *esc_col,
    const uint16_t        *esc_val,
    uint32_t               n_rows,
    uint32_t               n_cols,
    uint16_t              *out_bf16);

/*
 * Dequantize E4M8 matrix to float32 (ggml dequantize_row_q_t compatible).
 */
int ggml_bf16_e4m8_dequant_f32(
    const block_bf16_e4m8 *blocks,
    const uint32_t         lut[16],
    const uint32_t        *row_ptr,
    const uint16_t        *esc_col,
    const uint16_t        *esc_val,
    uint32_t               n_rows,
    uint32_t               n_cols,
    float                 *out_f32);

/*
 * Single-row fused dot product (ggml_vec_dot_t style): *s = dot(row, x).
 */
void ggml_vec_dot_bf16_e4m8_f32(
    uint32_t               n_cols,
    float                 *s,
    const block_bf16_e4m8 *row_blocks,
    const uint32_t         lut[16],
    uint32_t               esc_begin,
    uint32_t               esc_end,
    const uint16_t        *esc_col,
    const uint16_t        *esc_val,
    const float           *x);

/*
 * Matrix-vector multiply y[n_rows] = W_e4m8[n_rows, n_cols] @ x[n_cols].
 */
int ggml_mul_mv_bf16_e4m8_f32(
    const block_bf16_e4m8 *blocks,
    const uint32_t         lut[16],
    const uint32_t        *row_ptr,
    const uint16_t        *esc_col,
    const uint16_t        *esc_val,
    uint32_t               n_rows,
    uint32_t               n_cols,
    const float           *x,
    float                 *y);

/* -------------------------------------------------------------------------
 * GGML_TYPE_BW16_PACK6 API (Certified Lossless Facet)
 * ------------------------------------------------------------------------- */

/*
 * Count CSR escapes (|z| > 31) in z_codes[n_rows, n_cols].
 * Returns UINT32_MAX on invalid arguments.
 */
uint32_t ggml_bw16_pack6_count_escapes(
    const int8_t *z_codes,
    uint32_t      n_rows,
    uint32_t      n_cols);

/*
 * Pack signed int8 z_codes[n_rows, n_cols] into 6-bit SoA (p0, p1, p2) + CSR escapes.
 * Exact parity with pack_bw16_pack6() in vllm_facet_bw16_plugin.py.
 */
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
    uint32_t     *n_escapes_out);

/*
 * Exact integer code roundtrip: unpack (p0, p1, p2) + CSR escapes back to int8 z_codes.
 */
int ggml_bw16_pack6_unpack_z(
    const uint32_t *p0,
    const uint32_t *p1,
    const uint32_t *p2,
    const uint32_t *esc_row_ptr,
    const uint16_t *esc_col,
    const int8_t   *esc_z,
    uint32_t        n_rows,
    uint32_t        n_cols,
    int8_t         *z_out);

/*
 * Dequantize BW16-Pack6 weights in rotated space to float32:
 *   w[r, c] = (2 * z[r, c] + parity(cid[r, c/16], c % 16)) * scales[r, c/64] * delta
 * If scales is NULL, unit scales (1.0f) are used (BiIP mode).
 */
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
    float          *out_f32);

/*
 * Block-64 normalized Fast Walsh-Hadamard Transform (scale = 1/8).
 *   - is_sequency_t == 0: Sylvester H_64 (x_blk @ H_64)
 *   - is_sequency_t != 0: BiIP sequency H_ip^T (x_blk @ H_ip^T)
 * Supports in-place execution (y == x).
 */
int ggml_fwht64_f32(
    const float *x,
    float       *y,
    uint32_t     n,
    int          is_sequency_t);

/*
 * Single-row fused dot product for BW16-Pack6: *s = dot(row, x).
 */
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
    const float    *x);

/*
 * Full GEMV y[n_rows] = W_bw16[n_rows, n_cols] @ (FWHT64(x) if apply_fwht64 else x).
 */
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
    int             is_sequency_t);

#ifdef __cplusplus
}
#endif

#endif /* GGML_E4M8_BW16_H */
