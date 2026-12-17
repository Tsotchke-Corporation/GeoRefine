/*
 * ggml_glcu_loader.c — Direct GLC-UNI1 (.glcu) container loader for GGML / llama.cpp.
 * ISO C17, zero Python, zero external dependencies.
 */

#include "ggml_glcu_loader.h"

#include <stdlib.h>
#include <string.h>

static inline uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline uint16_t rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0u) {
        if (mant == 0u) {
            f = sign;
        } else {
            uint32_t e = 127u - 15u + 1u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3FFu;
            f = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

int ggml_glcu_parse_frame_header(
    const uint8_t          *buf,
    size_t                  buf_len,
    uint64_t                frame_offset,
    ggml_glcu_frame_header *out_hdr)
{
    if (!buf || !out_hdr || buf_len < GGML_GLCU_HEADER_BYTES) {
        return -1;
    }
    if (memcmp(buf, GGML_GLCU_MAGIC, 8) != 0) {
        return -2;
    }
    uint8_t ver = buf[8];
    if (ver != GGML_GLCU_VERSION_1) {
        return -3;
    }
    uint8_t flags = buf[9];
    uint32_t hdr_len = rd_u32_le(buf + 10);

    out_hdr->version       = ver;
    out_hdr->flags         = flags;
    out_hdr->header_len    = hdr_len;
    out_hdr->frame_offset  = frame_offset;
    out_hdr->header_offset = frame_offset + GGML_GLCU_HEADER_BYTES;
    out_hdr->body_offset   = frame_offset + GGML_GLCU_HEADER_BYTES + (uint64_t)hdr_len;
    return 0;
}

int ggml_glcu_read_frame_header(
    FILE                   *fp,
    uint64_t                frame_offset,
    ggml_glcu_frame_header *out_hdr)
{
    if (!fp || !out_hdr) return -1;
#if defined(_WIN32)
    if (_fseeki64(fp, (long long)frame_offset, SEEK_SET) != 0) return -4;
#else
    if (fseeko(fp, (off_t)frame_offset, SEEK_SET) != 0) return -4;
#endif
    uint8_t raw[GGML_GLCU_HEADER_BYTES];
    if (fread(raw, 1, sizeof(raw), fp) != sizeof(raw)) return -5;
    return ggml_glcu_parse_frame_header(raw, sizeof(raw), frame_offset, out_hdr);
}

int ggml_glcu_build_bw16_pack6_matrix(
    const int8_t          *z_codes,
    const float           *scales,
    const uint8_t         *cid,
    uint32_t               n_rows,
    uint32_t               n_cols,
    float                  delta,
    int                    apply_fwht64,
    int                    is_sequency_t,
    ggml_bw16_pack6_matrix *out_mat)
{
    if (!z_codes || !out_mat || n_rows == 0u || n_cols == 0u || (n_cols % QK_BW16_PACK6) != 0u) {
        return -1;
    }
    memset(out_mat, 0, sizeof(*out_mat));

    const size_t n_subblocks = (size_t)n_rows * (size_t)(n_cols / QK_BW16_SUBBLOCK);
    const size_t n_groups    = (size_t)n_rows * (size_t)(n_cols / QK_BW16_PACK6);

    const uint32_t n_esc = ggml_bw16_pack6_count_escapes(z_codes, n_rows, n_cols);
    if (n_esc == UINT32_MAX) {
        return -1;
    }

    uint32_t *p0      = (uint32_t *)calloc(n_subblocks, sizeof(uint32_t));
    uint32_t *p1      = (uint32_t *)calloc(n_subblocks, sizeof(uint32_t));
    uint32_t *p2      = (uint32_t *)calloc(n_subblocks, sizeof(uint32_t));
    uint8_t  *cid_buf = (uint8_t *)calloc(n_subblocks, sizeof(uint8_t));
    float    *sc_buf  = scales ? (float *)malloc(n_groups * sizeof(float)) : NULL;
    uint32_t *rptr    = (uint32_t *)calloc((size_t)n_rows + 1u, sizeof(uint32_t));
    uint16_t *ecol    = n_esc > 0u ? (uint16_t *)malloc((size_t)n_esc * sizeof(uint16_t)) : NULL;
    int8_t   *ez      = n_esc > 0u ? (int8_t *)malloc((size_t)n_esc * sizeof(int8_t)) : NULL;

    if (!p0 || !p1 || !p2 || !cid_buf || (scales && !sc_buf) || !rptr ||
        (n_esc > 0u && (!ecol || !ez))) {
        free(p0); free(p1); free(p2); free(cid_buf);
        free(sc_buf); free(rptr); free(ecol); free(ez);
        return -2;
    }

    if (cid) {
        memcpy(cid_buf, cid, n_subblocks);
    }
    if (scales) {
        memcpy(sc_buf, scales, n_groups * sizeof(float));
    }

    uint32_t packed_esc = 0u;
    int rc = ggml_bw16_pack6_pack(
        z_codes, n_rows, n_cols,
        p0, p1, p2,
        rptr, ecol, ez, n_esc, &packed_esc);
    if (rc != 0) {
        free(p0); free(p1); free(p2); free(cid_buf);
        free(sc_buf); free(rptr); free(ecol); free(ez);
        return rc;
    }

    out_mat->n_rows        = n_rows;
    out_mat->n_cols        = n_cols;
    out_mat->p0            = p0;
    out_mat->p1            = p1;
    out_mat->p2            = p2;
    out_mat->cid           = cid_buf;
    out_mat->scales        = sc_buf;
    out_mat->delta         = delta;
    out_mat->esc_row_ptr   = rptr;
    out_mat->esc_col       = ecol;
    out_mat->esc_z         = ez;
    out_mat->n_escapes     = packed_esc;
    out_mat->apply_fwht64  = apply_fwht64;
    out_mat->is_sequency_t = is_sequency_t;
    return 0;
}

int ggml_glcu_unpack_bw16_pack6_z_i8(
    const ggml_bw16_pack6_matrix *mat,
    int8_t                       *out_z)
{
    if (!mat || !out_z) {
        return -1;
    }
    return ggml_bw16_pack6_unpack_z(
        mat->p0, mat->p1, mat->p2,
        mat->n_escapes > 0u ? mat->esc_row_ptr : NULL,
        mat->n_escapes > 0u ? mat->esc_col     : NULL,
        mat->n_escapes > 0u ? mat->esc_z       : NULL,
        mat->n_rows, mat->n_cols,
        out_z);
}

void ggml_glcu_free_bw16_pack6_matrix(ggml_bw16_pack6_matrix *mat)
{
    if (!mat) return;
    free(mat->p0);
    free(mat->p1);
    free(mat->p2);
    free(mat->cid);
    free(mat->scales);
    free(mat->esc_row_ptr);
    free(mat->esc_col);
    free(mat->esc_z);
    memset(mat, 0, sizeof(*mat));
}

int ggml_glcu_ple_open(
    const char          *glcu_shard_path,
    uint64_t             q8_file_offset,
    uint64_t             scale_file_offset,
    uint32_t             num_rows,
    uint32_t             dims,
    ggml_glcu_ple_table *out_table)
{
    if (!glcu_shard_path || !out_table || num_rows == 0u || dims == 0u) return -1;
    memset(out_table, 0, sizeof(*out_table));
    FILE *fp = fopen(glcu_shard_path, "rb");
    if (!fp) return -2;
    out_table->fp                = fp;
    out_table->q8_file_offset    = q8_file_offset;
    out_table->scale_file_offset = scale_file_offset;
    out_table->num_rows          = num_rows;
    out_table->dims              = dims;
    return 0;
}

int ggml_glcu_ple_lookup_f32(
    ggml_glcu_ple_table *table,
    const int64_t       *row_indices,
    size_t               n_tokens,
    float               *out_f32)
{
    if (!table || !table->fp || !row_indices || !out_f32) return -1;
    const uint32_t D = table->dims;
    int8_t *q_row = (int8_t *)malloc((size_t)D);
    if (!q_row) return -2;

    for (size_t t = 0; t < n_tokens; ++t) {
        int64_t r = row_indices[t];
        if (r < 0) r = 0;
        if ((uint64_t)r >= (uint64_t)table->num_rows) r = (int64_t)(table->num_rows - 1u);

        uint64_t q_off = table->q8_file_offset + (uint64_t)r * (uint64_t)D;
        uint64_t s_off = table->scale_file_offset + (uint64_t)r * 2u;
        uint8_t s_raw[2];

#if defined(_WIN32)
        if (_fseeki64(table->fp, (long long)q_off, SEEK_SET) != 0) { free(q_row); return -3; }
        if (fread(q_row, 1, (size_t)D, table->fp) != (size_t)D) { free(q_row); return -4; }
        if (_fseeki64(table->fp, (long long)s_off, SEEK_SET) != 0) { free(q_row); return -3; }
        if (fread(s_raw, 1, 2, table->fp) != 2) { free(q_row); return -4; }
#else
        if (fseeko(table->fp, (off_t)q_off, SEEK_SET) != 0) { free(q_row); return -3; }
        if (fread(q_row, 1, (size_t)D, table->fp) != (size_t)D) { free(q_row); return -4; }
        if (fseeko(table->fp, (off_t)s_off, SEEK_SET) != 0) { free(q_row); return -3; }
        if (fread(s_raw, 1, 2, table->fp) != 2) { free(q_row); return -4; }
#endif
        float sc = fp16_bits_to_f32(rd_u16_le(s_raw));
        float *dst = out_f32 + t * (size_t)D;
        for (uint32_t j = 0; j < D; ++j) {
            dst[j] = (float)q_row[j] * sc;
        }
    }
    free(q_row);
    return 0;
}

void ggml_glcu_ple_close(ggml_glcu_ple_table *table)
{
    if (!table) return;
    if (table->fp) {
        fclose(table->fp);
    }
    memset(table, 0, sizeof(*table));
}
