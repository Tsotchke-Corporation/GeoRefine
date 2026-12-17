/*
 * ggml_glcu_loader.h — Direct GLC-UNI1 (.glcu) container loader for GGML / llama.cpp.
 *
 * Enables llama.cpp / GGML runtimes to read GeoRefine unified `.glcu` (`GLC-UNI1`)
 * containers directly without converting through GGUF:
 *   1. GLC-UNI1 frame header parser & validator (magic "GLC-UNI1", v1)
 *   2. Direct z_code -> ggml_bw16_pack6_matrix loader (2-bit planar Pack6 + CSR escapes)
 *   3. Zero-RAM page-aligned Q8 PLE lookup directly from `.glcu` shards (POSIX pread / stdio)
 *
 * ISO C17, zero Python, zero external dependencies.
 */

#ifndef GGML_GLCU_LOADER_H
#define GGML_GLCU_LOADER_H

#include "ggml_e4m8_bw16.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_GLCU_MAGIC        "GLC-UNI1"
#define GGML_GLCU_HEADER_BYTES 14u
#define GGML_GLCU_VERSION_1    1u

#define GGML_GLCU_FLAG_RAW_BODY  (1u << 0)
#define GGML_GLCU_FLAG_ZLIB_HDR  (1u << 1)
#define GGML_GLCU_FLAG_ZLIB_BODY (1u << 2)

typedef struct {
    uint8_t  version;
    uint8_t  flags;
    uint32_t header_len;
    uint64_t frame_offset;
    uint64_t header_offset;
    uint64_t body_offset;
} ggml_glcu_frame_header;

/*
 * Parse a 14-byte GLC-UNI1 frame header from `buf` at `frame_offset`.
 * Returns 0 on success, negative error code on invalid magic/version/args.
 */
int ggml_glcu_parse_frame_header(
    const uint8_t          *buf,
    size_t                  buf_len,
    uint64_t                frame_offset,
    ggml_glcu_frame_header *out_hdr);

/*
 * Seek to `frame_offset` in an open `.glcu` FILE* and parse the 14-byte header.
 * Returns 0 on success, negative error code on I/O or format error.
 */
int ggml_glcu_read_frame_header(
    FILE                   *fp,
    uint64_t                frame_offset,
    ggml_glcu_frame_header *out_hdr);

/*
 * Allocate and populate a `ggml_bw16_pack6_matrix` directly from decoded int8 z_codes
 * [n_rows, n_cols], optional per-group scales [n_rows * (n_cols / 64)], and optional
 * RM(1,4) coset IDs [n_rows * (n_cols / 16)].
 * Caller must release via `ggml_glcu_free_bw16_pack6_matrix`.
 */
int ggml_glcu_build_bw16_pack6_matrix(
    const int8_t          *z_codes,
    const float           *scales,
    const uint8_t         *cid,
    uint32_t               n_rows,
    uint32_t               n_cols,
    float                  delta,
    int                    apply_fwht64,
    int                    is_sequency_t,
    ggml_bw16_pack6_matrix *out_mat);

/*
 * Bit-exact unpack of `ggml_bw16_pack6_matrix` back to int8 z_codes [n_rows, n_cols].
 */
int ggml_glcu_unpack_bw16_pack6_z_i8(
    const ggml_bw16_pack6_matrix *mat,
    int8_t                       *out_z);

/*
 * Free all heap buffers owned by a `ggml_bw16_pack6_matrix` built by `ggml_glcu_build_bw16_pack6_matrix`.
 */
void ggml_glcu_free_bw16_pack6_matrix(ggml_bw16_pack6_matrix *mat);

/*
 * Zero-RAM Q8 PLE embedding table backed directly by page-aligned byte offsets
 * inside a unified `.glcu` shard file (0 GPU VRAM, 0 RAM resident copy).
 */
typedef struct {
    FILE     *fp;
    uint64_t  q8_file_offset;
    uint64_t  scale_file_offset;
    uint32_t  num_rows;
    uint32_t  dims;
} ggml_glcu_ple_table;

int ggml_glcu_ple_open(
    const char          *glcu_shard_path,
    uint64_t             q8_file_offset,
    uint64_t             scale_file_offset,
    uint32_t             num_rows,
    uint32_t             dims,
    ggml_glcu_ple_table *out_table);

/*
 * Read and dequantize `n_tokens` PLE rows (`int8 * fp16_scale`) into `out_f32[n_tokens * dims]`.
 */
int ggml_glcu_ple_lookup_f32(
    ggml_glcu_ple_table *table,
    const int64_t       *row_indices,
    size_t               n_tokens,
    float               *out_f32);

void ggml_glcu_ple_close(ggml_glcu_ple_table *table);

#ifdef __cplusplus
}
#endif

#endif /* GGML_GLCU_LOADER_H */
