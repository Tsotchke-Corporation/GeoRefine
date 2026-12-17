/*
 * GLC-U (GLC-UNI1) Portable C17 Native Core Header
 *
 * Platform-independent, zero-dependency ISO C17 codec and fused GEMV engine.
 * Builds cleanly on Windows (MSVC / Clang / static MinGW), Linux (GCC / Clang),
 * and macOS (Apple Clang) with identical wire format and numerical behavior.
 */
#ifndef GLC_UNI_CORE_H
#define GLC_UNI_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
  #if defined(GLC_UNI_BUILDING_DLL)
    #define GLC_UNI_API __declspec(dllexport)
  #elif defined(GLC_UNI_STATIC)
    #define GLC_UNI_API
  #else
    #define GLC_UNI_API __declspec(dllimport)
  #endif
#else
  #if defined(__GNUC__) || defined(__clang__)
    #define GLC_UNI_API __attribute__((visibility("default")))
  #else
    #define GLC_UNI_API
  #endif
#endif

/* Wire constants matching experiments/georefine/_glc_universal.py */
#define GLC_UNI_RANS_PROB_BITS 12u
#define GLC_UNI_RANS_M         (1u << GLC_UNI_RANS_PROB_BITS)
#define GLC_UNI_RANS_L         (1u << 23)
#define GLC_UNI_RANS_LANES     16u

/* ADR-0018 signed-curvature geometry contract (matches Eshkol riemannian_core.h) */
#define GLC_UNI_ADR0018_CONVENTION_ID 2u
#define GLC_UNI_ADR0018_ALPHA         1.0

/* Heterogeneous mixed-precision KV page tier encodings (exact parity with qllm_glc_kv_fmt_t) */
#define GLC_UNI_KV_FMT_FP32      0u
#define GLC_UNI_KV_FMT_Q8_0      1u
#define GLC_UNI_KV_FMT_TQ_4BIT   2u
#define GLC_UNI_KV_FMT_TQ_3BIT   3u
#define GLC_UNI_KV_FMT_TQ_2P5BIT 4u
#define GLC_UNI_KV_FMT_FP16      5u
#define GLC_UNI_KV_FMT_BF16      6u

/* 256-token heterogeneous paged KV descriptor (shared ABI across attention/qLLM/Eshkol) */
typedef struct GlcuKvPageDesc {
    void    *k_ptr;
    void    *v_ptr;
    void    *scale_ptr;
    uint16_t fmt_k_rope;     /* precision tier for RoPE K dims (e.g., 64 dims in Qwen3.8) */
    uint16_t fmt_k_nope;     /* precision tier for non-RoPE K dims (e.g., 192 dims) */
    uint16_t fmt_v;          /* precision tier for V dims */
    uint16_t rope_dim;       /* split boundary between RoPE and non-RoPE K dims */
    uint32_t valid_tokens;   /* 0..256 tokens populated in this page */
    uint32_t flags;          /* bit 0: QJL residual attached; bit 1: sink page pinned */
} GlcuKvPageDesc;

/* Error codes */
#define GLC_UNI_OK                  0
#define GLC_UNI_ERR_INVALID_ARG    -1
#define GLC_UNI_ERR_BUFFER_SMALL   -2
#define GLC_UNI_ERR_CORRUPT_STREAM -3
#define GLC_UNI_ERR_PALETTE_FULL   -4
#define GLC_UNI_ERR_OOM            -5
#define GLC_UNI_ERR_INTERNAL       -6

/* Mixed ternary v1: layout 0 flat tiles, 1 down 64x128 tiles, 2 uniform
 * unrestricted groups. Offsets are in bytes. Validate once before execution. */
GLC_UNI_API int glc_mixed128_validate(const uint8_t *, size_t, const uint8_t *,
    const uint32_t *, size_t, uint32_t, uint32_t, unsigned);
GLC_UNI_API int glc_mixed128_linear(const uint8_t *, size_t, const uint8_t *,
    const uint32_t *, size_t, uint32_t, uint32_t, unsigned, const float *, size_t, float *);
GLC_UNI_API int glc_mixed128_linear_backward_input(const uint8_t *, size_t, const uint8_t *,
    const uint32_t *, size_t, uint32_t, uint32_t, unsigned, const float *, size_t, float *);
GLC_UNI_API int glc_mixed128_embedding(const uint8_t *, size_t, const uint8_t *,
    const uint32_t *, size_t, uint32_t, uint32_t, unsigned, const int64_t *, size_t, float *);


/* Return static version string and compiled platform/SIMD capabilities. */
GLC_UNI_API const char *glc_uni_version(void);
GLC_UNI_API uint32_t glc_uni_cpu_caps(void);

/*
 * 16-lane interleaved 32-bit byte-rANS encode/decode (exact wire parity with Python).
 * Returns encoded byte count via *out_written; negative error code on failure.
 */
GLC_UNI_API int glc_uni_rans16_encode(
    const uint8_t *src,
    size_t n_symbols,
    uint8_t *dst,
    size_t dst_cap,
    size_t *out_written
);

GLC_UNI_API int glc_uni_rans16_decode(
    const uint8_t *blob,
    size_t blob_len,
    uint8_t *dst,
    size_t dst_cap,
    size_t *out_symbols
);

/*
 * PALETTE4 (<=16 distinct uint8 symbols -> 4-bit nibbles + LUT).
 * Wire format: [u8 k][u32 n][k bytes lut][ceil(n/2) bytes packed nibbles]
 */
GLC_UNI_API int glc_uni_palette4_encode(
    const uint8_t *src,
    size_t n_symbols,
    uint8_t *dst,
    size_t dst_cap,
    size_t *out_written
);

GLC_UNI_API int glc_uni_palette4_decode(
    const uint8_t *blob,
    size_t blob_len,
    uint8_t *dst,
    size_t dst_cap,
    size_t *out_symbols
);

/*
 * Fused CPU/SIMD GEMV directly from VRAM/RAM-resident PALETTE4 BF16 weights.
 * Zero full BF16 matrix materialization.
 *
 * Layout for weight matrix W of shape [out_features, in_features] (in_features even):
 *   exp_nibbles : uint8[out_features * (in_features / 2)]
 *                 low nibble = even col exponent index, high nibble = odd col exponent index
 *   sign_mant   : uint8[out_features * in_features]
 *                 bit 7 = sign, bits 0..6 = BF16 mantissa
 *   exp_lut     : uint8[16] mapping 4-bit index -> 8-bit BF16 exponent
 *   x           : float32[batch, in_features]
 *   y           : float32[batch, out_features]
 */
GLC_UNI_API int glc_uni_fused_gemv_palette4_bf16(
    const uint8_t *exp_nibbles,
    const uint8_t *sign_mant,
    const uint8_t *exp_lut,
    const float *x,
    float *y,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features
);

/*
 * Fused CPU/SIMD GEMV directly from PALETTE4 FP8 (E4M3FN) weights.
 *   code_nibbles : uint8[out_features * (in_features / 2)]
 *   fp8_lut      : float32[16] pre-decoded FP8 values for the 16 palette codes
 */
GLC_UNI_API int glc_uni_fused_gemv_palette4_lut16(
    const uint8_t *code_nibbles,
    const float *val_lut16,
    const float *x,
    float *y,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features
);

/*
 * Fused CPU/SIMD GEMV directly from GeoRefine BW_16 GSR64 compressed weights.
 * Supports BOTH Release B (~2.1 bpw) and Certified Lossless Track B (5.41 bpw)
 * because it decodes arbitrary signed integer lattice coordinates z_codes +
 * 16-bit RM(1,4) parity/coset bitmask + GSR64 scales on the fly.
 *
 * Layout for W [out_features, in_features] (in_features % 64 == 0):
 *   z_codes  : int8[out_features * in_features]     (integer lattice coords, e.g. 2*z)
 *   cid      : uint8[out_features * (in_features / 16)] (RM(1,4) codeword id 0..31)
 *   scales   : float32[out_features * (in_features / 64)] (GSR64 group scale)
 *   delta    : float32 scalar lattice step (0.15 / 0.095 / etc.)
 *   Reconstructed weight per element: w = (2.0f * z_codes[i] + rm14_bit(cid, i&15)) * scales[grp] * delta
 */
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
);

/*
 * Fused qLLM Hamilton Quaternion GEMV directly from compressed PALETTE4 BF16 blades.
 * Computes y_q = W_q * x_q under Hamilton quaternion multiplication without
 * materializing uncompressed BF16/FP32 quaternion weights.
 *
 * Each of the 4 blades (w, i, j, k) has its own PALETTE4 exponent nibble stream,
 * sign+mantissa byte stream, and 16-entry exponent LUT.
 *   x : float32[batch, in_q, 4]   (interleaved w, i, j, k)
 *   y : float32[batch, out_q, 4]
 */
GLC_UNI_API int glc_uni_fused_gemv_quaternion_bf16_palette4(
    const uint8_t *const exp_nibbles[4],
    const uint8_t *const sign_mant[4],
    const uint8_t *const exp_lut[4],
    const float *x,
    float *y,
    uint32_t batch,
    uint32_t out_q,
    uint32_t in_q
);

/* Zero-refusal BF16 PALETTE4 + CSR escape lane fused GEMV (accepts ANY BF16 tensor). */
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
);

/* Entropy-packed BW_16 GSR64 canonical Huffman (LMAX=12) on-the-fly fused GEMV.
 * Achieves full ~3.0x live VRAM savings (~5.41 bpw Track B Lossless or ~2.1 bpw Release B). */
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
);


/* Fast C17 canonical Huffman MSB bit-packer for BW_16 GSR64 groups.
 * Exact bit-for-bit wire parity with pack_bw16_huff_gsr64() and all GPU decoders.
 * out_stream must have capacity >= worst_case_bytes (or query with out_stream=NULL).
 */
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
);

/* Exact f32 dequantization helpers for C/Eshkol/host runtimes (zero Python). */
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
);

/* Fast bit-exact LMAX=12 canonical Huffman decode to int8 z_codes[out_features, in_features]. */
GLC_UNI_API int glc_uni_bw16_huff_decode_z_i8(
    const uint8_t *huff_stream,
    size_t huff_stream_len,
    const uint32_t *grp_bit_off,
    const uint16_t *huff_lut,
    int8_t *out_z,
    uint32_t out_features,
    uint32_t in_features
);

/* Fast single-call C17 LMAX=12 canonical Huffman encoder for int8 z_codes[out_features, in_features].
 * Builds histogram, length-limited (LMAX=12) canonical codes, 4096-entry decode LUT, and packed bitstream.
 * Call with out_stream=NULL to query required byte capacity in *out_stream_len (also fills out_huff_lut).
 */
GLC_UNI_API int glc_uni_bw16_huff_encode_z_i8(
    const int8_t *z_codes,
    uint32_t out_features,
    uint32_t in_features,
    uint8_t *out_stream,
    size_t out_stream_cap,
    size_t *out_stream_len,
    uint32_t *grp_bit_off,
    uint16_t *out_huff_lut
);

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
);

/*
 * Phase 1 (F1): Fused RMSNorm + GSR-64 Fast Walsh-Hadamard Transform (fwht64).
 * Computes y_b = (1/8) * H_64 * diag(signs_64) * RMSNorm(x_b, norm_w, eps)
 * for each 64-element block across hidden_dim (must be a multiple of 64).
 * If unit_offset != 0, applies Qwen3.5/3.8 (1.0f + norm_w[j]); if norm_w == NULL, skips scaling.
 * If signs_64 == NULL, uses all +1 signs.
 */
GLC_UNI_API int glc_uni_rmsnorm_fwht64_f32(
    const float *x,
    const float *norm_w,
    const int8_t *signs_64,
    float *y,
    uint32_t batch,
    uint32_t hidden_dim,
    float eps,
    int unit_offset
);

/*
 * Phase 1 (F1): Fused Compressed-Base + Low-Rank Surgical/Constitutional Residual GEMV.
 * Computes y = (W_bw16 + lr_scale * U * V^T) * x without mutating compressed base weights.
 *   lr_u : float32[out_features, rank]  (row-major; may be NULL if rank == 0)
 *   lr_v : float32[rank, in_features]   (row-major; may be NULL if rank == 0)
 */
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
);

/*
 * Phase 1 (F1): Compressed Embedding Row-Decode directly from BW_16 Huff2 storage.
 * Decodes only the requested token_ids[0..n_tokens-1] without materializing the vocab table.
 */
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
);

/*
 * Bit-exact lossless BF16 plane-split codec (GLC-BF16 v1).
 * Splits little-endian uint16 BF16 elements into exponent and sign+mantissa planes,
 * selecting the smallest bit-exact coder among {RAW=0, CONST=1, PALETTE4=2, RANS16=3}
 * independently per plane. Header is 32 bytes (little-endian).
 */
#define GLC_UNI_BF16_HEADER_BYTES 32u
#define GLC_UNI_BF16_CODER_RAW      0u
#define GLC_UNI_BF16_CODER_CONST    1u
#define GLC_UNI_BF16_CODER_PALETTE4 2u
#define GLC_UNI_BF16_CODER_RANS16   3u

GLC_UNI_API int glc_uni_bf16_encode(
    const uint8_t *src_bf16,
    size_t n_elems,
    uint8_t *dst,
    size_t dst_cap,
    size_t *out_written
);

GLC_UNI_API int glc_uni_bf16_decode(
    const uint8_t *frame,
    size_t frame_len,
    uint8_t *dst_bf16,
    size_t dst_cap,
    size_t *out_elems
);

#ifdef __cplusplus
}
#endif

#endif /* GLC_UNI_CORE_H */
