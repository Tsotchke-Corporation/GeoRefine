/*
 * ggml_e4m8_bw16.cu — NVIDIA CUDA kernels for GGML_TYPE_BF16_E4M8 and GGML_TYPE_BW16_PACK6.
 *
 * Follows upstream ggml-cuda conventions (sm_80 / sm_89 / sm_90 / sm_100 / sm_120):
 *   - 32-lane warp-shuffle reduction (__shfl_xor_sync)
 *   - Shared-memory 16-entry exponent LUT for E4M8
 *   - Coalesced uint2 / float4 loads across 256-weight E4M8 blocks and 16-weight BW16 sub-blocks
 *   - Exact CSR escape accumulation for 0-bit-flip BF16 parity and lossless BW16-Pack6
 */

#include <cuda_runtime.h>
#include <stdint.h>

#include "ggml_e4m8_bw16.h"

__device__ __constant__ uint16_t d_ggml_bw16_rm14_masks[32] = {
    0x0000u, 0xAAAAu, 0xCCCCu, 0x6666u, 0xF0F0u, 0x5A5Au, 0x3C3Cu, 0x9696u,
    0xFF00u, 0x55AAu, 0x33CCu, 0x9966u, 0x0FF0u, 0xA55Au, 0xC33Cu, 0x6996u,
    0xFFFFu, 0x5555u, 0x3333u, 0x9999u, 0x0F0Fu, 0xA5A5u, 0xC3C3u, 0x6969u,
    0x00FFu, 0xAA55u, 0xCC33u, 0x6699u, 0xF00Fu, 0x5AA5u, 0x3CC3u, 0x9669u,
};

__device__ __constant__ uint8_t d_ggml_fwht64_seq_perm[64] = {
     0u, 32u, 48u, 16u, 24u, 56u, 40u,  8u, 12u, 44u, 60u, 28u, 20u, 52u, 36u,  4u,
     6u, 38u, 54u, 22u, 30u, 62u, 46u, 14u, 10u, 42u, 58u, 26u, 18u, 50u, 34u,  2u,
     3u, 35u, 51u, 19u, 27u, 59u, 43u, 11u, 15u, 47u, 63u, 31u, 23u, 55u, 39u,  7u,
     5u, 37u, 53u, 21u, 29u, 61u, 45u, 13u,  9u, 41u, 57u, 25u, 17u, 49u, 33u,  1u,
};

static __device__ __forceinline__ float ggml_warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

/* -------------------------------------------------------------------------
 * GGML_TYPE_BF16_E4M8: Fused GEMV (4 rows per warp, 8 warps per block = 256 threads)
 * ------------------------------------------------------------------------- */
__global__ void mul_mv_bf16_e4m8_f32_kernel(
    const uint32_t * __restrict__ packed,
    const uint32_t * __restrict__ lut,
    const uint32_t * __restrict__ row_ptr,
    const uint16_t * __restrict__ esc_col,
    const uint16_t * __restrict__ esc_val,
    const float    * __restrict__ x,
    float          * __restrict__ y,
    uint32_t                      n_rows,
    uint32_t                      n_cols)
{
    __shared__ uint32_t elut[16];
    const uint32_t tid = threadIdx.x;
    if (tid < 16u) {
        elut[tid] = lut[tid];
    }
    __syncthreads();

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t row0    = (blockIdx.x * 8u + warp_id) * 4u;
    if (row0 >= n_rows) {
        return;
    }

    const uint32_t n_blk = n_cols >> 8;
    const float4  *xv    = reinterpret_cast<const float4 *>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint32_t blk = 0u; blk < n_blk; ++blk) {
        const uint32_t x_idx = blk * 64u + lane * 2u;
        const float4   xa    = xv[x_idx];
        const float4   xb    = xv[x_idx + 1u];

        #define CUDA_E4M8_ACC_ROW(R_OFF, ACC)                                                                           \
            do {                                                                                                        \
                const uint32_t *bp  = packed + ((uint64_t)(row0 + (R_OFF)) * (uint64_t)n_blk + (uint64_t)blk) * 96ull;  \
                const uint2     s01 = reinterpret_cast<const uint2 *>(bp)[lane];                                        \
                const uint32_t  s0  = s01.x;                                                                            \
                const uint32_t  s1  = s01.y;                                                                            \
                const uint32_t  nb  = bp[64u + lane];                                                                   \
                const float fw0 = __uint_as_float(((s0 & 0x00000080u) << 24) | elut[(nb >>  0) & 0xFu] | ((s0 & 0x0000007Fu) << 16)); \
                const float fw1 = __uint_as_float(((s0 & 0x00008000u) << 16) | elut[(nb >>  4) & 0xFu] | ((s0 & 0x00007F00u) <<  8)); \
                const float fw2 = __uint_as_float(((s0 & 0x00800000u) <<  8) | elut[(nb >>  8) & 0xFu] | ((s0 & 0x007F0000u)      )); \
                const float fw3 = __uint_as_float(((s0 & 0x80000000u)      ) | elut[(nb >> 12) & 0xFu] | ((s0 & 0x7F000000u) >>  8)); \
                const float fw4 = __uint_as_float(((s1 & 0x00000080u) << 24) | elut[(nb >> 16) & 0xFu] | ((s1 & 0x0000007Fu) << 16)); \
                const float fw5 = __uint_as_float(((s1 & 0x00008000u) << 16) | elut[(nb >> 20) & 0xFu] | ((s1 & 0x00007F00u) <<  8)); \
                const float fw6 = __uint_as_float(((s1 & 0x00800000u) <<  8) | elut[(nb >> 24) & 0xFu] | ((s1 & 0x007F0000u)      )); \
                const float fw7 = __uint_as_float(((s1 & 0x80000000u)      ) | elut[(nb >> 28) & 0xFu] | ((s1 & 0x7F000000u) >>  8)); \
                (ACC) = fmaf(fw0, xa.x, (ACC)); (ACC) = fmaf(fw1, xa.y, (ACC));                                         \
                (ACC) = fmaf(fw2, xa.z, (ACC)); (ACC) = fmaf(fw3, xa.w, (ACC));                                         \
                (ACC) = fmaf(fw4, xb.x, (ACC)); (ACC) = fmaf(fw5, xb.y, (ACC));                                         \
                (ACC) = fmaf(fw6, xb.z, (ACC)); (ACC) = fmaf(fw7, xb.w, (ACC));                                         \
            } while (0)

        CUDA_E4M8_ACC_ROW(0u, acc0);
        if (row0 + 1u < n_rows) { CUDA_E4M8_ACC_ROW(1u, acc1); }
        if (row0 + 2u < n_rows) { CUDA_E4M8_ACC_ROW(2u, acc2); }
        if (row0 + 3u < n_rows) { CUDA_E4M8_ACC_ROW(3u, acc3); }

        #undef CUDA_E4M8_ACC_ROW
    }

    #define CUDA_E4M8_FIX_AND_STORE(R_OFF, ACC)                                                   \
        do {                                                                                      \
            if (row0 + (R_OFF) < n_rows) {                                                        \
                if (row_ptr != nullptr && esc_col != nullptr && esc_val != nullptr) {             \
                    const uint32_t ea = row_ptr[row0 + (R_OFF)];                                  \
                    const uint32_t eb = row_ptr[row0 + (R_OFF) + 1u];                             \
                    for (uint32_t ei = ea + lane; ei < eb; ei += 32u) {                           \
                        const float wv = __uint_as_float(((uint32_t)esc_val[ei]) << 16);          \
                        (ACC) = fmaf(wv, x[esc_col[ei]], (ACC));                                  \
                    }                                                                             \
                }                                                                                 \
                const float tot = ggml_warp_reduce_sum((ACC));                                    \
                if (lane == 0u) {                                                                 \
                    y[row0 + (R_OFF)] = tot;                                                      \
                }                                                                                 \
            }                                                                                     \
        } while (0)

    CUDA_E4M8_FIX_AND_STORE(0u, acc0);
    CUDA_E4M8_FIX_AND_STORE(1u, acc1);
    CUDA_E4M8_FIX_AND_STORE(2u, acc2);
    CUDA_E4M8_FIX_AND_STORE(3u, acc3);

    #undef CUDA_E4M8_FIX_AND_STORE
}

/* -------------------------------------------------------------------------
 * GGML_TYPE_BF16_E4M8: Bit-exact materialize to raw BF16 uint16 (prefill)
 * ------------------------------------------------------------------------- */
__global__ void dequant_bf16_e4m8_u16_kernel(
    const uint32_t * __restrict__ packed,
    const uint32_t * __restrict__ lut,
    const uint32_t * __restrict__ row_ptr,
    const uint16_t * __restrict__ esc_col,
    const uint16_t * __restrict__ esc_val,
    uint16_t       * __restrict__ out_u16,
    uint32_t                      n_rows,
    uint32_t                      n_cols)
{
    __shared__ uint32_t elut16[16];
    const uint32_t tid = threadIdx.x;
    if (tid < 16u) {
        elut16[tid] = lut[tid] >> 16;
    }
    __syncthreads();

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t row     = blockIdx.x * 8u + warp_id;
    if (row >= n_rows) {
        return;
    }

    const uint32_t n_blk = n_cols >> 8;
    uint4         *dst4  = reinterpret_cast<uint4 *>(out_u16 + (uint64_t)row * (uint64_t)n_cols);

    for (uint32_t blk = 0u; blk < n_blk; ++blk) {
        const uint32_t *bp  = packed + ((uint64_t)row * (uint64_t)n_blk + (uint64_t)blk) * 96ull;
        const uint2     s01 = reinterpret_cast<const uint2 *>(bp)[lane];
        const uint32_t  s0  = s01.x;
        const uint32_t  s1  = s01.y;
        const uint32_t  nb  = bp[64u + lane];

        const uint32_t w0 = ((s0 & 0x00000080u) <<  8) | elut16[(nb >>  0) & 0xFu] | ((s0 >>  0) & 0x7Fu);
        const uint32_t w1 = ((s0 & 0x00008000u)      ) | elut16[(nb >>  4) & 0xFu] | ((s0 >>  8) & 0x7Fu);
        const uint32_t w2 = ((s0 & 0x00800000u) >>  8) | elut16[(nb >>  8) & 0xFu] | ((s0 >> 16) & 0x7Fu);
        const uint32_t w3 = ((s0 & 0x80000000u) >> 16) | elut16[(nb >> 12) & 0xFu] | ((s0 >> 24) & 0x7Fu);
        const uint32_t w4 = ((s1 & 0x00000080u) <<  8) | elut16[(nb >> 16) & 0xFu] | ((s1 >>  0) & 0x7Fu);
        const uint32_t w5 = ((s1 & 0x00008000u)      ) | elut16[(nb >> 20) & 0xFu] | ((s1 >>  8) & 0x7Fu);
        const uint32_t w6 = ((s1 & 0x00800000u) >>  8) | elut16[(nb >> 24) & 0xFu] | ((s1 >> 16) & 0x7Fu);
        const uint32_t w7 = ((s1 & 0x80000000u) >> 16) | elut16[(nb >> 28) & 0xFu] | ((s1 >> 24) & 0x7Fu);

        dst4[blk * 32u + lane] = make_uint4(w0 | (w1 << 16), w2 | (w3 << 16), w4 | (w5 << 16), w6 | (w7 << 16));
    }

    if (row_ptr != nullptr && esc_col != nullptr && esc_val != nullptr) {
        const uint32_t ea    = row_ptr[row];
        const uint32_t eb    = row_ptr[row + 1u];
        uint16_t      *dst16 = out_u16 + (uint64_t)row * (uint64_t)n_cols;
        for (uint32_t ei = ea + lane; ei < eb; ei += 32u) {
            dst16[esc_col[ei]] = esc_val[ei];
        }
    }
}

/* -------------------------------------------------------------------------
 * GGML_TYPE_BW16_PACK6: Fused GEMV (1 row per warp, 8 warps per block)
 * ------------------------------------------------------------------------- */
__global__ void mul_mv_bw16_pack6_f32_kernel(
    const uint32_t * __restrict__ p0,
    const uint32_t * __restrict__ p1,
    const uint32_t * __restrict__ p2,
    const uint8_t  * __restrict__ cid,
    const float    * __restrict__ scales,
    float                         delta,
    const uint32_t * __restrict__ esc_row_ptr,
    const uint16_t * __restrict__ esc_col,
    const int8_t   * __restrict__ esc_z,
    const float    * __restrict__ x,
    float          * __restrict__ y,
    uint32_t                      n_rows,
    uint32_t                      n_cols)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 8u + warp_id;
    if (row >= n_rows) {
        return;
    }

    const uint32_t n_sb   = n_cols >> 4;
    const uint32_t n_grp  = n_cols >> 6;
    const uint64_t sb_off = (uint64_t)row * (uint64_t)n_sb;
    const uint64_t g_off  = (uint64_t)row * (uint64_t)n_grp;

    float acc = 0.0f;

    for (uint32_t sb = lane; sb < n_sb; sb += 32u) {
        const uint32_t w0   = p0[sb_off + sb];
        const uint32_t w1   = p1[sb_off + sb];
        const uint32_t w2   = p2[sb_off + sb];
        const uint16_t mask = d_ggml_bw16_rm14_masks[cid[sb_off + sb] & 31u];
        const float    gs   = ((scales != nullptr) ? scales[g_off + (sb >> 2)] : 1.0f) * delta;

        const float4 *xs = reinterpret_cast<const float4 *>(x + sb * 16u);
        const float4  x0 = xs[0];
        const float4  x1 = xs[1];
        const float4  x2 = xs[2];
        const float4  x3 = xs[3];

        const float z0  = (float)((int32_t)( w0        & 0x3Fu) - 32);
        const float z1  = (float)((int32_t)((w0 >>  6) & 0x3Fu) - 32);
        const float z2  = (float)((int32_t)((w0 >> 12) & 0x3Fu) - 32);
        const float z3  = (float)((int32_t)((w0 >> 18) & 0x3Fu) - 32);
        const float z4  = (float)((int32_t)((w0 >> 24) & 0x3Fu) - 32);
        const float z5  = (float)((int32_t)(((w0 >> 30) & 0x03u) | ((w1 & 0x0Fu) << 2)) - 32);
        const float z6  = (float)((int32_t)((w1 >>  4) & 0x3Fu) - 32);
        const float z7  = (float)((int32_t)((w1 >> 10) & 0x3Fu) - 32);
        const float z8  = (float)((int32_t)((w1 >> 16) & 0x3Fu) - 32);
        const float z9  = (float)((int32_t)((w1 >> 22) & 0x3Fu) - 32);
        const float z10 = (float)((int32_t)(((w1 >> 28) & 0x0Fu) | ((w2 & 0x03u) << 4)) - 32);
        const float z11 = (float)((int32_t)((w2 >>  2) & 0x3Fu) - 32);
        const float z12 = (float)((int32_t)((w2 >>  8) & 0x3Fu) - 32);
        const float z13 = (float)((int32_t)((w2 >> 14) & 0x3Fu) - 32);
        const float z14 = (float)((int32_t)((w2 >> 20) & 0x3Fu) - 32);
        const float z15 = (float)((int32_t)((w2 >> 26) & 0x3Fu) - 32);

        float sb_sum = 0.0f;
        sb_sum = fmaf(fmaf(2.0f, z0,  (float)((mask >>  0) & 1u)), x0.x, sb_sum);
        sb_sum = fmaf(fmaf(2.0f, z1,  (float)((mask >>  1) & 1u)), x0.y, sb_sum);
        sb_sum = fmaf(fmaf(2.0f, z2,  (float)((mask >>  2) & 1u)), x0.z, sb_sum);
        sb_sum = fmaf(fmaf(2.0f, z3,  (float)((mask >>  3) & 1u)), x0.w, sb_sum);
        sb_sum = fmaf(fmaf(2.0f, z4,  (float)((mask >>  4) & 1u)), x1.x, sb_sum);
        sb_sum = fmaf(fmaf(2.0f, z5,  (float)((mask >>  5) & 1u)), x1.y, sb_sum);
        sb_sum = fmaf(fmaf(2.0f, z6,  (float)((mask >>  6) & 1u)), x1.z, sb_sum);
        sb_sum = fmaf(fmaf(2.0f, z7,  (float)((mask >>  7) & 1u)), x1.w, sb_sum);
        sb_sum = fmaf(fmaf(2.0f, z8,  (float)((mask >>  8) & 1u)), x2.x, sb_sum);
        sb_sum = fmaf(fmaf(2.0f, z9,  (float)((mask >>  9) & 1u)), x2.y, sb_sum);
        sb_sum = fmaf(fmaf(2.0f, z10, (float)((mask >> 10) & 1u)), x2.z, sb_sum);
        sb_sum = fmaf(fmaf(2.0f, z11, (float)((mask >> 11) & 1u)), x2.w, sb_sum);
        sb_sum = fmaf(fmaf(2.0f, z12, (float)((mask >> 12) & 1u)), x3.x, sb_sum);
        sb_sum = fmaf(fmaf(2.0f, z13, (float)((mask >> 13) & 1u)), x3.y, sb_sum);
        sb_sum = fmaf(fmaf(2.0f, z14, (float)((mask >> 14) & 1u)), x3.z, sb_sum);
        sb_sum = fmaf(fmaf(2.0f, z15, (float)((mask >> 15) & 1u)), x3.w, sb_sum);

        acc = fmaf(sb_sum, gs, acc);
    }

    if (esc_row_ptr != nullptr && esc_col != nullptr && esc_z != nullptr) {
        const uint32_t ea = esc_row_ptr[row];
        const uint32_t eb = esc_row_ptr[row + 1u];
        for (uint32_t ei = ea + lane; ei < eb; ei += 32u) {
            const uint32_t col = esc_col[ei];
            const float    gs  = ((scales != nullptr) ? scales[g_off + (col >> 6)] : 1.0f) * delta;
            acc = fmaf(2.0f * (float)esc_z[ei] * gs, x[col], acc);
        }
    }

    const float tot = ggml_warp_reduce_sum(acc);
    if (lane == 0u) {
        y[row] = tot;
    }
}

/* -------------------------------------------------------------------------
 * Block-64 Normalized FWHT (Sylvester H_64 or BiIP sequency H_ip^T)
 * ------------------------------------------------------------------------- */
__global__ void fwht64_f32_kernel(
    const float * __restrict__ x,
    float       * __restrict__ y,
    uint32_t                   n_elem,
    int                        is_sequency_t)
{
    __shared__ float buf[64];
    const uint32_t tid  = threadIdx.x;
    const uint32_t base = blockIdx.x * 64u;
    if (base + tid >= n_elem) {
        return;
    }

    if (is_sequency_t != 0) {
        buf[d_ggml_fwht64_seq_perm[tid]] = x[base + tid];
    } else {
        buf[tid] = x[base + tid];
    }
    __syncthreads();

#pragma unroll
    for (uint32_t stride = 1u; stride < 64u; stride <<= 1) {
        const uint32_t partner = tid ^ stride;
        const float    a       = buf[tid];
        const float    b       = buf[partner];
        __syncthreads();
        buf[tid] = (tid < partner) ? (a + b) : (b - a);
        __syncthreads();
    }

    y[base + tid] = buf[tid] * 0.125f;
}

/* -------------------------------------------------------------------------
 * C-linkage Launch Wrappers for ggml-cuda Dispatch
 * ------------------------------------------------------------------------- */
extern "C" {

cudaError_t ggml_cuda_mul_mv_bf16_e4m8_f32(
    const uint32_t *d_packed,
    const uint32_t *d_lut,
    const uint32_t *d_row_ptr,
    const uint16_t *d_esc_col,
    const uint16_t *d_esc_val,
    const float    *d_x,
    float          *d_y,
    uint32_t        n_rows,
    uint32_t        n_cols,
    cudaStream_t    stream)
{
    const uint32_t n_blocks = (n_rows + 31u) / 32u;
    mul_mv_bf16_e4m8_f32_kernel<<<n_blocks, 256, 0, stream>>>(
        d_packed, d_lut, d_row_ptr, d_esc_col, d_esc_val, d_x, d_y, n_rows, n_cols);
    return cudaGetLastError();
}

cudaError_t ggml_cuda_dequant_bf16_e4m8_u16(
    const uint32_t *d_packed,
    const uint32_t *d_lut,
    const uint32_t *d_row_ptr,
    const uint16_t *d_esc_col,
    const uint16_t *d_esc_val,
    uint16_t       *d_out_u16,
    uint32_t        n_rows,
    uint32_t        n_cols,
    cudaStream_t    stream)
{
    const uint32_t n_blocks = (n_rows + 7u) / 8u;
    dequant_bf16_e4m8_u16_kernel<<<n_blocks, 256, 0, stream>>>(
        d_packed, d_lut, d_row_ptr, d_esc_col, d_esc_val, d_out_u16, n_rows, n_cols);
    return cudaGetLastError();
}

cudaError_t ggml_cuda_mul_mv_bw16_pack6_f32(
    const uint32_t *d_p0,
    const uint32_t *d_p1,
    const uint32_t *d_p2,
    const uint8_t  *d_cid,
    const float    *d_scales,
    float           delta,
    const uint32_t *d_esc_row_ptr,
    const uint16_t *d_esc_col,
    const int8_t   *d_esc_z,
    const float    *d_x,
    float          *d_y,
    uint32_t        n_rows,
    uint32_t        n_cols,
    cudaStream_t    stream)
{
    const uint32_t n_blocks = (n_rows + 7u) / 8u;
    mul_mv_bw16_pack6_f32_kernel<<<n_blocks, 256, 0, stream>>>(
        d_p0, d_p1, d_p2, d_cid, d_scales, delta, d_esc_row_ptr, d_esc_col, d_esc_z, d_x, d_y, n_rows, n_cols);
    return cudaGetLastError();
}

cudaError_t ggml_cuda_fwht64_f32(
    const float *d_x,
    float       *d_y,
    uint32_t     n_elem,
    int          is_sequency_t,
    cudaStream_t stream)
{
    const uint32_t n_blocks = n_elem / 64u;
    fwht64_f32_kernel<<<n_blocks, 64, 0, stream>>>(d_x, d_y, n_elem, is_sequency_t);
    return cudaGetLastError();
}

} /* extern "C" */
