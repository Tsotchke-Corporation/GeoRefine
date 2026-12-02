/*
 * GLC-U (GLC-UNI1) Single-Source Portable CUDA & AMD ROCm/HIP Fused Kernels
 *
 * Zero uncompressed weight materialization in VRAM:
 *   1. Fused PALETTE4 BF16 GEMV (warp/wavefront parallel)
 *   2. Fused BW_16 GSR64 GEMV (supports BOTH 2.1 bpw Release B & 5.41 bpw Certified Lossless)
 *   3. Fused qLLM Hamilton Quaternion BF16 GEMV
 */
#include "glc_uni_kernels.cuh"

__device__ __constant__ uint16_t D_RM14_MASKS[32] = {
    0x0000u, 0xAAAAu, 0xCCCCu, 0x6666u, 0xF0F0u, 0x5A5Au, 0x3C3Cu, 0x9696u,
    0xFF00u, 0x55AAu, 0x33CCu, 0x9966u, 0x0FF0u, 0xA55Au, 0xC33Cu, 0x6996u,
    0xFFFFu, 0x5555u, 0x3333u, 0x9999u, 0x0F0Fu, 0xA5A5u, 0xC3C3u, 0x6969u,
    0x00FFu, 0xAA55u, 0xCC33u, 0x6699u, 0xF00Fu, 0x5AA5u, 0x3CC3u, 0x9669u
};

__device__ __forceinline__ float d_bf16_from_planes(uint8_t exp_byte, uint8_t sm_byte) {
    uint32_t bits = ((uint32_t)(sm_byte & 0x80u) << 24)
                  | ((uint32_t)exp_byte << 23)
                  | ((uint32_t)(sm_byte & 0x7Fu) << 16);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float d_warp_sum(float v) {
    for (int offset = GLC_GPU_WARP_SIZE >> 1; offset > 0; offset >>= 1) {
        v += GLC_SHFL_DOWN(v, offset);
    }
    return v;
}

__global__ void k_glc_uni_palette4_bf16_gemv(
    const uint8_t *__restrict__ exp_nibbles,
    const uint8_t *__restrict__ sign_mant,
    const uint8_t *__restrict__ exp_lut,
    const float   *__restrict__ x,
    float         *__restrict__ y,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features
) {
    uint32_t warp = threadIdx.x / GLC_GPU_WARP_SIZE;
    uint32_t lane = threadIdx.x % GLC_GPU_WARP_SIZE;
    uint32_t row  = blockIdx.x * 4u + warp;
    uint32_t b    = blockIdx.y;

    __shared__ uint8_t s_lut[16];
    if (threadIdx.x < 16u) s_lut[threadIdx.x] = exp_lut[threadIdx.x];
    __syncthreads();
    if (row >= out_features || b >= batch) return;

    uint32_t half_k = in_features >> 1;
    const uint8_t *en = exp_nibbles + (size_t)row * half_k;
    const uint8_t *sm = sign_mant   + (size_t)row * in_features;
    const float2  *xb2 = reinterpret_cast<const float2 *>(x + (size_t)b * in_features);

    float acc = 0.0f;
    for (uint32_t pair = lane; pair < half_k; pair += GLC_GPU_WARP_SIZE) {
        uint8_t nib = __ldg(en + pair);
        uint8_t sm0 = __ldg(sm + pair * 2u);
        uint8_t sm1 = __ldg(sm + pair * 2u + 1u);
        float2 xv = __ldg(xb2 + pair);
        float w0 = d_bf16_from_planes(s_lut[nib & 0x0Fu], sm0);
        float w1 = d_bf16_from_planes(s_lut[nib >> 4],    sm1);
        acc = fmaf(w0, xv.x, acc);
        acc = fmaf(w1, xv.y, acc);
    }

    float sum = d_warp_sum(acc);
    if (lane == 0u) {
        y[(size_t)b * out_features + row] = sum;
    }
}

__global__ void k_glc_uni_bw16_gsr64_gemv(
    const int8_t  *__restrict__ z_codes,
    const uint8_t *__restrict__ cid,
    const float   *__restrict__ scales,
    float delta,
    const float   *__restrict__ x,
    float         *__restrict__ y,
    uint32_t batch,
    uint32_t out_features,
    uint32_t in_features
) {
    uint32_t warp = threadIdx.x / GLC_GPU_WARP_SIZE;
    uint32_t lane = threadIdx.x % GLC_GPU_WARP_SIZE;
    uint32_t row  = blockIdx.x * 4u + warp;
    uint32_t b    = blockIdx.y;
    if (row >= out_features || b >= batch) return;

    uint32_t n_blocks16 = in_features >> 4;
    uint32_t n_groups64 = in_features >> 6;
    const int4    *zr4 = reinterpret_cast<const int4 *>(z_codes + (size_t)row * in_features);
    const uint8_t *cr  = cid    + (size_t)row * n_blocks16;
    const float   *sr  = scales + (size_t)row * n_groups64;
    const float4  *xb4 = reinterpret_cast<const float4 *>(x + (size_t)b * in_features);

    float acc = 0.0f;
    for (uint32_t blk = lane; blk < n_blocks16; blk += GLC_GPU_WARP_SIZE) {
        uint16_t mask = D_RM14_MASKS[__ldg(cr + blk) & 31u];
        float sc = __ldg(sr + (blk >> 2)) * delta;
        int4 zvec = __ldg(zr4 + blk);
        const int8_t *zb = reinterpret_cast<const int8_t *>(&zvec);
        float4 x0 = __ldg(xb4 + blk * 4u + 0u);
        float4 x1 = __ldg(xb4 + blk * 4u + 1u);
        float4 x2 = __ldg(xb4 + blk * 4u + 2u);
        float4 x3 = __ldg(xb4 + blk * 4u + 3u);
        float blk_acc = 0.0f;
        blk_acc = fmaf(2.0f * (float)zb[ 0] + (float)((mask >>  0) & 1u), x0.x, blk_acc);
        blk_acc = fmaf(2.0f * (float)zb[ 1] + (float)((mask >>  1) & 1u), x0.y, blk_acc);
        blk_acc = fmaf(2.0f * (float)zb[ 2] + (float)((mask >>  2) & 1u), x0.z, blk_acc);
        blk_acc = fmaf(2.0f * (float)zb[ 3] + (float)((mask >>  3) & 1u), x0.w, blk_acc);
        blk_acc = fmaf(2.0f * (float)zb[ 4] + (float)((mask >>  4) & 1u), x1.x, blk_acc);
        blk_acc = fmaf(2.0f * (float)zb[ 5] + (float)((mask >>  5) & 1u), x1.y, blk_acc);
        blk_acc = fmaf(2.0f * (float)zb[ 6] + (float)((mask >>  6) & 1u), x1.z, blk_acc);
        blk_acc = fmaf(2.0f * (float)zb[ 7] + (float)((mask >>  7) & 1u), x1.w, blk_acc);
        blk_acc = fmaf(2.0f * (float)zb[ 8] + (float)((mask >>  8) & 1u), x2.x, blk_acc);
        blk_acc = fmaf(2.0f * (float)zb[ 9] + (float)((mask >>  9) & 1u), x2.y, blk_acc);
        blk_acc = fmaf(2.0f * (float)zb[10] + (float)((mask >> 10) & 1u), x2.z, blk_acc);
        blk_acc = fmaf(2.0f * (float)zb[11] + (float)((mask >> 11) & 1u), x2.w, blk_acc);
        blk_acc = fmaf(2.0f * (float)zb[12] + (float)((mask >> 12) & 1u), x3.x, blk_acc);
        blk_acc = fmaf(2.0f * (float)zb[13] + (float)((mask >> 13) & 1u), x3.y, blk_acc);
        blk_acc = fmaf(2.0f * (float)zb[14] + (float)((mask >> 14) & 1u), x3.z, blk_acc);
        blk_acc = fmaf(2.0f * (float)zb[15] + (float)((mask >> 15) & 1u), x3.w, blk_acc);
        acc = fmaf(blk_acc, sc, acc);
    }

    float sum = d_warp_sum(acc);
    if (lane == 0u) {
        y[(size_t)b * out_features + row] = sum;
    }
}

__global__ void k_glc_uni_quaternion_bf16_gemv(
    const uint8_t *__restrict__ en_all,
    const uint8_t *__restrict__ sm_all,
    const uint8_t *__restrict__ lut_all,
    const float   *__restrict__ x,
    float         *__restrict__ y,
    uint32_t batch,
    uint32_t out_q,
    uint32_t in_q
) {
    uint32_t row  = blockIdx.x;
    uint32_t b    = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (row >= out_q || b >= batch) return;

    __shared__ uint8_t s_lut[64];
    for (uint32_t i = lane; i < 64u; i += GLC_GPU_WARP_SIZE) s_lut[i] = lut_all[i];
    __syncthreads();

    uint32_t half_k = in_q >> 1;
    size_t en_stride = (size_t)out_q * half_k;
    size_t sm_stride = (size_t)out_q * in_q;
    const float *xb = x + (size_t)b * in_q * 4u;

    float aw = 0.0f, ai = 0.0f, aj = 0.0f, ak = 0.0f;
    for (uint32_t pair = lane; pair < half_k; pair += GLC_GPU_WARP_SIZE) {
        size_t en_off = (size_t)row * half_k + pair;
        uint8_t n0 = en_all[0u * en_stride + en_off];
        uint8_t n1 = en_all[1u * en_stride + en_off];
        uint8_t n2 = en_all[2u * en_stride + en_off];
        uint8_t n3 = en_all[3u * en_stride + en_off];

        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            uint32_t c = pair * 2u + s;
            size_t sm_off = (size_t)row * in_q + c;
            uint8_t i0 = (s == 0u) ? (n0 & 0x0Fu) : (n0 >> 4);
            uint8_t i1 = (s == 0u) ? (n1 & 0x0Fu) : (n1 >> 4);
            uint8_t i2 = (s == 0u) ? (n2 & 0x0Fu) : (n2 >> 4);
            uint8_t i3 = (s == 0u) ? (n3 & 0x0Fu) : (n3 >> 4);

            float ww = d_bf16_from_planes(s_lut[0u  + i0], sm_all[0u * sm_stride + sm_off]);
            float wi = d_bf16_from_planes(s_lut[16u + i1], sm_all[1u * sm_stride + sm_off]);
            float wj = d_bf16_from_planes(s_lut[32u + i2], sm_all[2u * sm_stride + sm_off]);
            float wk = d_bf16_from_planes(s_lut[48u + i3], sm_all[3u * sm_stride + sm_off]);

            float xw = xb[c * 4u + 0u];
            float xi = xb[c * 4u + 1u];
            float xj = xb[c * 4u + 2u];
            float xk = xb[c * 4u + 3u];

            aw += ww * xw - wi * xi - wj * xj - wk * xk;
            ai += ww * xi + wi * xw + wj * xk - wk * xj;
            aj += ww * xj - wi * xk + wj * xw + wk * xi;
            ak += ww * xk + wi * xj - wj * xi + wk * xw;
        }
    }

    aw = d_warp_sum(aw);
    ai = d_warp_sum(ai);
    aj = d_warp_sum(aj);
    ak = d_warp_sum(ak);
    if (lane == 0u) {
        size_t out_off = ((size_t)b * out_q + row) * 4u;
        y[out_off + 0u] = aw;
        y[out_off + 1u] = ai;
        y[out_off + 2u] = aj;
        y[out_off + 3u] = ak;
    }
}

__device__ __forceinline__ uint32_t d_peek12_msb(const uint8_t *s, uint32_t slen, uint32_t bpos) {
    uint32_t bp = bpos >> 3;
    uint32_t bo = bpos & 7u;
    uint32_t b0 = (bp < slen) ? (uint32_t)s[bp] : 0u;
    uint32_t b1 = (bp + 1u < slen) ? (uint32_t)s[bp + 1u] : 0u;
    uint32_t b2 = (bp + 2u < slen) ? (uint32_t)s[bp + 2u] : 0u;
    return (((b0 << 16) | (b1 << 8) | b2) >> (12u - bo)) & 0xFFFu;
}

__global__ void k_glc_uni_palette4_esc_bf16_gemv(
    const uint8_t  *__restrict__ exp_nibbles,
    const uint8_t  *__restrict__ sign_mant,
    const uint8_t  *__restrict__ exp_lut15,
    const uint32_t *__restrict__ esc_row_offsets,
    const uint32_t *__restrict__ esc_cols,
    const uint8_t  *__restrict__ esc_exps,
    const float    *__restrict__ x,
    float          *__restrict__ y,
    uint32_t batch, uint32_t out_features, uint32_t in_features
) {
    uint32_t row = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    if (row >= out_features || b >= batch) return;
    __shared__ uint8_t s_lut[15];
    if (lane < 15u) s_lut[lane] = exp_lut15[lane];
    __syncthreads();

    uint32_t half_k = in_features >> 1;
    const uint8_t *en = exp_nibbles + (size_t)row * half_k;
    const uint8_t *sm = sign_mant   + (size_t)row * in_features;
    const float   *xb = x           + (size_t)b   * in_features;
    uint32_t esc_lo = esc_row_offsets[row], esc_hi = esc_row_offsets[row + 1u];

    float acc = 0.0f;
    for (uint32_t pair = lane; pair < half_k; pair += GLC_GPU_WARP_SIZE) {
        uint8_t nib = en[pair];
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            uint32_t col = pair * 2u + s;
            uint8_t idx = (s == 0u) ? (nib & 0x0Fu) : (nib >> 4);
            uint8_t eb = 0u;
            if (idx == 15u) {
                uint32_t lo = esc_lo, hi = esc_hi;
                while (lo < hi) {
                    uint32_t mid = (lo + hi) >> 1;
                    uint32_t mc = esc_cols[mid];
                    if (mc == col) { eb = esc_exps[mid]; break; }
                    if (mc < col) lo = mid + 1u; else hi = mid;
                }
            } else {
                eb = s_lut[idx];
            }
            acc = fmaf(d_bf16_from_planes(eb, sm[col]), xb[col], acc);
        }
    }
    float sum = d_warp_sum(acc);
    if (lane == 0u) y[(size_t)b * out_features + row] = sum;
}

__global__ void k_glc_uni_bw16_huff_gsr64_gemv(
    const uint8_t  *__restrict__ huff_stream,
    uint32_t stream_len,
    const uint32_t *__restrict__ grp_bit_off,
    const uint16_t *__restrict__ huff_lut,
    const uint8_t  *__restrict__ cid,
    const float    *__restrict__ scales,
    float delta,
    const float    *__restrict__ x,
    float          *__restrict__ y,
    uint32_t batch, uint32_t out_features, uint32_t in_features
) {
    uint32_t row = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    if (row >= out_features || b >= batch) return;
    uint32_t n_blocks16 = in_features >> 4;
    uint32_t n_groups64 = in_features >> 6;
    const uint32_t *goff = grp_bit_off + (size_t)row * n_groups64;
    const uint8_t  *cr   = cid         + (size_t)row * n_blocks16;
    const float    *sr   = scales      + (size_t)row * n_groups64;
    const float    *xb   = x           + (size_t)b   * in_features;

    float acc = 0.0f;
    for (uint32_t g = lane; g < n_groups64; g += GLC_GPU_WARP_SIZE) {
        uint32_t bpos = goff[g];
        float grp_acc = 0.0f;
        uint32_t base_blk = g << 2;
        for (uint32_t sb = 0u; sb < 4u; ++sb) {
            uint32_t blk = base_blk + sb;
            uint16_t mask = D_RM14_MASKS[cr[blk] & 31u];
            uint32_t k0 = blk << 4;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                uint32_t key = d_peek12_msb(huff_stream, stream_len, bpos);
                uint16_t entry = huff_lut[key];
                int8_t zv = (int8_t)(entry & 0xFFu);
                bpos += (uint32_t)(entry >> 8);
                float parity = (float)((mask >> j) & 1u);
                grp_acc = fmaf(2.0f * (float)zv + parity, xb[k0 + j], grp_acc);
            }
        }
        acc = fmaf(grp_acc, sr[g] * delta, acc);
    }
    float sum = d_warp_sum(acc);
    if (lane == 0u) y[(size_t)b * out_features + row] = sum;
}

/* =========================================================================
 * Phase 1 (F1): Portable BF16 Helpers + Fused RMSNorm+FWHT64 + Split-K LowRank + Tiled GEMM + Embed
 * ========================================================================= */
__device__ __forceinline__ float d_u16_bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ uint16_t d_f32_to_u16_bf16_rn(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return (uint16_t)((u + rounding_bias) >> 16);
}

__global__ void k_glc_uni_rmsnorm_fwht64_bf16(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ norm_w_bf16,
    const int8_t   *__restrict__ signs_64,
    uint16_t       *__restrict__ y_bf16,
    uint32_t batch,
    uint32_t hidden_dim,
    float eps,
    int unit_offset
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    uint32_t tid = threadIdx.x;
    uint32_t n_threads = blockDim.x;

    const uint16_t *xb = x_bf16 + (size_t)b * hidden_dim;
    uint16_t *yb = y_bf16 + (size_t)b * hidden_dim;

    __shared__ float s_partial[8];
    __shared__ float s_inv_rms;

    float ss = 0.0f;
    for (uint32_t j = tid; j < hidden_dim; j += n_threads) {
        float v = d_u16_bf16_to_f32(xb[j]);
        ss = fmaf(v, v, ss);
    }
    ss = d_warp_sum(ss);
    uint32_t wid = tid / GLC_GPU_WARP_SIZE;
    uint32_t lane = tid % GLC_GPU_WARP_SIZE;
    if (lane == 0u) s_partial[wid] = ss;
    __syncthreads();
    if (tid == 0u) {
        uint32_t n_warps = n_threads / GLC_GPU_WARP_SIZE;
        float tot = 0.0f;
        for (uint32_t w = 0u; w < n_warps; ++w) tot += s_partial[w];
        s_inv_rms = rsqrtf(tot / (float)hidden_dim + eps);
    }
    __syncthreads();

    float inv_rms = s_inv_rms;
    uint32_t n_blocks64 = hidden_dim >> 6;
    __shared__ float s_blk[256]; /* up to 4 blocks of 64 per CTA (256 threads) */

    for (uint32_t blk_base = 0u; blk_base < n_blocks64; blk_base += (n_threads >> 6)) {
        uint32_t local_blk = tid >> 6;
        uint32_t local_j   = tid & 63u;
        uint32_t blk = blk_base + local_blk;
        if (blk < n_blocks64) {
            uint32_t idx = (blk << 6) + local_j;
            float val = d_u16_bf16_to_f32(xb[idx]) * inv_rms;
            if (norm_w_bf16) {
                float w = d_u16_bf16_to_f32(norm_w_bf16[idx]);
                val *= unit_offset ? (1.0f + w) : w;
            }
            if (signs_64) {
                val *= (signs_64[idx] < 0) ? -1.0f : 1.0f;
            }
            s_blk[(local_blk << 6) + local_j] = val;
        }
        __syncthreads();
        float *buf = s_blk + (local_blk << 6);
        for (uint32_t stride = 1u; stride < 64u; stride <<= 1) {
            uint32_t partner = local_j ^ stride;
            float a = (blk < n_blocks64) ? buf[local_j] : 0.0f;
            float pv = (blk < n_blocks64) ? buf[partner] : 0.0f;
            __syncthreads();
            if (blk < n_blocks64) {
                buf[local_j] = (local_j < partner) ? (a + pv) : (pv - a);
            }
            __syncthreads();
        }
        if (blk < n_blocks64) {
            uint32_t idx = (blk << 6) + local_j;
            yb[idx] = d_f32_to_u16_bf16_rn(buf[local_j] * 0.125f);
        }
        __syncthreads();
    }
}

/* Split-K=8 deterministic pass 1: each CTA computes one K-slice for one (row, batch) */
#define GLC_SPLIT_K 8u

__global__ void k_glc_uni_bw16_huff_splitk_part1_bf16(
    const uint8_t  *__restrict__ huff_stream,
    uint32_t stream_len,
    const uint32_t *__restrict__ grp_bit_off,
    const uint16_t *__restrict__ huff_lut,
    const uint8_t  *__restrict__ cid,
    const float    *__restrict__ scales,
    float delta,
    const uint16_t *__restrict__ x_bf16,
    float          *__restrict__ splitk_buf,
    uint32_t batch, uint32_t out_features, uint32_t in_features
) {
    uint32_t row = blockIdx.x;
    uint32_t sk  = blockIdx.y;
    uint32_t b   = blockIdx.z;
    uint32_t lane = threadIdx.x;
    if (row >= out_features || sk >= GLC_SPLIT_K || b >= batch) return;

    /* Cooperatively cache 12-bit Huffman LUT (4096 * 2B = 8 KiB) in shared memory */
    __shared__ uint16_t s_lut[4096];
    for (uint32_t i = lane; i < 4096u; i += GLC_GPU_WARP_SIZE) {
        s_lut[i] = huff_lut[i];
    }
    __syncthreads();

    uint32_t n_blocks16 = in_features >> 4;
    uint32_t n_groups64 = in_features >> 6;
    uint32_t g_per_sk   = (n_groups64 + GLC_SPLIT_K - 1u) / GLC_SPLIT_K;
    uint32_t g_start    = sk * g_per_sk;
    uint32_t g_end      = g_start + g_per_sk;
    if (g_end > n_groups64) g_end = n_groups64;

    const uint32_t *goff = grp_bit_off + (size_t)row * n_groups64;
    const uint8_t  *cr   = cid         + (size_t)row * n_blocks16;
    const float    *sr   = scales      + (size_t)row * n_groups64;
    const uint16_t *xb   = x_bf16      + (size_t)b   * in_features;

    float acc = 0.0f;
    for (uint32_t g = g_start + lane; g < g_end; g += GLC_GPU_WARP_SIZE) {
        uint32_t bpos = goff[g];
        float grp_acc = 0.0f;
        uint32_t base_blk = g << 2;
        for (uint32_t sb = 0u; sb < 4u; ++sb) {
            uint32_t blk = base_blk + sb;
            uint16_t mask = D_RM14_MASKS[cr[blk] & 31u];
            uint32_t k0 = blk << 4;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                uint32_t key = d_peek12_msb(huff_stream, stream_len, bpos);
                uint16_t entry = s_lut[key];
                int8_t zv = (int8_t)(entry & 0xFFu);
                bpos += (uint32_t)(entry >> 8);
                float parity = (float)((mask >> j) & 1u);
                grp_acc = fmaf(2.0f * (float)zv + parity, d_u16_bf16_to_f32(xb[k0 + j]), grp_acc);
            }
        }
        acc = fmaf(grp_acc, sr[g] * delta, acc);
    }

    float sum = d_warp_sum(acc);
    if (lane == 0u) {
        splitk_buf[((size_t)b * out_features + row) * GLC_SPLIT_K + sk] = sum;
    }
}

__global__ void k_glc_uni_lowrank_vx_bf16(
    const float    *__restrict__ lr_v,
    const uint16_t *__restrict__ x_bf16,
    float          *__restrict__ lr_tmp,
    uint32_t batch, uint32_t rank, uint32_t in_features, float lr_scale
) {
    uint32_t r = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (r >= rank || b >= batch) return;
    const float *vr = lr_v + (size_t)r * in_features;
    const uint16_t *xb = x_bf16 + (size_t)b * in_features;
    float acc = 0.0f;
    for (uint32_t k = lane; k < in_features; k += GLC_GPU_WARP_SIZE) {
        acc = fmaf(vr[k], d_u16_bf16_to_f32(xb[k]), acc);
    }
    float sum = d_warp_sum(acc);
    if (lane == 0u) lr_tmp[(size_t)b * rank + r] = sum * lr_scale;
}

/* Split-K=8 deterministic pass 2 + fused low-rank epilogue: NO atomics, fixed reduction 0..7 */
__global__ void k_glc_uni_bw16_huff_splitk_reduce_epilogue_bf16(
    const float *__restrict__ splitk_buf,
    const float *__restrict__ lr_u,
    const float *__restrict__ lr_tmp,
    uint16_t    *__restrict__ y_bf16,
    uint32_t batch, uint32_t out_features, uint32_t rank
) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b   = blockIdx.y;
    if (row >= out_features || b >= batch) return;

    const float *skp = splitk_buf + ((size_t)b * out_features + row) * GLC_SPLIT_K;
    float total = 0.0f;
    #pragma unroll
    for (uint32_t sk = 0u; sk < GLC_SPLIT_K; ++sk) {
        total += skp[sk];
    }
    if (rank > 0u && lr_u && lr_tmp) {
        const float *ur = lr_u + (size_t)row * rank;
        const float *tb = lr_tmp + (size_t)b * rank;
        float lr_acc = 0.0f;
        for (uint32_t r = 0u; r < rank; ++r) {
            lr_acc = fmaf(ur[r], tb[r], lr_acc);
        }
        total += lr_acc;
    }
    y_bf16[(size_t)b * out_features + row] = d_f32_to_u16_bf16_rn(total);
}

/*
 * Phase 1 (F1): Fused Dequant-to-Shared-Memory Tiled GEMM for M >= 8 (Prefill & Batching).
 * Unpacks a [TILE_N=16, TILE_K=64] BW16-Huff2 weight tile once into shared memory and
 * reuses it across TILE_M=16 batch rows in strict ascending K-group order (G3a-BI batch invariant).
 */
__global__ void k_glc_uni_bw16_huff_tiled_bf16_gemm(
    const uint8_t  *__restrict__ huff_stream,
    uint32_t stream_len,
    const uint32_t *__restrict__ grp_bit_off,
    const uint16_t *__restrict__ huff_lut,
    const uint8_t  *__restrict__ cid,
    const float    *__restrict__ scales,
    float delta,
    const uint16_t *__restrict__ x_bf16,
    uint16_t       *__restrict__ y_bf16,
    uint32_t batch, uint32_t out_features, uint32_t in_features
) {
    const uint32_t tile_n0 = blockIdx.x * 16u;
    const uint32_t tile_m0 = blockIdx.y * 16u;
    const uint32_t tid = threadIdx.x; /* 256 threads: (m_local=tid/16, n_local=tid%16) */
    const uint32_t m_local = tid >> 4;
    const uint32_t n_local = tid & 15u;
    const uint32_t m_idx = tile_m0 + m_local;
    const uint32_t n_idx = tile_n0 + n_local;

    __shared__ uint16_t s_lut[4096];
    __shared__ float    s_w[16][64];
    __shared__ float    s_x[16][64];

    for (uint32_t i = tid; i < 4096u; i += 256u) {
        s_lut[i] = huff_lut[i];
    }
    __syncthreads();

    const uint32_t n_blocks16 = in_features >> 4;
    const uint32_t n_groups64 = in_features >> 6;
    float acc = 0.0f;

    for (uint32_t g = 0u; g < n_groups64; ++g) {
        /* 16 threads (tid 0..15) decode 16 rows x 64 weights into s_w[16][64] */
        if (tid < 16u) {
            uint32_t row = tile_n0 + tid;
            if (row < out_features) {
                uint32_t bpos = grp_bit_off[(size_t)row * n_groups64 + g];
                float gs = scales[(size_t)row * n_groups64 + g] * delta;
                const uint8_t *cr = cid + (size_t)row * n_blocks16;
                uint32_t base_blk = g << 2;
                for (uint32_t sb = 0u; sb < 4u; ++sb) {
                    uint16_t mask = D_RM14_MASKS[cr[base_blk + sb] & 31u];
                    uint32_t base_j = sb << 4;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        uint32_t key = d_peek12_msb(huff_stream, stream_len, bpos);
                        uint16_t entry = s_lut[key];
                        int8_t zv = (int8_t)(entry & 0xFFu);
                        bpos += (uint32_t)(entry >> 8);
                        float parity = (float)((mask >> j) & 1u);
                        s_w[tid][base_j + j] = (2.0f * (float)zv + parity) * gs;
                    }
                }
            } else {
                for (uint32_t k = 0u; k < 64u; ++k) s_w[tid][k] = 0.0f;
            }
        }
        /* All 256 threads cooperatively load [16][64] BF16 activation tile into s_x */
        for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
            uint32_t ml = idx >> 6;
            uint32_t kl = idx & 63u;
            uint32_t bm = tile_m0 + ml;
            s_x[ml][kl] = (bm < batch) ? d_u16_bf16_to_f32(x_bf16[(size_t)bm * in_features + (g << 6) + kl]) : 0.0f;
        }
        __syncthreads();

        if (m_idx < batch && n_idx < out_features) {
            #pragma unroll
            for (uint32_t k = 0u; k < 64u; ++k) {
                acc = fmaf(s_w[n_local][k], s_x[m_local][k], acc);
            }
        }
        __syncthreads();
    }

    if (m_idx < batch && n_idx < out_features) {
        y_bf16[(size_t)m_idx * out_features + n_idx] = d_f32_to_u16_bf16_rn(acc);
    }
}

__global__ void k_glc_uni_bw16_huff_embed_row_bf16(
    const uint8_t  *__restrict__ huff_stream,
    uint32_t stream_len,
    const uint32_t *__restrict__ grp_bit_off,
    const uint16_t *__restrict__ huff_lut,
    const uint8_t  *__restrict__ cid,
    const float    *__restrict__ scales,
    float delta,
    const uint32_t *__restrict__ token_ids,
    uint32_t n_tokens, uint32_t vocab_size, uint32_t hidden_dim,
    uint16_t       *__restrict__ out_bf16
) {
    uint32_t t = blockIdx.x;
    uint32_t g = blockIdx.y * blockDim.x + threadIdx.x;
    uint32_t n_groups64 = hidden_dim >> 6;
    if (t >= n_tokens || g >= n_groups64) return;

    uint32_t row = token_ids[t];
    if (row >= vocab_size) return;

    uint32_t n_blocks16 = hidden_dim >> 4;
    uint32_t bpos = grp_bit_off[(size_t)row * n_groups64 + g];
    float gs = scales[(size_t)row * n_groups64 + g] * delta;
    const uint8_t *cr = cid + (size_t)row * n_blocks16;
    uint16_t *dst = out_bf16 + (size_t)t * hidden_dim + (g << 6);

    uint32_t base_blk = g << 2;
    for (uint32_t sb = 0u; sb < 4u; ++sb) {
        uint16_t mask = D_RM14_MASKS[cr[base_blk + sb] & 31u];
        uint32_t base_j = sb << 4;
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            uint32_t key = d_peek12_msb(huff_stream, stream_len, bpos);
            uint16_t entry = huff_lut[key];
            int8_t zv = (int8_t)(entry & 0xFFu);
            bpos += (uint32_t)(entry >> 8);
            float parity = (float)((mask >> j) & 1u);
            dst[base_j + j] = d_f32_to_u16_bf16_rn((2.0f * (float)zv + parity) * gs);
        }
    }
}

extern "C" {

GLC_GPU_EXPORT int glc_uni_gpu_launch_palette4_bf16_gemv(
    const uint8_t *d_exp_nibbles, const uint8_t *d_sign_mant, const uint8_t *d_exp_lut,
    const float *d_x, float *d_y,
    uint32_t batch, uint32_t out_features, uint32_t in_features, GLC_GPU_STREAM_T stream
) {
    dim3 grid((out_features + 3u) >> 2, batch, 1);
    dim3 block(GLC_GPU_WARP_SIZE * 4u, 1, 1);
    k_glc_uni_palette4_bf16_gemv<<<grid, block, 0, stream>>>(
        d_exp_nibbles, d_sign_mant, d_exp_lut, d_x, d_y, batch, out_features, in_features
    );
    return 0;
}

GLC_GPU_EXPORT int glc_uni_gpu_launch_bw16_gsr64_gemv(
    const int8_t *d_z_codes, const uint8_t *d_cid, const float *d_scales, float delta,
    const float *d_x, float *d_y,
    uint32_t batch, uint32_t out_features, uint32_t in_features, GLC_GPU_STREAM_T stream
) {
    dim3 grid((out_features + 3u) >> 2, batch, 1);
    dim3 block(GLC_GPU_WARP_SIZE * 4u, 1, 1);
    k_glc_uni_bw16_gsr64_gemv<<<grid, block, 0, stream>>>(
        d_z_codes, d_cid, d_scales, delta, d_x, d_y, batch, out_features, in_features
    );
    return 0;
}

GLC_GPU_EXPORT int glc_uni_gpu_launch_quaternion_bf16_gemv(
    const uint8_t *d_en_all, const uint8_t *d_sm_all, const uint8_t *d_lut_all,
    const float *d_x, float *d_y,
    uint32_t batch, uint32_t out_q, uint32_t in_q, GLC_GPU_STREAM_T stream
) {
    dim3 grid(out_q, batch, 1);
    dim3 block(GLC_GPU_WARP_SIZE, 1, 1);
    k_glc_uni_quaternion_bf16_gemv<<<grid, block, 0, stream>>>(
        d_en_all, d_sm_all, d_lut_all, d_x, d_y, batch, out_q, in_q
    );
    return 0;
}

GLC_GPU_EXPORT int glc_uni_gpu_launch_palette4_esc_bf16_gemv(
    const uint8_t *d_en, const uint8_t *d_sm, const uint8_t *d_lut15,
    const uint32_t *d_ero, const uint32_t *d_ec, const uint8_t *d_ee,
    const float *d_x, float *d_y,
    uint32_t batch, uint32_t out_features, uint32_t in_features, GLC_GPU_STREAM_T stream
) {
    dim3 grid(out_features, batch, 1), block(GLC_GPU_WARP_SIZE, 1, 1);
    k_glc_uni_palette4_esc_bf16_gemv<<<grid, block, 0, stream>>>(
        d_en, d_sm, d_lut15, d_ero, d_ec, d_ee, d_x, d_y, batch, out_features, in_features
    );
    return 0;
}

GLC_GPU_EXPORT int glc_uni_gpu_launch_bw16_huff_gsr64_gemv(
    const uint8_t *d_hs, uint32_t slen, const uint32_t *d_goff, const uint16_t *d_hlut,
    const uint8_t *d_cid, const float *d_scales, float delta,
    const float *d_x, float *d_y,
    uint32_t batch, uint32_t out_features, uint32_t in_features, GLC_GPU_STREAM_T stream
) {
    dim3 grid(out_features, batch, 1), block(GLC_GPU_WARP_SIZE, 1, 1);
    k_glc_uni_bw16_huff_gsr64_gemv<<<grid, block, 0, stream>>>(
        d_hs, slen, d_goff, d_hlut, d_cid, d_scales, delta, d_x, d_y, batch, out_features, in_features
    );
    return 0;
}

GLC_GPU_EXPORT int glc_uni_gpu_launch_rmsnorm_fwht64_bf16(
    const uint16_t *d_x_bf16, const uint16_t *d_norm_w_bf16, const int8_t *d_signs_64,
    uint16_t *d_y_bf16, uint32_t batch, uint32_t hidden_dim, float eps, int unit_offset,
    GLC_GPU_STREAM_T stream
) {
    if (!d_x_bf16 || !d_y_bf16 || batch == 0u || hidden_dim == 0u || (hidden_dim & 63u) != 0u) return -1;
    dim3 grid(batch, 1, 1), block(256, 1, 1);
    k_glc_uni_rmsnorm_fwht64_bf16<<<grid, block, 0, stream>>>(
        d_x_bf16, d_norm_w_bf16, d_signs_64, d_y_bf16, batch, hidden_dim, eps, unit_offset
    );
    return 0;
}

GLC_GPU_EXPORT int glc_uni_gpu_launch_bw16_huff_splitk_lowrank_bf16_gemv(
    const uint8_t *d_hs, uint32_t slen, const uint32_t *d_goff, const uint16_t *d_hlut,
    const uint8_t *d_cid, const float *d_scales, float delta,
    const float *d_lr_u, const float *d_lr_v, uint32_t rank, float lr_scale,
    const uint16_t *d_x_bf16, uint16_t *d_y_bf16, float *d_splitk_buf, float *d_lr_tmp,
    uint32_t batch, uint32_t out_features, uint32_t in_features, GLC_GPU_STREAM_T stream
) {
    if (!d_hs || !d_goff || !d_hlut || !d_cid || !d_scales || !d_x_bf16 || !d_y_bf16 || !d_splitk_buf) return -1;
    if ((in_features & 63u) != 0u) return -1;
    dim3 g1(out_features, GLC_SPLIT_K, batch), b1(GLC_GPU_WARP_SIZE, 1, 1);
    k_glc_uni_bw16_huff_splitk_part1_bf16<<<g1, b1, 0, stream>>>(
        d_hs, slen, d_goff, d_hlut, d_cid, d_scales, delta, d_x_bf16, d_splitk_buf,
        batch, out_features, in_features
    );
    if (rank > 0u && d_lr_u && d_lr_v && d_lr_tmp && lr_scale != 0.0f) {
        dim3 glr(rank, batch, 1), blr(GLC_GPU_WARP_SIZE, 1, 1);
        k_glc_uni_lowrank_vx_bf16<<<glr, blr, 0, stream>>>(
            d_lr_v, d_x_bf16, d_lr_tmp, batch, rank, in_features, lr_scale
        );
    }
    dim3 g2((out_features + 255u) / 256u, batch, 1), b2(256, 1, 1);
    k_glc_uni_bw16_huff_splitk_reduce_epilogue_bf16<<<g2, b2, 0, stream>>>(
        d_splitk_buf, d_lr_u, d_lr_tmp, d_y_bf16, batch, out_features, rank
    );
    return 0;
}

GLC_GPU_EXPORT int glc_uni_gpu_launch_bw16_huff_tiled_bf16_gemm(
    const uint8_t *d_hs, uint32_t slen, const uint32_t *d_goff, const uint16_t *d_hlut,
    const uint8_t *d_cid, const float *d_scales, float delta,
    const uint16_t *d_x_bf16, uint16_t *d_y_bf16,
    uint32_t batch, uint32_t out_features, uint32_t in_features, GLC_GPU_STREAM_T stream
) {
    if (!d_hs || !d_goff || !d_hlut || !d_cid || !d_scales || !d_x_bf16 || !d_y_bf16) return -1;
    if ((in_features & 63u) != 0u) return -1;
    dim3 grid((out_features + 15u) / 16u, (batch + 15u) / 16u, 1), block(256, 1, 1);
    k_glc_uni_bw16_huff_tiled_bf16_gemm<<<grid, block, 0, stream>>>(
        d_hs, slen, d_goff, d_hlut, d_cid, d_scales, delta, d_x_bf16, d_y_bf16,
        batch, out_features, in_features
    );
    return 0;
}

GLC_GPU_EXPORT int glc_uni_gpu_launch_bw16_huff_embed_row_bf16(
    const uint8_t *d_hs, uint32_t slen, const uint32_t *d_goff, const uint16_t *d_hlut,
    const uint8_t *d_cid, const float *d_scales, float delta,
    const uint32_t *d_token_ids, uint32_t n_tokens, uint32_t vocab_size, uint32_t hidden_dim,
    uint16_t *d_out_bf16, GLC_GPU_STREAM_T stream
) {
    if (!d_hs || !d_goff || !d_hlut || !d_cid || !d_scales || !d_token_ids || !d_out_bf16) return -1;
    if ((hidden_dim & 63u) != 0u) return -1;
    uint32_t n_groups64 = hidden_dim >> 6;
    dim3 grid(n_tokens, (n_groups64 + 63u) / 64u, 1), block(64, 1, 1);
    k_glc_uni_bw16_huff_embed_row_bf16<<<grid, block, 0, stream>>>(
        d_hs, slen, d_goff, d_hlut, d_cid, d_scales, delta,
        d_token_ids, n_tokens, vocab_size, hidden_dim, d_out_bf16
    );
    return 0;
}

} /* extern "C" */
