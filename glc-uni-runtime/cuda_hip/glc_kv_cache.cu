/*
 * GLC-KV CUDA/HIP: Warp-Parallel Group-32 Mixed-Precision KV Quantizer & Fused GQA Flash-Decode
 *
 * Zero dense BF16 KV materialization in HBM:
 *   - glc_kv_gpu_quantize_bf16: 1 warp (32 lanes) per group-32 block, warp-shuffle amax reduction,
 *     writes packed int4 (16 B) or int2 (8 B) + fp16 scale directly to paged KV cache.
 *   - glc_kv_gpu_flash_decode_gqa_bf16: 1 block per query head, warp-parallel Q*K^T dot over
 *     compressed K4 in registers + online softmax + V4/V2 register accumulation.
 */
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  #include <hip/hip_fp16.h>
  #include <hip/hip_runtime.h>
  #define GLC_KV_STREAM_T hipStream_t
  #define GLC_KV_SHFL_XOR(v, o)  __shfl_xor((v), (o), 32)
  #define GLC_KV_SHFL_DOWN(v, o) __shfl_down((v), (o), 32)
  #define GLC_KV_LAST_ERR()      hipGetLastError()
  #define GLC_KV_SUCCESS         hipSuccess
#else
  #include <cuda_fp16.h>
  #include <cuda_runtime.h>
  #define GLC_KV_STREAM_T cudaStream_t
  #define GLC_KV_SHFL_XOR(v, o)  __shfl_xor_sync(0xFFFFFFFFu, (v), (o))
  #define GLC_KV_SHFL_DOWN(v, o) GLC_KV_SHFL_DOWN((v), (o))
  #define GLC_KV_LAST_ERR()      cudaGetLastError()
  #define GLC_KV_SUCCESS         cudaSuccess
#endif
#include <math.h>
#include <stdint.h>

#include "../glc_kv_cache.h"

namespace {

__device__ __forceinline__ float kv_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ uint16_t kv_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, GLC_KV_SHFL_XOR(v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += GLC_KV_SHFL_XOR(v, offset);
    }
    return v;
}

__global__ void k_glc_kv_quantize_group32_bf16(
    const uint16_t *__restrict__ src,
    uint8_t *__restrict__ dst_packed,
    __half *__restrict__ dst_scales,
    uint32_t n_groups_total,
    uint32_t bits
) {
    const uint32_t g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (g >= n_groups_total) return;

    const float x = kv_bf16_to_f32(src[(size_t)g * 32u + lane]);
    const float amax = warp_reduce_max(fabsf(x));
    const float qmax = (bits == 4u) ? 7.0f : 1.0f;
    const float scale_raw = (amax > 1e-12f) ? (amax / qmax) : 1.0f;
    const __half sh = __float2half(scale_raw);
    if (lane == 0u) dst_scales[g] = sh;

    const float s_eff = __half2float(sh);
    const float inv = (s_eff > 1e-12f) ? (1.0f / s_eff) : 0.0f;

    if (bits == 4u) {
        int q = __float2int_rn(x * inv);
        q = max(-7, min(7, q));
        int q_pair = GLC_KV_SHFL_DOWN(q, 1);
        if ((lane & 1u) == 0u) {
            uint8_t b = (uint8_t)(((q + 8) & 0x0F) | (((q_pair + 8) & 0x0F) << 4));
            dst_packed[(size_t)g * 16u + (lane >> 1)] = b;
        }
    } else {
        int q = __float2int_rn(x * inv);
        q = max(-1, min(1, q));
        int q1 = GLC_KV_SHFL_DOWN(q, 1);
        int q2 = GLC_KV_SHFL_DOWN(q, 2);
        int q3 = GLC_KV_SHFL_DOWN(q, 3);
        if ((lane & 3u) == 0u) {
            uint8_t b = (uint8_t)(
                ((q + 1) & 0x03) |
                (((q1 + 1) & 0x03) << 2) |
                (((q2 + 1) & 0x03) << 4) |
                (((q3 + 1) & 0x03) << 6)
            );
            dst_packed[(size_t)g * 8u + (lane >> 2)] = b;
        }
    }
}

/*
 * Fused GQA M=1 Flash-Decode directly over compressed K4 + V4/V2 cache.
 * Launch: grid=(n_q_heads), block=(head_dim) [head_dim up to 256, multiple of 32].
 * Each thread owns 1 dimension d of the query head and accumulates output in registers.
 */
__global__ void k_glc_kv_flash_decode_gqa_bf16(
    const uint16_t *__restrict__ q_bf16,
    const uint8_t *__restrict__ k_packed,
    const __half *__restrict__ k_scales,
    const uint8_t *__restrict__ v_packed,
    const __half *__restrict__ v_scales,
    uint16_t *__restrict__ out_bf16,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t v_bits,
    float sm_scale
) {
    const uint32_t qh = blockIdx.x;
    const uint32_t d = threadIdx.x;
    if (qh >= n_q_heads || d >= head_dim) return;

    const uint32_t gqa_ratio = n_q_heads / n_kv_heads;
    const uint32_t kvh = qh / gqa_ratio;
    const uint32_t n_groups = head_dim >> 5;
    const uint32_t grp = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t warp_id = grp;
    const size_t k_vec_bytes = (size_t)(head_dim >> 1);
    const size_t v_vec_bytes = (v_bits == 4u) ? (size_t)(head_dim >> 1) : (size_t)(head_dim >> 2);

    const float q_val = kv_bf16_to_f32(q_bf16[(size_t)qh * head_dim + d]);
    float acc = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    __shared__ float s_warp_dots[8]; /* supports head_dim up to 256 (8 warps) */

    for (uint32_t t = 0; t < seq_len; ++t) {
        const size_t slot = (size_t)t * n_kv_heads + kvh;
        const uint8_t *kp = k_packed + slot * k_vec_bytes;
        const float ks = __half2float(k_scales[slot * n_groups + grp]);
        const uint8_t kb = kp[(size_t)grp * 16u + (lane >> 1)];
        const int kq = (int)((lane & 1u) ? ((kb >> 4) & 0x0Fu) : (kb & 0x0Fu)) - 8;
        const float prod = q_val * ((float)kq * ks);

        const float wdot = warp_reduce_sum(prod);
        if (lane == 0u) s_warp_dots[warp_id] = wdot;
        __syncthreads();

        float dot = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < 8u; ++w) {
            if (w < n_groups) dot += s_warp_dots[w];
        }
        const float score = dot * sm_scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = __expf(m_max - m_new);
        const float beta = __expf(score - m_new);
        l_sum = l_sum * alpha + beta;

        const uint8_t *vp = v_packed + slot * v_vec_bytes;
        const float vs = __half2float(v_scales[slot * n_groups + grp]);
        int vq = 0;
        if (v_bits == 4u) {
            const uint8_t vb = vp[(size_t)grp * 16u + (lane >> 1)];
            vq = (int)((lane & 1u) ? ((vb >> 4) & 0x0Fu) : (vb & 0x0Fu)) - 8;
        } else {
            const uint8_t vb = vp[(size_t)grp * 8u + (lane >> 2)];
            vq = (int)((vb >> (2u * (lane & 3u))) & 0x03u) - 1;
        }
        acc = acc * alpha + ((float)vq * vs) * beta;
        m_max = m_new;
        __syncthreads();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out_bf16[(size_t)qh * head_dim + d] = kv_f32_to_bf16(acc * inv_l);
}

}  // namespace

extern "C" {

GLC_UNI_API int glc_kv_gpu_quantize_bf16(
    const void *d_src_bf16,
    void *d_dst_packed,
    void *d_dst_scales_f16,
    uint32_t n_vecs,
    uint32_t head_dim,
    uint32_t bits,
    void *stream
) {
    if (!d_src_bf16 || !d_dst_packed || !d_dst_scales_f16) return GLC_UNI_ERR_INVALID_ARG;
    if (head_dim == 0u || (head_dim % GLC_KV_GROUP_SIZE) != 0u) return GLC_UNI_ERR_INVALID_ARG;
    if (bits != 4u && bits != 2u) return GLC_UNI_ERR_INVALID_ARG;
    if (n_vecs == 0u) return GLC_UNI_OK;

    const uint32_t n_groups_total = n_vecs * (head_dim / GLC_KV_GROUP_SIZE);
    const uint32_t warps_per_block = 4u;
    const uint32_t blocks = (n_groups_total + warps_per_block - 1u) / warps_per_block;
    k_glc_kv_quantize_group32_bf16<<<blocks, warps_per_block * 32u, 0, (GLC_KV_STREAM_T)stream>>>(
        static_cast<const uint16_t *>(d_src_bf16),
        static_cast<uint8_t *>(d_dst_packed),
        static_cast<__half *>(d_dst_scales_f16),
        n_groups_total,
        bits
    );
    return (GLC_KV_LAST_ERR() == GLC_KV_SUCCESS) ? GLC_UNI_OK : GLC_UNI_ERR_INTERNAL;
}

GLC_UNI_API int glc_kv_gpu_flash_decode_gqa_bf16(
    const void *d_q_bf16,
    const void *d_k_packed,
    const void *d_k_scales_f16,
    const void *d_v_packed,
    const void *d_v_scales_f16,
    void *d_out_bf16,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t v_bits,
    float sm_scale,
    void *stream
) {
    if (!d_q_bf16 || !d_k_packed || !d_k_scales_f16 || !d_v_packed || !d_v_scales_f16 || !d_out_bf16) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    if (n_q_heads == 0u || n_kv_heads == 0u || (n_q_heads % n_kv_heads) != 0u || seq_len == 0u) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    if (head_dim == 0u || head_dim > 256u || (head_dim % GLC_KV_GROUP_SIZE) != 0u) {
        return GLC_UNI_ERR_INVALID_ARG;
    }
    if (v_bits != 4u && v_bits != 2u) return GLC_UNI_ERR_INVALID_ARG;

    k_glc_kv_flash_decode_gqa_bf16<<<n_q_heads, head_dim, 0, (GLC_KV_STREAM_T)stream>>>(
        static_cast<const uint16_t *>(d_q_bf16),
        static_cast<const uint8_t *>(d_k_packed),
        static_cast<const __half *>(d_k_scales_f16),
        static_cast<const uint8_t *>(d_v_packed),
        static_cast<const __half *>(d_v_scales_f16),
        static_cast<uint16_t *>(d_out_bf16),
        n_q_heads,
        n_kv_heads,
        seq_len,
        head_dim,
        v_bits,
        sm_scale
    );
    return (GLC_KV_LAST_ERR() == GLC_KV_SUCCESS) ? GLC_UNI_OK : GLC_UNI_ERR_INTERNAL;
}

}  // extern "C"
