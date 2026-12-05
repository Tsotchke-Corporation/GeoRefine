/*
 * GLC-U (GLC-UNI1) Phase 1 (F3): Zero-PyTorch Native CUDA GDN Conv1D + Recurrence Kernels
 *
 * Pure C++/CUDA port of release/glc_serve/bidec_kernels.cu (b_gdn_conv_kernel + b_gdn_recur_kernel)
 * with zero PyTorch/ATen dependencies. Compile with:
 *   nvcc -O3 --prec-div=true --prec-sqrt=true --fmad=false -arch=sm_86 (or sm_90 / sm_120)
 */
#include "glc_uni_bidec_gdn.cuh"
#include <math.h>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  #define GDN_SHFL_XOR(v, o) __shfl_xor((v), (o), 32)
  #define GDN_FMA(a, b, c)   fmaf((a), (b), (c))
  #define GDN_ADD(a, b)      ((a) + (b))
  #define GDN_SUB(a, b)      ((a) - (b))
  #define GDN_MUL(a, b)      ((a) * (b))
  #define GDN_DIV(a, b)      ((a) / (b))
#else
  #define GDN_SHFL_XOR(v, o) GDN_SHFL_XOR((v), (o))
  #define GDN_FMA(a, b, c)   GDN_FMA((a), (b), (c))
  #define GDN_ADD(a, b)      GDN_ADD((a), (b))
  #define GDN_SUB(a, b)      GDN_SUB((a), (b))
  #define GDN_MUL(a, b)      GDN_MUL((a), (b))
  #define GDN_DIV(a, b)      GDN_DIV((a), (b))
#endif

namespace {

__device__ __forceinline__ float b2f(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }
__device__ __forceinline__ uint16_t f2b(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}
__device__ __forceinline__ float rb(float v) { return b2f(f2b(v)); }

__global__ void k_bidec_gdn_conv_bf16(
    const uint16_t *__restrict__ in, int64_t ldin,
    uint16_t *__restrict__ hist, const uint16_t *__restrict__ cw,
    const int32_t *__restrict__ seq_slot, const int32_t *__restrict__ seq_row0,
    const int32_t *__restrict__ seq_len, const int32_t *__restrict__ n_seq,
    const int32_t *__restrict__ row_pos, uint16_t *__restrict__ out,
    int C, int HN
) {
    const int b = blockIdx.y;
    if (b >= *n_seq) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int r0 = seq_row0[b], M = seq_len[b];
    const int pos = row_pos[r0];
    const int hm = HN - 1;
    uint16_t *hs = hist + (int64_t)seq_slot[b] * HN * C;
    const float w0 = b2f(cw[c * 4 + 0]), w1 = b2f(cw[c * 4 + 1]);
    const float w2 = b2f(cw[c * 4 + 2]), w3 = b2f(cw[c * 4 + 3]);
    for (int t = 0; t < M; ++t) {
        const int p = pos + t;
        const uint16_t xb = in[(int64_t)(r0 + t) * ldin + c];
        hs[(int64_t)(p & hm) * C + c] = xb;
        float acc = 0.f;
        acc = GDN_FMA(w0, b2f(hs[(int64_t)((p - 3) & hm) * C + c]), acc);
        acc = GDN_FMA(w1, b2f(hs[(int64_t)((p - 2) & hm) * C + c]), acc);
        acc = GDN_FMA(w2, b2f(hs[(int64_t)((p - 1) & hm) * C + c]), acc);
        acc = GDN_FMA(w3, b2f(xb), acc);
        acc = GDN_DIV(acc, GDN_ADD(1.0f, expf(-acc)));
        out[(int64_t)(r0 + t) * C + c] = f2b(acc);
    }
}

constexpr int GDN_NT = 512;

__global__ void __launch_bounds__(GDN_NT)
k_bidec_gdn_recur_bf16(
    const uint16_t *__restrict__ conv, const uint16_t *__restrict__ zba,
    int64_t ldz, int z_off, int b_off, int a_off,
    const uint16_t *__restrict__ A_log, const uint16_t *__restrict__ dt_bias,
    const uint16_t *__restrict__ nw, float *__restrict__ state_all, int R,
    const int32_t *__restrict__ seq_slot, const int32_t *__restrict__ seq_row0,
    const int32_t *__restrict__ seq_len, const int32_t *__restrict__ n_seq,
    const int32_t *__restrict__ row_pos, uint16_t *__restrict__ out,
    float eps, int nkh_rep
) {
    constexpr int DK = 128, DV = 128, HK = 16, HV = 48;
    constexpr int CONVD = 2 * HK * DK + HV * DV; /* 10240 */
    const int bq = blockIdx.y;
    if (bq >= *n_seq) return;
    __shared__ float qs[DK], ks[DK], os[DV], scal[4];
    const int h = blockIdx.x, tid = threadIdx.x, j = tid >> 2, part = tid & 3;
    const int kh = h / nkh_rep;
    const int r0 = seq_row0[bq], M = seq_len[bq];
    const int pos = row_pos[r0];
    const int64_t hs = (int64_t)DK * DV;
    float *state = state_all + (int64_t)seq_slot[bq] * R * HV * hs;
    int slot = ((pos - 1) % R + R) % R;
    const float *sin_ = state + ((int64_t)slot * HV + h) * hs;
    float S[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) S[r] = sin_[(int64_t)(part * 32 + r) * DV + j];
    const float scale = rsqrtf((float)DK);
    __syncthreads();
    for (int t = 0; t < M; ++t) {
        const int row = r0 + t;
        const uint16_t *cv = conv + (int64_t)row * CONVD;
        if (tid < DK) qs[tid] = b2f(cv[kh * DK + tid]);
        else if (tid < 2 * DK) ks[tid - DK] = b2f(cv[HK * DK + kh * DK + tid - DK]);
        __syncthreads();
        const int w = tid >> 5, l = tid & 31;
        if (w < 2) {
            const float *src = w == 0 ? qs : ks;
            float s = 0.f;
#pragma unroll
            for (int e = 0; e < 4; ++e) { const float v = src[l * 4 + e]; s = GDN_FMA(v, v, s); }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s = GDN_ADD(s, GDN_SHFL_XOR(s, o));
            if (l == 0) scal[w] = s;
        } else if (w == 2 && l == 0) {
            const float bb = b2f(zba[row * ldz + b_off + h]);
            scal[2] = rb(GDN_DIV(1.0f, GDN_ADD(1.0f, expf(-bb))));
            const float ab = GDN_ADD(b2f(zba[row * ldz + a_off + h]), b2f(dt_bias[h]));
            const float sp = ab > 20.f ? ab : log1pf(expf(ab));
            scal[3] = GDN_MUL(-expf(b2f(A_log[h])), sp);
        }
        __syncthreads();
        if (tid < DK) qs[tid] = GDN_MUL(GDN_DIV(qs[tid], sqrtf(GDN_ADD(scal[0], 1e-6f))), scale);
        else if (tid < 2 * DK) ks[tid - DK] = GDN_DIV(ks[tid - DK], sqrtf(GDN_ADD(scal[1], 1e-6f)));
        __syncthreads();
        const float beta = scal[2], decay = expf(scal[3]);
        float kv = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            S[r] = GDN_MUL(S[r], decay);
            kv = GDN_FMA(S[r], ks[part * 32 + r], kv);
        }
        kv = GDN_ADD(kv, GDN_SHFL_XOR(kv, 1));
        kv = GDN_ADD(kv, GDN_SHFL_XOR(kv, 2));
        const float vj = b2f(cv[2 * HK * DK + h * DV + j]);
        const float dl = GDN_MUL(GDN_SUB(vj, kv), beta);
        float o = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            S[r] = GDN_FMA(ks[part * 32 + r], dl, S[r]);
            o = GDN_FMA(S[r], qs[part * 32 + r], o);
        }
        o = GDN_ADD(o, GDN_SHFL_XOR(o, 1));
        o = GDN_ADD(o, GDN_SHFL_XOR(o, 2));
        if (t >= M - R) {
            slot = ((pos + t) % R + R) % R;
            float *sout = state + ((int64_t)slot * HV + h) * hs;
#pragma unroll
            for (int r = 0; r < 32; ++r) sout[(int64_t)(part * 32 + r) * DV + j] = S[r];
        }
        const float ob = rb(o);
        if (part == 0) os[j] = ob;
        __syncthreads();
        if (w == 0) {
            float s = 0.f;
#pragma unroll
            for (int e = 0; e < 4; ++e) { const float v = os[l * 4 + e]; s = GDN_FMA(v, v, s); }
#pragma unroll
            for (int of = 16; of > 0; of >>= 1) s = GDN_ADD(s, GDN_SHFL_XOR(s, of));
            if (l == 0) scal[0] = s;
        }
        __syncthreads();
        if (part == 0) {
            const float rstd = rsqrtf(GDN_ADD(GDN_DIV(scal[0], (float)DV), eps));
            const float z = b2f(zba[row * ldz + z_off + h * DV + j]);
            const float sg = GDN_DIV(1.0f, GDN_ADD(1.0f, expf(-z)));
            float y = GDN_MUL(GDN_MUL(ob, rstd), b2f(nw[j]));
            y = GDN_MUL(GDN_MUL(y, z), sg);
            out[(int64_t)row * (HV * DV) + h * DV + j] = f2b(y);
        }
        __syncthreads();
    }
}

} /* namespace */

extern "C" {

GLC_BIDEC_EXPORT int glc_uni_gpu_launch_bidec_gdn_conv_bf16(
    const uint16_t *d_in_bf16, int64_t ldin, uint16_t *d_hist_bf16, const uint16_t *d_cw_bf16,
    const int32_t *d_seq_slot, const int32_t *d_seq_row0, const int32_t *d_seq_len,
    const int32_t *d_n_seq, const int32_t *d_row_pos, uint16_t *d_out_bf16,
    int C, int HN, int maxseq, GLC_BIDEC_STREAM_T stream
) {
    if (!d_in_bf16 || !d_hist_bf16 || !d_cw_bf16 || !d_out_bf16 || C <= 0 || HN <= 0 || maxseq <= 0) return -1;
    if ((HN & (HN - 1)) != 0) return -1;
    dim3 grid((C + 255) / 256, maxseq, 1), block(256, 1, 1);
    k_bidec_gdn_conv_bf16<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint16_t *>(d_in_bf16), ldin,
        reinterpret_cast<uint16_t *>(d_hist_bf16),
        reinterpret_cast<const uint16_t *>(d_cw_bf16),
        d_seq_slot, d_seq_row0, d_seq_len, d_n_seq, d_row_pos,
        reinterpret_cast<uint16_t *>(d_out_bf16), C, HN
    );
    return 0;
}

GLC_BIDEC_EXPORT int glc_uni_gpu_launch_bidec_gdn_recur_bf16(
    const uint16_t *d_conv_bf16, const uint16_t *d_zba_bf16, int64_t ldz,
    int z_off, int b_off, int a_off,
    const uint16_t *d_A_log_bf16, const uint16_t *d_dt_bias_bf16, const uint16_t *d_nw_bf16,
    float *d_state_all_f32, int R,
    const int32_t *d_seq_slot, const int32_t *d_seq_row0, const int32_t *d_seq_len,
    const int32_t *d_n_seq, const int32_t *d_row_pos, uint16_t *d_out_bf16,
    float eps, int nkh_rep, int maxseq, GLC_BIDEC_STREAM_T stream
) {
    if (!d_conv_bf16 || !d_zba_bf16 || !d_state_all_f32 || !d_out_bf16 || R <= 0 || nkh_rep <= 0 || maxseq <= 0) return -1;
    dim3 grid(48, maxseq, 1), block(GDN_NT, 1, 1);
    k_bidec_gdn_recur_bf16<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint16_t *>(d_conv_bf16),
        reinterpret_cast<const uint16_t *>(d_zba_bf16),
        ldz, z_off, b_off, a_off,
        reinterpret_cast<const uint16_t *>(d_A_log_bf16),
        reinterpret_cast<const uint16_t *>(d_dt_bias_bf16),
        reinterpret_cast<const uint16_t *>(d_nw_bf16),
        d_state_all_f32, R, d_seq_slot, d_seq_row0, d_seq_len, d_n_seq, d_row_pos,
        reinterpret_cast<uint16_t *>(d_out_bf16), eps, nkh_rep
    );
    return 0;
}

} /* extern "C" */
