/* Device-resident mixed ternary v1, for host-validated immutable planes.
 * CUDA path: 1 warp (32 lanes) per output row (4 rows per 128-thread CTA),
 * float4 coalesced input loads, 32-byte per-warp shared-memory group staging,
 * and zero-division constant-cache LUTs for modes 0, 1, and 2.
 * All modes share the exact CPU bit grammar in glc_mixed128_word.h. */
#include "../glc_mixed128_word.h"
#include "glc_uni_kernels.cuh"
#include <stddef.h>

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
/* Fast exact base-3 decode of one byte (0..242) -> 5 signed trits without div.
 * Uses exact reciprocal multiply: floor(b / 3) = (b * 171) >> 9 for b < 256. */
static __device__ __forceinline__ void decode_m2_byte(unsigned b, int8_t out[5]) {
  unsigned q0 = (b * 171u) >> 9;
  out[0] = (int8_t)((int)(b - q0 * 3u) - 1);
  unsigned q1 = (q0 * 171u) >> 9;
  out[1] = (int8_t)((int)(q0 - q1 * 3u) - 1);
  unsigned q2 = (q1 * 171u) >> 9;
  out[2] = (int8_t)((int)(q1 - q2 * 3u) - 1);
  unsigned q3 = (q2 * 171u) >> 9;
  out[3] = (int8_t)((int)(q2 - q3 * 3u) - 1);
  unsigned q4 = (q3 * 171u) >> 9;
  out[4] = (int8_t)((int)(q3 - q4 * 3u) - 1);
}

static __device__ __forceinline__ float
dot_group_warp(const uint8_t * __restrict__ sbuf, unsigned mode, unsigned lane,
               float scale, const float4 x4) {
  float d;
  if (mode == 1u) {
    /* Pure register ALU decode (zero constant-memory serialization across lanes). */
    unsigned bit = lane * 5u;
    unsigned bi = bit >> 3;
    unsigned sh = bit & 7u;
    unsigned word = (((unsigned)sbuf[bi] | ((unsigned)sbuf[bi + 1u] << 8)) >> sh) & 31u;
    unsigned zero = word >> 3;
    float s0 = (word & 1u) ? 1.0f : -1.0f;
    float s1 = (word & 2u) ? 1.0f : -1.0f;
    float s2 = (word & 4u) ? 1.0f : -1.0f;
    float w0 = (zero == 0u) ? 0.0f : s0;
    float w1 = (zero == 1u) ? 0.0f : ((zero == 0u) ? s0 : s1);
    float w2 = (zero == 2u) ? 0.0f : ((zero <= 1u) ? s1 : s2);
    float w3 = (zero == 3u) ? 0.0f : s2;
    d = fmaf(w0, x4.x, fmaf(w1, x4.y, fmaf(w2, x4.z, w3 * x4.w)));
  } else if (mode == 2u) {
    unsigned k0 = lane * 4u;
    unsigned b0 = (k0 * 205u) >> 10; /* exact floor(k0 / 5) for k0 < 128 */
    unsigned r0 = k0 - b0 * 5u;
    int8_t t0[5];
    decode_m2_byte(sbuf[b0], t0);
    if (r0 <= 1u) {
      d = fmaf((float)t0[r0], x4.x,
          fmaf((float)t0[r0 + 1u], x4.y,
          fmaf((float)t0[r0 + 2u], x4.z, (float)t0[r0 + 3u] * x4.w)));
    } else {
      int8_t t1[5];
      decode_m2_byte(sbuf[b0 + 1u], t1);
      float w0 = (float)t0[r0];
      float w1 = (float)((r0 + 1u < 5u) ? t0[r0 + 1u] : t1[r0 - 4u]);
      float w2 = (float)((r0 + 2u < 5u) ? t0[r0 + 2u] : t1[r0 - 3u]);
      float w3 = (float)((r0 + 3u < 5u) ? t0[r0 + 3u] : t1[r0 - 2u]);
      d = fmaf(w0, x4.x, fmaf(w1, x4.y, fmaf(w2, x4.z, w3 * x4.w)));
    }
  } else {
    unsigned blk = lane >> 2;
    unsigned sub = lane & 3u;
    unsigned bit = blk * 19u;
    unsigned bi = bit >> 3;
    unsigned sh = bit & 7u;
    unsigned raw = (unsigned)sbuf[bi] |
                   ((unsigned)sbuf[bi + 1u] << 8) |
                   ((unsigned)sbuf[bi + 2u] << 16) |
                   ((unsigned)sbuf[bi + 3u] << 24);
    unsigned rank = (raw >> sh) & 0x7FFFFu;
    #pragma unroll
    for (unsigned s = 0; s < 3u; ++s) {
      if (s < sub)
        rank = (unsigned)(((uint64_t)rank * 699051ULL) >> 24);
    }
    unsigned q = (unsigned)(((uint64_t)rank * 699051ULL) >> 24);
    unsigned id = rank - q * 24u;
    unsigned sup = id >> 2;
    unsigned first = (sup < 3u) ? 0u : ((sup < 5u) ? 1u : 2u);
    unsigned second = (sup < 3u) ? (sup + 1u) : ((sup < 5u) ? (sup - 1u) : 3u);
    float s0 = (id & 1u) ? 1.0f : -1.0f;
    float s1 = (id & 2u) ? 1.0f : -1.0f;
    float w0 = (first == 0u) ? s0 : 0.0f;
    float w1 = (first == 1u) ? s0 : ((second == 1u) ? s1 : 0.0f);
    float w2 = (first == 2u) ? s0 : ((second == 2u) ? s1 : 0.0f);
    float w3 = (second == 3u) ? s1 : 0.0f;
    d = fmaf(w0, x4.x, fmaf(w1, x4.y, fmaf(w2, x4.z, w3 * x4.w)));
  }
  return scale * d;
}
#endif

static __device__ const uint8_t *
group_ptr(const uint8_t *data, const uint8_t *modes, const uint32_t *offsets,
          unsigned row, unsigned group, unsigned per_row, unsigned layout,
          unsigned &mode) {
  uint64_t n = (uint64_t)row * per_row + group;
  if (layout == 2) {
    mode = 2;
    return data + n * 28;
  }
  uint64_t tile = layout == 0 ? n / 64 : (uint64_t)(row / 64) * per_row + group;
  unsigned local = layout == 0 ? n % 64 : row % 64;
  mode = modes[tile];
  return data + offsets[tile] + local * (glc_m128_code_bytes(mode) + 2);
}

// The runtime registers these string identities. C linkage keeps them stable
// when host and device toolchains name 64-bit integer typedefs differently.
extern "C" __global__ void
glc_mixed128_linear_kernel(const uint8_t * __restrict__ data,
                           const uint8_t * __restrict__ modes,
                           const uint32_t * __restrict__ offsets, unsigned rows,
                           unsigned cols, unsigned layout,
                           const float * __restrict__ x, size_t batch,
                           float * __restrict__ out) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  __shared__ float sums[128];
  unsigned k = threadIdx.x;
  for (uint64_t pos = blockIdx.x; pos < (uint64_t)rows * batch;
       pos += gridDim.x) {
    unsigned row = (unsigned)(pos % rows);
    const float *input = x + (pos / rows) * cols;
    float acc = 0.0f;
    for (unsigned g = 0; g < cols / 128u; ++g) {
      unsigned mode;
      const uint8_t *v =
          group_ptr(data, modes, offsets, row, g, cols / 128u, layout, mode);
      float scale = glc_m128_scale(v + glc_m128_code_bytes(mode));
      acc += (scale * glc_m128_trit(v, mode, k)) * input[g * 128u + k];
    }
    sums[k] = acc;
    __syncthreads();
    for (unsigned stride = 64u; stride; stride >>= 1) {
      if (k < stride)
        sums[k] += sums[k + stride];
      __syncthreads();
    }
    if (k == 0u)
      out[pos] = sums[0];
    __syncthreads();
  }
#else
  /* 4 warps per CTA (128 threads); each warp computes 1 independent output row. */
  __shared__ uint8_t s_grp[4][32];
  unsigned tid = threadIdx.x;
  unsigned warp = tid >> 5;
  unsigned lane = tid & 31u;
  uint8_t *sbuf = s_grp[warp];
  unsigned per_row = cols >> 7;
  uint64_t total_jobs = (uint64_t)rows * batch;
  uint64_t start_job = (uint64_t)blockIdx.x * 4ULL + warp;
  uint64_t job_stride = (uint64_t)gridDim.x * 4ULL;

  for (uint64_t pos = start_job; pos < total_jobs; pos += job_stride) {
    unsigned row = (unsigned)(pos % rows);
    const float4 *input4 =
        reinterpret_cast<const float4 *>(x + (pos / rows) * cols);
    float acc = 0.0f;

    if (layout == 2u) {
      const uint8_t *row_ptr = data + ((uint64_t)row * per_row) * 28ULL;
      for (unsigned g = 0; g < per_row; ++g) {
        const uint8_t *v = row_ptr + (uint64_t)g * 28ULL;
        if (lane < 28u)
          sbuf[lane] = __ldg(v + lane);
        __syncwarp();
        float scale = (lane == 0u) ? glc_m128_scale(sbuf + 26u) : 0.0f;
        scale = __shfl_sync(0xffffffffu, scale, 0);
        float4 x4 = __ldg(input4 + g * 32u + lane);
        acc += dot_group_warp(sbuf, 2u, lane, scale, x4);
      }
    } else if (layout == 1u) {
      uint64_t tile_base = (uint64_t)(row >> 6) * per_row;
      unsigned local = row & 63u;
      for (unsigned g = 0; g < per_row; ++g) {
        uint64_t tile = tile_base + g;
        unsigned mode = __ldg(modes + tile);
        unsigned cb = glc_m128_code_bytes(mode);
        unsigned stride = cb + 2u;
        const uint8_t *v = data + __ldg(offsets + tile) + (uint64_t)local * stride;
        if (lane < stride)
          sbuf[lane] = __ldg(v + lane);
        __syncwarp();
        float scale = (lane == 0u) ? glc_m128_scale(sbuf + cb) : 0.0f;
        scale = __shfl_sync(0xffffffffu, scale, 0);
        float4 x4 = __ldg(input4 + g * 32u + lane);
        acc += dot_group_warp(sbuf, mode, lane, scale, x4);
      }
    } else {
      uint64_t n_base = (uint64_t)row * per_row;
      unsigned g = 0;
      while (g < per_row) {
        uint64_t n = n_base + g;
        uint64_t tile = n >> 6;
        unsigned local = (unsigned)(n & 63ULL);
        unsigned mode = __ldg(modes + tile);
        unsigned cb = glc_m128_code_bytes(mode);
        unsigned stride = cb + 2u;
        const uint8_t *base =
            data + __ldg(offsets + tile) + (uint64_t)local * stride;
        unsigned run = 64u - local;
        if (run > per_row - g)
          run = per_row - g;
        for (unsigned r = 0; r < run; ++r) {
          const uint8_t *v = base + (uint64_t)r * stride;
          if (lane < stride)
            sbuf[lane] = __ldg(v + lane);
          __syncwarp();
          float scale = (lane == 0u) ? glc_m128_scale(sbuf + cb) : 0.0f;
          scale = __shfl_sync(0xffffffffu, scale, 0);
          float4 x4 = __ldg(input4 + (g + r) * 32u + lane);
          acc += dot_group_warp(sbuf, mode, lane, scale, x4);
        }
        g += run;
      }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      acc += __shfl_down_sync(0xffffffffu, acc, offset);
    if (lane == 0u)
      out[pos] = acc;
  }
#endif
}

extern "C" __global__ void
glc_mixed128_embedding_kernel(const uint8_t *data, const uint8_t *modes,
                              const uint32_t *offsets, unsigned rows,
                              unsigned cols, unsigned layout,
                              const int64_t *ids, size_t count, float *out) {
  unsigned k = threadIdx.x;
  unsigned groups = cols / 128u;
  for (uint64_t n = blockIdx.x; n < (uint64_t)groups * count; n += gridDim.x) {
    int64_t row = ids[n / groups];
    if (row < 0 || (uint64_t)row >= rows)
      continue; /* caller checks IDs before launch */
    unsigned mode;
    const uint8_t *v = group_ptr(data, modes, offsets, (unsigned)row,
                                 n % groups, groups, layout, mode);
    out[n * 128u + k] = glc_m128_trit(v, mode, k) *
                        glc_m128_scale(v + glc_m128_code_bytes(mode));
  }
}

extern "C" GLC_GPU_EXPORT int
glc_mixed128_gpu(const uint8_t *data, const uint8_t *modes,
                 const uint32_t *offsets, uint32_t rows, uint32_t cols,
                 unsigned layout, const void *input, size_t count, float *out,
                 int embedding, GLC_GPU_STREAM_T stream) {
  if (!rows || !cols || cols % 128u || layout > 2u ||
      (layout != 2u && (!modes || !offsets)) ||
      (layout == 0u && ((uint64_t)rows * (cols / 128u)) % 64u) ||
      (layout == 1u && rows % 64u) || (embedding != 0 && embedding != 1))
    return -1;
  if (!count)
    return 0;
  if (!input || !out || !data || count > SIZE_MAX / sizeof(float) / rows ||
      count > SIZE_MAX / sizeof(float) / cols)
    return -1;
  uint64_t jobs = (uint64_t)count * (embedding ? (uint64_t)(cols / 128u) : (uint64_t)rows);
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  unsigned blocks = jobs > 65535ULL ? 65535u : (unsigned)jobs;
#else
  uint64_t grid_jobs = embedding ? jobs : ((jobs + 3ULL) >> 2);
  unsigned blocks = grid_jobs > 65535ULL ? 65535u : (unsigned)grid_jobs;
#endif
  void *arguments[] = {&data,   &modes, &offsets, &rows, &cols,
                       &layout, &input, &count,   &out};
  const void *kernel = embedding ? (const void *)glc_mixed128_embedding_kernel
                                 : (const void *)glc_mixed128_linear_kernel;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return (int)hipLaunchKernel(kernel, dim3(blocks), dim3(128), arguments, 0,
                              stream);
#else
  return (int)cudaLaunchKernel(kernel, dim3(blocks), dim3(128), arguments, 0,
                               stream);
#endif
}

static __device__ __forceinline__ uint16_t f32_to_bf16_rn(float v) {
  uint32_t u = __float_as_uint(v);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return (uint16_t)(u >> 16);
}

extern "C" __global__ void
glc_mixed128_dequant_bf16_kernel(const uint8_t * __restrict__ data,
                                 const uint8_t * __restrict__ modes,
                                 const uint32_t * __restrict__ offsets,
                                 unsigned rows, unsigned cols, unsigned layout,
                                 uint16_t * __restrict__ out_bf16) {
  unsigned k = threadIdx.x;
  unsigned per_row = cols >> 7;
  uint64_t total_groups = (uint64_t)rows * per_row;
  for (uint64_t idx = blockIdx.x; idx < total_groups; idx += gridDim.x) {
    unsigned row = (unsigned)(idx / per_row);
    unsigned g = (unsigned)(idx - (uint64_t)row * per_row);
    unsigned mode;
    const uint8_t *v =
        group_ptr(data, modes, offsets, row, g, per_row, layout, mode);
    float scale = glc_m128_scale(v + glc_m128_code_bytes(mode));
    float val = scale * (float)glc_m128_trit(v, mode, k);
    out_bf16[idx * 128ULL + k] = f32_to_bf16_rn(val);
  }
}

extern "C" GLC_GPU_EXPORT int
glc_mixed128_gpu_dequant_bf16(const uint8_t *data, const uint8_t *modes,
                              const uint32_t *offsets, uint32_t rows,
                              uint32_t cols, unsigned layout,
                              uint16_t *out_bf16, GLC_GPU_STREAM_T stream) {
  if (!rows || !cols || cols % 128u || layout > 2u || !data || !out_bf16 ||
      (layout != 2u && (!modes || !offsets)) ||
      (layout == 0u && ((uint64_t)rows * (cols / 128u)) % 64u) ||
      (layout == 1u && rows % 64u))
    return -1;
  uint64_t groups = (uint64_t)rows * (uint64_t)(cols >> 7);
  unsigned blocks = groups > 65535ULL ? 65535u : (unsigned)groups;
  void *arguments[] = {&data, &modes, &offsets, &rows, &cols, &layout, &out_bf16};
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return (int)hipLaunchKernel((const void *)glc_mixed128_dequant_bf16_kernel,
                              dim3(blocks), dim3(128), arguments, 0, stream);
#else
  return (int)cudaLaunchKernel((const void *)glc_mixed128_dequant_bf16_kernel,
                               dim3(blocks), dim3(128), arguments, 0, stream);
#endif
}

static __device__ __forceinline__ float4 bf16x4_to_float4(uint2 v) {
  float4 out;
  out.x = __uint_as_float((v.x & 0xFFFFu) << 16);
  out.y = __uint_as_float(v.x & 0xFFFF0000u);
  out.z = __uint_as_float((v.y & 0xFFFFu) << 16);
  out.w = __uint_as_float(v.y & 0xFFFF0000u);
  return out;
}

extern "C" __global__ void
glc_mixed128_linear_bf16_kernel(const uint8_t * __restrict__ data,
                                const uint8_t * __restrict__ modes,
                                const uint32_t * __restrict__ offsets,
                                unsigned rows, unsigned cols, unsigned layout,
                                const uint16_t * __restrict__ x_bf16,
                                size_t batch, uint16_t * __restrict__ out_bf16) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  unsigned k = threadIdx.x;
  unsigned per_row = cols >> 7;
  uint64_t total_jobs = (uint64_t)rows * batch;
  __shared__ float partial[128];
  for (uint64_t pos = blockIdx.x; pos < total_jobs; pos += gridDim.x) {
    unsigned row = (unsigned)(pos % rows);
    const uint16_t *input = x_bf16 + (pos / rows) * cols;
    float acc = 0.0f;
    for (unsigned g = 0; g < per_row; ++g) {
      unsigned mode;
      const uint8_t *v =
          group_ptr(data, modes, offsets, row, g, per_row, layout, mode);
      float scale = glc_m128_scale(v + glc_m128_code_bytes(mode));
      float xv = __uint_as_float(((uint32_t)input[g * 128u + k]) << 16);
      acc += glc_m128_trit(v, mode, k) * scale * xv;
    }
    partial[k] = acc;
    __syncthreads();
    for (unsigned step = 64u; step > 0u; step >>= 1) {
      if (k < step)
        partial[k] += partial[k + step];
      __syncthreads();
    }
    if (k == 0u)
      out_bf16[pos] = f32_to_bf16_rn(partial[0]);
    __syncthreads();
  }
#else
  /* 8 warps / CTA (256 threads) = 8 output rows per block, direct BF16 I/O */
  unsigned warp = threadIdx.x >> 5;
  unsigned lane = threadIdx.x & 31u;
  unsigned per_row = cols >> 7;
  __shared__ uint8_t s_group[8][32];
  uint8_t *sbuf = s_group[warp];

  uint64_t total_jobs = (uint64_t)rows * batch;
  uint64_t start_job = (uint64_t)blockIdx.x * 8ULL + warp;
  uint64_t job_stride = (uint64_t)gridDim.x * 8ULL;

  for (uint64_t pos = start_job; pos < total_jobs; pos += job_stride) {
    unsigned row = (unsigned)(pos % rows);
    const uint2 *input_bf16x4 =
        reinterpret_cast<const uint2 *>(x_bf16 + (pos / rows) * cols);
    float acc = 0.0f;

    if (layout == 2u) {
      const uint8_t *row_ptr = data + ((uint64_t)row * per_row) * 28ULL;
      for (unsigned g = 0; g < per_row; ++g) {
        const uint8_t *v = row_ptr + (uint64_t)g * 28ULL;
        if (lane < 28u)
          sbuf[lane] = __ldg(v + lane);
        __syncwarp();
        float scale = (lane == 0u) ? glc_m128_scale(sbuf + 26u) : 0.0f;
        scale = __shfl_sync(0xffffffffu, scale, 0);
        float4 x4 = bf16x4_to_float4(__ldg(input_bf16x4 + g * 32u + lane));
        acc += dot_group_warp(sbuf, 2u, lane, scale, x4);
      }
    } else if (layout == 1u) {
      uint64_t tile_base = (uint64_t)(row >> 6) * per_row;
      unsigned local = row & 63u;
      for (unsigned g = 0; g < per_row; ++g) {
        uint64_t tile = tile_base + g;
        unsigned mode = __ldg(modes + tile);
        unsigned cb = glc_m128_code_bytes(mode);
        unsigned stride = cb + 2u;
        const uint8_t *v =
            data + __ldg(offsets + tile) + (uint64_t)local * stride;
        if (lane < stride)
          sbuf[lane] = __ldg(v + lane);
        __syncwarp();
        float scale = (lane == 0u) ? glc_m128_scale(sbuf + cb) : 0.0f;
        scale = __shfl_sync(0xffffffffu, scale, 0);
        float4 x4 = bf16x4_to_float4(__ldg(input_bf16x4 + g * 32u + lane));
        acc += dot_group_warp(sbuf, mode, lane, scale, x4);
      }
    } else {
      uint64_t n_base = (uint64_t)row * per_row;
      unsigned g = 0;
      while (g < per_row) {
        uint64_t n = n_base + g;
        uint64_t tile = n >> 6;
        unsigned local = (unsigned)(n & 63ULL);
        unsigned mode = __ldg(modes + tile);
        unsigned cb = glc_m128_code_bytes(mode);
        unsigned stride = cb + 2u;
        const uint8_t *base =
            data + __ldg(offsets + tile) + (uint64_t)local * stride;
        unsigned run = 64u - local;
        if (run > per_row - g)
          run = per_row - g;
        for (unsigned r = 0; r < run; ++r) {
          const uint8_t *v = base + (uint64_t)r * stride;
          if (lane < stride)
            sbuf[lane] = __ldg(v + lane);
          __syncwarp();
          float scale = (lane == 0u) ? glc_m128_scale(sbuf + cb) : 0.0f;
          scale = __shfl_sync(0xffffffffu, scale, 0);
          float4 x4 =
              bf16x4_to_float4(__ldg(input_bf16x4 + (g + r) * 32u + lane));
          acc += dot_group_warp(sbuf, mode, lane, scale, x4);
        }
        g += run;
      }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      acc += __shfl_down_sync(0xffffffffu, acc, offset);
    if (lane == 0u)
      out_bf16[pos] = f32_to_bf16_rn(acc);
  }
#endif
}

extern "C" GLC_GPU_EXPORT int
glc_mixed128_gpu_linear_bf16(const uint8_t *data, const uint8_t *modes,
                             const uint32_t *offsets, uint32_t rows,
                             uint32_t cols, unsigned layout,
                             const uint16_t *x_bf16, size_t count,
                             uint16_t *out_bf16, GLC_GPU_STREAM_T stream) {
  if (!rows || !cols || cols % 128u || layout > 2u ||
      (layout != 2u && (!modes || !offsets)) ||
      (layout == 0u && ((uint64_t)rows * (cols / 128u)) % 64u) ||
      (layout == 1u && rows % 64u))
    return -1;
  if (!count)
    return 0;
  if (!x_bf16 || !out_bf16 || !data ||
      count > SIZE_MAX / sizeof(uint16_t) / rows ||
      count > SIZE_MAX / sizeof(uint16_t) / cols)
    return -1;
  uint64_t jobs = (uint64_t)count * (uint64_t)rows;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  unsigned blocks = jobs > 65535ULL ? 65535u : (unsigned)jobs;
  unsigned threads = 128u;
#else
  uint64_t grid_jobs = (jobs + 7ULL) >> 3;
  unsigned blocks = grid_jobs > 65535ULL ? 65535u : (unsigned)grid_jobs;
  unsigned threads = 256u;
#endif
  void *arguments[] = {&data,   &modes, &offsets, &rows,    &cols,
                       &layout, &x_bf16, &count,  &out_bf16};
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return (int)hipLaunchKernel((const void *)glc_mixed128_linear_bf16_kernel,
                              dim3(blocks), dim3(threads), arguments, 0,
                              stream);
#else
  return (int)cudaLaunchKernel((const void *)glc_mixed128_linear_bf16_kernel,
                               dim3(blocks), dim3(threads), arguments, 0,
                               stream);
#endif
}

/*
 * Fused SwiGLU dual-projection BF16 decode kernel:
 *   out[row] = silu(dot(W_gate[row], x)) * dot(W_up[row], x)
 * Reads x_bf16 once per group, fuses SiLU + Hadamard product in registers,
 * and replaces 3 kernel launches (gate_proj, up_proj, silu*up) with 1.
 */
extern "C" __global__ void
glc_mixed128_swiglu_bf16_kernel(
    const uint8_t * __restrict__ gate_data,
    const uint8_t * __restrict__ gate_modes,
    const uint32_t * __restrict__ gate_offsets,
    unsigned gate_layout,
    const uint8_t * __restrict__ up_data,
    const uint8_t * __restrict__ up_modes,
    const uint32_t * __restrict__ up_offsets,
    unsigned up_layout,
    unsigned rows, unsigned cols,
    const uint16_t * __restrict__ x_bf16,
    size_t batch, uint16_t * __restrict__ out_bf16) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  unsigned k = threadIdx.x;
  unsigned per_row = cols >> 7;
  uint64_t total_jobs = (uint64_t)rows * batch;
  __shared__ float p_gate[128];
  __shared__ float p_up[128];
  for (uint64_t pos = blockIdx.x; pos < total_jobs; pos += gridDim.x) {
    unsigned row = (unsigned)(pos % rows);
    const uint16_t *input = x_bf16 + (pos / rows) * cols;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (unsigned g = 0; g < per_row; ++g) {
      unsigned mg, mu;
      const uint8_t *vg = group_ptr(gate_data, gate_modes, gate_offsets, row, g, per_row, gate_layout, mg);
      const uint8_t *vu = group_ptr(up_data, up_modes, up_offsets, row, g, per_row, up_layout, mu);
      float sg = glc_m128_scale(vg + glc_m128_code_bytes(mg));
      float su = glc_m128_scale(vu + glc_m128_code_bytes(mu));
      float xv = __uint_as_float(((uint32_t)input[g * 128u + k]) << 16);
      acc_g += glc_m128_trit(vg, mg, k) * sg * xv;
      acc_u += glc_m128_trit(vu, mu, k) * su * xv;
    }
    p_gate[k] = acc_g;
    p_up[k] = acc_u;
    __syncthreads();
    for (unsigned step = 64u; step > 0u; step >>= 1) {
      if (k < step) {
        p_gate[k] += p_gate[k + step];
        p_up[k] += p_up[k + step];
      }
      __syncthreads();
    }
    if (k == 0u) {
      float gv = p_gate[0];
      float sv = gv / (1.0f + expf(-gv));
      out_bf16[pos] = f32_to_bf16_rn(sv * p_up[0]);
    }
    __syncthreads();
  }
#else
  /* 8 warps / CTA (256 threads) = 8 output rows per block */
  unsigned warp = threadIdx.x >> 5;
  unsigned lane = threadIdx.x & 31u;
  unsigned per_row = cols >> 7;
  __shared__ uint8_t s_gate[8][32];
  __shared__ uint8_t s_up[8][32];
  uint8_t *sg_buf = s_gate[warp];
  uint8_t *su_buf = s_up[warp];

  uint64_t total_jobs = (uint64_t)rows * batch;
  uint64_t start_job = (uint64_t)blockIdx.x * 8ULL + warp;
  uint64_t job_stride = (uint64_t)gridDim.x * 8ULL;

  for (uint64_t pos = start_job; pos < total_jobs; pos += job_stride) {
    unsigned row = (unsigned)(pos % rows);
    const uint2 *input_bf16x4 =
        reinterpret_cast<const uint2 *>(x_bf16 + (pos / rows) * cols);
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (unsigned g = 0; g < per_row; ++g) {
      unsigned mg, mu;
      const uint8_t *vg = group_ptr(gate_data, gate_modes, gate_offsets, row, g, per_row, gate_layout, mg);
      const uint8_t *vu = group_ptr(up_data, up_modes, up_offsets, row, g, per_row, up_layout, mu);
      unsigned cbg = glc_m128_code_bytes(mg);
      unsigned cbu = glc_m128_code_bytes(mu);
      if (lane < cbg + 2u)
        sg_buf[lane] = __ldg(vg + lane);
      if (lane < cbu + 2u)
        su_buf[lane] = __ldg(vu + lane);
      __syncwarp();
      float scg = (lane == 0u) ? glc_m128_scale(sg_buf + cbg) : 0.0f;
      float scu = (lane == 0u) ? glc_m128_scale(su_buf + cbu) : 0.0f;
      scg = __shfl_sync(0xffffffffu, scg, 0);
      scu = __shfl_sync(0xffffffffu, scu, 0);
      float4 x4 = bf16x4_to_float4(__ldg(input_bf16x4 + g * 32u + lane));
      acc_g += dot_group_warp(sg_buf, mg, lane, scg, x4);
      acc_u += dot_group_warp(su_buf, mu, lane, scu, x4);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc_g += __shfl_down_sync(0xffffffffu, acc_g, offset);
      acc_u += __shfl_down_sync(0xffffffffu, acc_u, offset);
    }
    if (lane == 0u) {
      float sv = acc_g / (1.0f + expf(-acc_g));
      out_bf16[pos] = f32_to_bf16_rn(sv * acc_u);
    }
  }
#endif
}

extern "C" GLC_GPU_EXPORT int
glc_mixed128_gpu_swiglu_bf16(
    const uint8_t *gate_data, const uint8_t *gate_modes,
    const uint32_t *gate_offsets, unsigned gate_layout,
    const uint8_t *up_data, const uint8_t *up_modes,
    const uint32_t *up_offsets, unsigned up_layout,
    uint32_t rows, uint32_t cols,
    const uint16_t *x_bf16, size_t count,
    uint16_t *out_bf16, GLC_GPU_STREAM_T stream) {
  if (!rows || !cols || cols % 128u || gate_layout > 2u || up_layout > 2u ||
      (gate_layout != 2u && (!gate_modes || !gate_offsets)) ||
      (up_layout != 2u && (!up_modes || !up_offsets)))
    return -1;
  if (!count)
    return 0;
  if (!x_bf16 || !out_bf16 || !gate_data || !up_data ||
      count > SIZE_MAX / sizeof(uint16_t) / rows ||
      count > SIZE_MAX / sizeof(uint16_t) / cols)
    return -1;
  uint64_t jobs = (uint64_t)count * (uint64_t)rows;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  unsigned blocks = jobs > 65535ULL ? 65535u : (unsigned)jobs;
  unsigned threads = 128u;
#else
  uint64_t grid_jobs = (jobs + 7ULL) >> 3;
  unsigned blocks = grid_jobs > 65535ULL ? 65535u : (unsigned)grid_jobs;
  unsigned threads = 256u;
#endif
  void *arguments[] = {
      &gate_data, &gate_modes, &gate_offsets, &gate_layout,
      &up_data,   &up_modes,   &up_offsets,   &up_layout,
      &rows,      &cols,       &x_bf16,       &count,
      &out_bf16};
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return (int)hipLaunchKernel((const void *)glc_mixed128_swiglu_bf16_kernel,
                              dim3(blocks), dim3(threads), arguments, 0,
                              stream);
#else
  return (int)cudaLaunchKernel((const void *)glc_mixed128_swiglu_bf16_kernel,
                               dim3(blocks), dim3(threads), arguments, 0,
                               stream);
#endif
}
