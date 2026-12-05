/*
 * GLC-U (GLC-UNI1) Native Apple Silicon Metal Shading Language (MSL) Kernels
 *   1. k_bw16_gsr64_gemv       (BW16 GSR-64 decode GEMV)
 *   2. k_bw16_huff_gsr64_gemv  (BW16-Huff2 Selenite-Facet .glcu decode GEMV)
 *   3. k_glc_kv_flash_decode   (GLC-KV K4/V4 & K4/V2 fused GQA Flash-Decode)
 *   4. k_mixed128_gemv         (mixed128 Selenite-Focal 3-mode ternary GEMV)
 */
#include <metal_stdlib>
using namespace metal;

constant ushort RM14_MASKS[32] = {
    0x0000u, 0xAAAAu, 0xCCCCu, 0x6666u, 0xF0F0u, 0x5A5Au, 0x3C3Cu, 0x9696u,
    0xFF00u, 0x55AAu, 0x33CCu, 0x9966u, 0x0FF0u, 0xA55Au, 0xC33Cu, 0x6996u,
    0xFFFFu, 0x5555u, 0x3333u, 0x9999u, 0x0F0Fu, 0xA5A5u, 0xC3C3u, 0x6969u,
    0x00FFu, 0xAA55u, 0xCC33u, 0x6699u, 0xF00Fu, 0x5AA5u, 0x3CC3u, 0x9669u
};

struct BW16Params {
    uint batch;
    uint out_features;
    uint in_features;
    float delta;
};

kernel void k_bw16_gsr64_gemv(
    device const char   *z_codes [[buffer(0)]],
    device const uchar  *cid     [[buffer(1)]],
    device const float  *scales  [[buffer(2)]],
    device const float  *x       [[buffer(3)]],
    device float        *y       [[buffer(4)]],
    constant BW16Params &p       [[buffer(5)]],
    uint3 tid_in_tg              [[thread_position_in_threadgroup]],
    uint3 tg_id                  [[threadgroup_position_in_grid]]
) {
    uint lane = tid_in_tg.x;
    uint rloc = tid_in_tg.y;
    uint row  = tg_id.x * 4u + rloc;
    uint b    = tg_id.y;

    float acc = 0.0f;
    if (row < p.out_features && b < p.batch) {
        uint nb16 = p.in_features >> 4;
        uint ng64 = p.in_features >> 6;
        device const char  *zr = z_codes + (size_t)row * p.in_features;
        device const uchar *cr = cid     + (size_t)row * nb16;
        device const float *sr = scales  + (size_t)row * ng64;
        device const float *xb = x       + (size_t)b   * p.in_features;

        for (uint blk = lane; blk < nb16; blk += 32u) {
            ushort mask = RM14_MASKS[cr[blk] & 31u];
            float sc = sr[blk >> 2] * p.delta;
            uint k0 = blk << 4;
            float ba = 0.0f;
            for (uint j = 0u; j < 16u; ++j) {
                float w = 2.0f * (float)zr[k0 + j] + (float)((mask >> j) & 1u);
                ba = fma(w, xb[k0 + j], ba);
            }
            acc = fma(ba, sc, acc);
        }
    }

    float sum = simd_sum(acc);
    if (lane == 0u && row < p.out_features && b < p.batch) {
        y[(size_t)b * p.out_features + row] = sum;
    }
}

struct BW16HuffParams {
    uint stream_len;
    uint batch;
    uint out_features;
    uint in_features;
    float delta;
};

static inline uint peek12_msb(device const uchar *s, uint slen, uint bpos) {
    uint bp = bpos >> 3;
    uint bo = bpos & 7u;
    uint b0 = (bp < slen) ? (uint)s[bp] : 0u;
    uint b1 = (bp + 1u < slen) ? (uint)s[bp + 1u] : 0u;
    uint b2 = (bp + 2u < slen) ? (uint)s[bp + 2u] : 0u;
    return (((b0 << 16) | (b1 << 8) | b2) >> (12u - bo)) & 0xFFFu;
}

kernel void k_bw16_huff_gsr64_gemv(
    device const uchar      *huff_stream [[buffer(0)]],
    device const uint       *grp_bit_off [[buffer(1)]],
    device const ushort     *huff_lut    [[buffer(2)]],
    device const uchar      *cid         [[buffer(3)]],
    device const float      *scales      [[buffer(4)]],
    device const float      *x           [[buffer(5)]],
    device float            *y           [[buffer(6)]],
    constant BW16HuffParams &p           [[buffer(7)]],
    uint3 tid3                           [[thread_position_in_threadgroup]],
    uint3 tg_id                          [[threadgroup_position_in_grid]]
) {
    uint tid = tid3.x;
    uint row = tg_id.x;
    uint b   = tg_id.y;
    float acc = 0.0f;

    if (row < p.out_features && b < p.batch) {
        uint nb16 = p.in_features >> 4;
        uint ng64 = p.in_features >> 6;
        device const uint  *goff = grp_bit_off + (size_t)row * ng64;
        device const uchar *cr   = cid         + (size_t)row * nb16;
        device const float *sr   = scales      + (size_t)row * ng64;
        device const float *xb   = x           + (size_t)b   * p.in_features;

        for (uint g = tid; g < ng64; g += 32u) {
            uint bpos = goff[g];
            float ga = 0.0f;
            uint base_blk = g << 2;
            for (uint sb = 0u; sb < 4u; ++sb) {
                uint blk = base_blk + sb;
                ushort mask = RM14_MASKS[cr[blk] & 31u];
                uint k0 = blk << 4;
                for (uint j = 0u; j < 16u; ++j) {
                    uint key = peek12_msb(huff_stream, p.stream_len, bpos);
                    ushort entry = huff_lut[key];
                    char zv = (char)(entry & 0xFFu);
                    bpos += (uint)(entry >> 8);
                    float w = 2.0f * (float)zv + (float)((mask >> j) & 1u);
                    ga = fma(w, xb[k0 + j], ga);
                }
            }
            acc = fma(ga, sr[g] * p.delta, acc);
        }
    }

    float sum = simd_sum(acc);
    if (tid == 0u && row < p.out_features && b < p.batch) {
        y[(size_t)b * p.out_features + row] = sum;
    }
}

struct KVParams {
    uint n_q_heads;
    uint n_kv_heads;
    uint seq_len;
    uint head_dim;
    uint v_bits;
    float sm_scale;
};

kernel void k_glc_kv_flash_decode_gqa(
    device const float *q        [[buffer(0)]],
    device const uchar *k_packed [[buffer(1)]],
    device const half  *k_scales [[buffer(2)]],
    device const uchar *v_packed [[buffer(3)]],
    device const half  *v_scales [[buffer(4)]],
    device float       *out_f32  [[buffer(5)]],
    constant KVParams  &p        [[buffer(6)]],
    uint d                       [[thread_position_in_threadgroup]],
    uint qh                      [[threadgroup_position_in_grid]]
) {
    threadgroup float s_dot[256];
    bool active_lane = (qh < p.n_q_heads) && (d < p.head_dim);

    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint kvh = qh / gqa_ratio;
    uint ng = p.head_dim >> 5;
    uint grp = d >> 5;
    uint lane = d & 31u;
    size_t k_vb = (size_t)(p.head_dim >> 1);
    size_t v_vb = (p.v_bits == 4u) ? (size_t)(p.head_dim >> 1) : (size_t)(p.head_dim >> 2);

    float q_val = active_lane ? q[(size_t)qh * p.head_dim + d] : 0.0f;
    float acc = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint t = 0u; t < p.seq_len; ++t) {
        size_t slot = (size_t)t * p.n_kv_heads + kvh;
        float prod = 0.0f;
        if (active_lane) {
            uchar kb = k_packed[slot * k_vb + grp * 16u + (lane >> 1)];
            int kq = (int)((lane & 1u) ? ((kb >> 4) & 0x0Fu) : (kb & 0x0Fu)) - 8;
            float ks = (float)k_scales[slot * ng + grp];
            prod = q_val * ((float)kq * ks);
        }
        s_dot[d] = prod;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (d < s) s_dot[d] += s_dot[d + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float score = s_dot[0] * p.sm_scale;
        float m_new = max(m_max, score);
        float alpha = exp(m_max - m_new);
        float beta  = exp(score - m_new);
        l_sum = l_sum * alpha + beta;

        if (active_lane) {
            float vs = (float)v_scales[slot * ng + grp];
            int vq = 0;
            if (p.v_bits == 4u) {
                uchar vb = v_packed[slot * v_vb + grp * 16u + (lane >> 1)];
                vq = (int)((lane & 1u) ? ((vb >> 4) & 0x0Fu) : (vb & 0x0Fu)) - 8;
            } else {
                uchar vb = v_packed[slot * v_vb + grp * 8u + (lane >> 2)];
                vq = (int)((vb >> (2u * (lane & 3u))) & 0x03u) - 1;
            }
            acc = acc * alpha + ((float)vq * vs) * beta;
        }
        m_max = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_lane) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        out_f32[(size_t)qh * p.head_dim + d] = acc * inv_l;
    }
}

struct Mixed128Params {
    uint batch;
    uint rows;
    uint cols;
};

static inline void decode_m2_byte(uint b, thread float out[5]) {
    uint q0 = (b * 171u) >> 9; out[0] = (float)((int)(b - q0 * 3u) - 1);
    uint q1 = (q0 * 171u) >> 9; out[1] = (float)((int)(q0 - q1 * 3u) - 1);
    uint q2 = (q1 * 171u) >> 9; out[2] = (float)((int)(q1 - q2 * 3u) - 1);
    uint q3 = (q2 * 171u) >> 9; out[3] = (float)((int)(q2 - q3 * 3u) - 1);
    uint q4 = (q3 * 171u) >> 9; out[4] = (float)((int)(q3 - q4 * 3u) - 1);
}

kernel void k_mixed128_gemv(
    device const uchar      *data    [[buffer(0)]],
    device const uchar      *modes   [[buffer(1)]],
    device const uint       *offsets [[buffer(2)]],
    device const float      *x       [[buffer(3)]],
    device float            *y       [[buffer(4)]],
    constant Mixed128Params &p       [[buffer(5)]],
    uint3 tid_in_tg                  [[thread_position_in_threadgroup]],
    uint3 tg_id                      [[threadgroup_position_in_grid]]
) {
    uint lane = tid_in_tg.x;
    uint rloc = tid_in_tg.y;
    uint row  = tg_id.x * 4u + rloc;
    uint b    = tg_id.y;

    float acc = 0.0f;
    if (row < p.rows && b < p.batch) {
        uint gpr = (p.cols + 127u) >> 7;
        uint grp_base = row * gpr;
        uint boff = offsets[row];
        device const float *xb = x + (size_t)b * p.cols;

        for (uint g = 0u; g < gpr; ++g) {
            uint gi = grp_base + g;
            uint mode = (modes[gi >> 2] >> ((gi & 3u) * 2u)) & 3u;
            ushort sf16 = (ushort)data[boff] | ((ushort)data[boff + 1u] << 8);
            float scale = (float)as_type<half>(sf16);
            device const uchar *pay = data + boff + 2u;

            uint k0 = g * 128u + lane * 4u;
            float x0 = (k0 + 0u < p.cols) ? xb[k0 + 0u] : 0.0f;
            float x1 = (k0 + 1u < p.cols) ? xb[k0 + 1u] : 0.0f;
            float x2 = (k0 + 2u < p.cols) ? xb[k0 + 2u] : 0.0f;
            float x3 = (k0 + 3u < p.cols) ? xb[k0 + 3u] : 0.0f;

            float d = 0.0f;
            if (mode == 1u) {
                uint bit = lane * 5u, bi = bit >> 3, sh = bit & 7u;
                uint word = (((uint)pay[bi] | ((uint)pay[bi + 1u] << 8)) >> sh) & 31u;
                uint zero = word >> 3;
                float s0 = (word & 1u) ? 1.0f : -1.0f;
                float s1 = (word & 2u) ? 1.0f : -1.0f;
                float s2 = (word & 4u) ? 1.0f : -1.0f;
                float w0 = (zero == 0u) ? 0.0f : s0;
                float w1 = (zero == 1u) ? 0.0f : ((zero == 0u) ? s0 : s1);
                float w2 = (zero == 2u) ? 0.0f : ((zero <= 1u) ? s1 : s2);
                float w3 = (zero == 3u) ? 0.0f : s2;
                d = fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * x3)));
                boff += 22u;
            } else if (mode == 2u) {
                uint l0 = lane * 4u, b0 = (l0 * 205u) >> 10, r0 = l0 - b0 * 5u;
                float tA[5];
                decode_m2_byte(pay[b0], tA);
                if (r0 <= 1u) {
                    d = fma(tA[r0], x0, fma(tA[r0 + 1u], x1, fma(tA[r0 + 2u], x2, tA[r0 + 3u] * x3)));
                } else {
                    float tB[5];
                    decode_m2_byte(pay[b0 + 1u], tB);
                    float w0 = tA[r0];
                    float w1 = (r0 + 1u < 5u) ? tA[r0 + 1u] : tB[r0 - 4u];
                    float w2 = (r0 + 2u < 5u) ? tA[r0 + 2u] : tB[r0 - 3u];
                    float w3 = (r0 + 3u < 5u) ? tA[r0 + 3u] : tB[r0 - 2u];
                    d = fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * x3)));
                }
                boff += 28u;
            } else {
                uint blk = lane >> 2, sub = lane & 3u, bit = blk * 19u, bi = bit >> 3, sh = bit & 7u;
                uint raw = (uint)pay[bi] | ((uint)pay[bi + 1u] << 8)
                         | ((uint)pay[bi + 2u] << 16) | ((uint)pay[bi + 3u] << 24);
                uint rank = (raw >> sh) & 0x7FFFFu;
                for (uint s = 0u; s < 3u; ++s) { if (s < sub) rank /= 24u; }
                uint id = rank % 24u, sup = id >> 2;
                uint first = (sup < 3u) ? 0u : ((sup < 5u) ? 1u : 2u);
                uint second = (sup < 3u) ? (sup + 1u) : ((sup < 5u) ? (sup - 1u) : 3u);
                float s0 = (id & 1u) ? 1.0f : -1.0f;
                float s1 = (id & 2u) ? 1.0f : -1.0f;
                float w0 = (first == 0u) ? s0 : 0.0f;
                float w1 = (first == 1u) ? s0 : ((second == 1u) ? s1 : 0.0f);
                float w2 = (first == 2u) ? s0 : ((second == 2u) ? s1 : 0.0f);
                float w3 = (second == 3u) ? s1 : 0.0f;
                d = fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * x3)));
                boff += 21u;
            }
            acc = fma(d, scale, acc);
        }
    }

    float sum = simd_sum(acc);
    if (lane == 0u && row < p.rows && b < p.batch) {
        y[(size_t)b * p.rows + row] = sum;
    }
}
