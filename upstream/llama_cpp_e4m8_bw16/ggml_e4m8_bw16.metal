/*
 * ggml_e4m8_bw16.metal — Apple Silicon Metal kernels for GGML_TYPE_BF16_E4M8 and GGML_TYPE_BW16_PACK6.
 *
 * Follows upstream ggml-metal.metal conventions:
 *   - 32-lane SIMD-group reduction via simd_sum()
 *   - Threadgroup-cached 16-entry exponent LUT for E4M8
 *   - Coalesced uint2 / uint4 loads across 256-weight E4M8 blocks and 16-weight BW16 sub-blocks
 *   - Exact CSR escape accumulation for bit-exact BF16 parity (0 bit flips)
 */

#include <metal_stdlib>
using namespace metal;

constant ushort GGML_BW16_RM14_MASKS[32] = {
    0x0000u, 0xAAAAu, 0xCCCCu, 0x6666u, 0xF0F0u, 0x5A5Au, 0x3C3Cu, 0x9696u,
    0xFF00u, 0x55AAu, 0x33CCu, 0x9966u, 0x0FF0u, 0xA55Au, 0xC33Cu, 0x6996u,
    0xFFFFu, 0x5555u, 0x3333u, 0x9999u, 0x0F0Fu, 0xA5A5u, 0xC3C3u, 0x6969u,
    0x00FFu, 0xAA55u, 0xCC33u, 0x6699u, 0xF00Fu, 0x5AA5u, 0x3CC3u, 0x9669u,
};

constant uchar GGML_FWHT64_SEQ_PERM[64] = {
     0u, 32u, 48u, 16u, 24u, 56u, 40u,  8u, 12u, 44u, 60u, 28u, 20u, 52u, 36u,  4u,
     6u, 38u, 54u, 22u, 30u, 62u, 46u, 14u, 10u, 42u, 58u, 26u, 18u, 50u, 34u,  2u,
     3u, 35u, 51u, 19u, 27u, 59u, 43u, 11u, 15u, 47u, 63u, 31u, 23u, 55u, 39u,  7u,
     5u, 37u, 53u, 21u, 29u, 61u, 45u, 13u,  9u, 41u, 57u, 25u, 17u, 49u, 33u,  1u,
};

struct ggml_e4m8_args {
    uint n_rows;
    uint n_cols;
};

struct ggml_bw16_args {
    uint  n_rows;
    uint  n_cols;
    float delta;
    uint  has_scales;
    uint  has_escapes;
};

struct ggml_fwht64_args {
    uint n_elem;
    uint is_sequency_t;
};

/* -------------------------------------------------------------------------
 * GGML_TYPE_BF16_E4M8: Fused GEMV (4 rows per SIMD-group, 8 SIMD-groups/TG)
 * Grid: ceil(n_rows / 32) threadgroups of 256 threads (8 simdgroups x 32 lanes)
 * ------------------------------------------------------------------------- */
kernel void kernel_mul_mv_bf16_e4m8_f32(
    constant ggml_e4m8_args & args    [[buffer(0)]],
    const device uint       * packed  [[buffer(1)]],
    const device uint       * lut     [[buffer(2)]],
    const device uint       * row_ptr [[buffer(3)]],
    const device ushort     * esc_col [[buffer(4)]],
    const device ushort     * esc_val [[buffer(5)]],
    const device float      * x       [[buffer(6)]],
    device float            * y       [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint elut[16];
    if (tid < 16u) {
        elut[tid] = lut[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint N     = args.n_rows;
    const uint K     = args.n_cols;
    const uint n_blk = K >> 8; /* K / 256 */
    const uint row0  = (tgid * 8u + sgid) * 4u;
    if (row0 >= N) {
        return;
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const device float4 * xv = (const device float4 *)x;

    for (uint blk = 0u; blk < n_blk; ++blk) {
        const uint   x_idx = blk * 64u + lane * 2u;
        const float4 xa    = xv[x_idx];
        const float4 xb    = xv[x_idx + 1u];

        #define E4M8_ACC_ROW(R_OFF, ACC)                                                                          \
            do {                                                                                                  \
                const device uint * bp = packed + (ulong(row0 + (R_OFF)) * ulong(n_blk) + ulong(blk)) * 96ul;     \
                const uint2 s01 = ((const device uint2 *)bp)[lane];                                               \
                const uint  s0  = s01.x;                                                                          \
                const uint  s1  = s01.y;                                                                          \
                const uint  nb  = bp[64u + lane];                                                                 \
                const float fw0 = as_type<float>(((s0 & 0x00000080u) << 24) | elut[(nb >>  0) & 0xFu] | ((s0 & 0x0000007Fu) << 16)); \
                const float fw1 = as_type<float>(((s0 & 0x00008000u) << 16) | elut[(nb >>  4) & 0xFu] | ((s0 & 0x00007F00u) <<  8)); \
                const float fw2 = as_type<float>(((s0 & 0x00800000u) <<  8) | elut[(nb >>  8) & 0xFu] | ((s0 & 0x007F0000u)      )); \
                const float fw3 = as_type<float>(((s0 & 0x80000000u)      ) | elut[(nb >> 12) & 0xFu] | ((s0 & 0x7F000000u) >>  8)); \
                const float fw4 = as_type<float>(((s1 & 0x00000080u) << 24) | elut[(nb >> 16) & 0xFu] | ((s1 & 0x0000007Fu) << 16)); \
                const float fw5 = as_type<float>(((s1 & 0x00008000u) << 16) | elut[(nb >> 20) & 0xFu] | ((s1 & 0x00007F00u) <<  8)); \
                const float fw6 = as_type<float>(((s1 & 0x00800000u) <<  8) | elut[(nb >> 24) & 0xFu] | ((s1 & 0x007F0000u)      )); \
                const float fw7 = as_type<float>(((s1 & 0x80000000u)      ) | elut[(nb >> 28) & 0xFu] | ((s1 & 0x7F000000u) >>  8)); \
                (ACC) = fma(fw0, xa.x, (ACC)); (ACC) = fma(fw1, xa.y, (ACC));                                     \
                (ACC) = fma(fw2, xa.z, (ACC)); (ACC) = fma(fw3, xa.w, (ACC));                                     \
                (ACC) = fma(fw4, xb.x, (ACC)); (ACC) = fma(fw5, xb.y, (ACC));                                     \
                (ACC) = fma(fw6, xb.z, (ACC)); (ACC) = fma(fw7, xb.w, (ACC));                                     \
            } while (0)

        E4M8_ACC_ROW(0u, acc0);
        if (row0 + 1u < N) { E4M8_ACC_ROW(1u, acc1); }
        if (row0 + 2u < N) { E4M8_ACC_ROW(2u, acc2); }
        if (row0 + 3u < N) { E4M8_ACC_ROW(3u, acc3); }

        #undef E4M8_ACC_ROW
    }

    #define E4M8_FIX_AND_STORE(R_OFF, ACC)                                                        \
        do {                                                                                      \
            if (row0 + (R_OFF) < N) {                                                             \
                const uint ea = row_ptr[row0 + (R_OFF)];                                          \
                const uint eb = row_ptr[row0 + (R_OFF) + 1u];                                     \
                for (uint ei = ea + lane; ei < eb; ei += 32u) {                                   \
                    const float wv = as_type<float>(uint(esc_val[ei]) << 16);                     \
                    (ACC) = fma(wv, x[esc_col[ei]], (ACC));                                       \
                }                                                                                 \
                const float tot = simd_sum((ACC));                                                \
                if (lane == 0u) {                                                                 \
                    y[row0 + (R_OFF)] = tot;                                                      \
                }                                                                                 \
            }                                                                                     \
        } while (0)

    E4M8_FIX_AND_STORE(0u, acc0);
    E4M8_FIX_AND_STORE(1u, acc1);
    E4M8_FIX_AND_STORE(2u, acc2);
    E4M8_FIX_AND_STORE(3u, acc3);

    #undef E4M8_FIX_AND_STORE
}

/* -------------------------------------------------------------------------
 * GGML_TYPE_BF16_E4M8: Bit-exact materialize to raw BF16 uint16 (prefill)
 * Grid: ceil(n_rows / 8) threadgroups of 256 threads
 * ------------------------------------------------------------------------- */
kernel void kernel_dequant_bf16_e4m8_u16(
    constant ggml_e4m8_args & args    [[buffer(0)]],
    const device uint       * packed  [[buffer(1)]],
    const device uint       * lut     [[buffer(2)]],
    const device uint       * row_ptr [[buffer(3)]],
    const device ushort     * esc_col [[buffer(4)]],
    const device ushort     * esc_val [[buffer(5)]],
    device ushort           * out_u16 [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint elut16[16];
    if (tid < 16u) {
        elut16[tid] = lut[tid] >> 16;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint N   = args.n_rows;
    const uint K   = args.n_cols;
    const uint row = tgid * 8u + sgid;
    if (row >= N) {
        return;
    }

    const uint     n_blk = K >> 8;
    device uint4 * dst4  = (device uint4 *)(out_u16 + ulong(row) * ulong(K));

    for (uint blk = 0u; blk < n_blk; ++blk) {
        const device uint * bp  = packed + (ulong(row) * ulong(n_blk) + ulong(blk)) * 96ul;
        const uint2         s01 = ((const device uint2 *)bp)[lane];
        const uint          s0  = s01.x;
        const uint          s1  = s01.y;
        const uint          nb  = bp[64u + lane];

        const uint w0 = ((s0 & 0x00000080u) <<  8) | elut16[(nb >>  0) & 0xFu] | ((s0 >>  0) & 0x7Fu);
        const uint w1 = ((s0 & 0x00008000u)      ) | elut16[(nb >>  4) & 0xFu] | ((s0 >>  8) & 0x7Fu);
        const uint w2 = ((s0 & 0x00800000u) >>  8) | elut16[(nb >>  8) & 0xFu] | ((s0 >> 16) & 0x7Fu);
        const uint w3 = ((s0 & 0x80000000u) >> 16) | elut16[(nb >> 12) & 0xFu] | ((s0 >> 24) & 0x7Fu);
        const uint w4 = ((s1 & 0x00000080u) <<  8) | elut16[(nb >> 16) & 0xFu] | ((s1 >>  0) & 0x7Fu);
        const uint w5 = ((s1 & 0x00008000u)      ) | elut16[(nb >> 20) & 0xFu] | ((s1 >>  8) & 0x7Fu);
        const uint w6 = ((s1 & 0x00800000u) >>  8) | elut16[(nb >> 24) & 0xFu] | ((s1 >> 16) & 0x7Fu);
        const uint w7 = ((s1 & 0x80000000u) >> 16) | elut16[(nb >> 28) & 0xFu] | ((s1 >> 24) & 0x7Fu);

        dst4[blk * 32u + lane] = uint4(w0 | (w1 << 16), w2 | (w3 << 16), w4 | (w5 << 16), w6 | (w7 << 16));
    }

    const uint      ea    = row_ptr[row];
    const uint      eb    = row_ptr[row + 1u];
    device ushort * dst16 = out_u16 + ulong(row) * ulong(K);
    for (uint ei = ea + lane; ei < eb; ei += 32u) {
        dst16[esc_col[ei]] = esc_val[ei];
    }
}

/* -------------------------------------------------------------------------
 * GGML_TYPE_BW16_PACK6: Fused GEMV (1 row per SIMD-group, 8 SIMD-groups/TG)
 * Grid: ceil(n_rows / 8) threadgroups of 256 threads
 * ------------------------------------------------------------------------- */
kernel void kernel_mul_mv_bw16_pack6_f32(
    constant ggml_bw16_args & args        [[buffer(0)]],
    const device uint       * p0          [[buffer(1)]],
    const device uint       * p1          [[buffer(2)]],
    const device uint       * p2          [[buffer(3)]],
    const device uchar      * cid         [[buffer(4)]],
    const device float      * scales      [[buffer(5)]],
    const device uint       * esc_row_ptr [[buffer(6)]],
    const device ushort     * esc_col     [[buffer(7)]],
    const device char       * esc_z       [[buffer(8)]],
    const device float      * x           [[buffer(9)]],
    device float            * y           [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid * 8u + sgid;
    if (row >= args.n_rows) {
        return;
    }

    const uint  n_sb   = args.n_cols >> 4; /* n_cols / 16 */
    const uint  n_grp  = args.n_cols >> 6; /* n_cols / 64 */
    const ulong sb_off = ulong(row) * ulong(n_sb);
    const ulong g_off  = ulong(row) * ulong(n_grp);

    float acc = 0.0f;

    for (uint sb = lane; sb < n_sb; sb += 32u) {
        const uint   w0   = p0[sb_off + sb];
        const uint   w1   = p1[sb_off + sb];
        const uint   w2   = p2[sb_off + sb];
        const ushort mask = GGML_BW16_RM14_MASKS[cid[sb_off + sb] & 31u];
        const float  gs   = (args.has_scales != 0u ? scales[g_off + (sb >> 2)] : 1.0f) * args.delta;

        const device float4 * xs = (const device float4 *)(x + sb * 16u);
        const float4 x0 = xs[0];
        const float4 x1 = xs[1];
        const float4 x2 = xs[2];
        const float4 x3 = xs[3];

        const float z0  = float(int( w0        & 0x3Fu) - 32);
        const float z1  = float(int((w0 >>  6) & 0x3Fu) - 32);
        const float z2  = float(int((w0 >> 12) & 0x3Fu) - 32);
        const float z3  = float(int((w0 >> 18) & 0x3Fu) - 32);
        const float z4  = float(int((w0 >> 24) & 0x3Fu) - 32);
        const float z5  = float(int(((w0 >> 30) & 0x03u) | ((w1 & 0x0Fu) << 2)) - 32);
        const float z6  = float(int((w1 >>  4) & 0x3Fu) - 32);
        const float z7  = float(int((w1 >> 10) & 0x3Fu) - 32);
        const float z8  = float(int((w1 >> 16) & 0x3Fu) - 32);
        const float z9  = float(int((w1 >> 22) & 0x3Fu) - 32);
        const float z10 = float(int(((w1 >> 28) & 0x0Fu) | ((w2 & 0x03u) << 4)) - 32);
        const float z11 = float(int((w2 >>  2) & 0x3Fu) - 32);
        const float z12 = float(int((w2 >>  8) & 0x3Fu) - 32);
        const float z13 = float(int((w2 >> 14) & 0x3Fu) - 32);
        const float z14 = float(int((w2 >> 20) & 0x3Fu) - 32);
        const float z15 = float(int((w2 >> 26) & 0x3Fu) - 32);

        float sb_sum = 0.0f;
        sb_sum = fma(fma(2.0f, z0,  float((mask >>  0) & 1u)), x0.x, sb_sum);
        sb_sum = fma(fma(2.0f, z1,  float((mask >>  1) & 1u)), x0.y, sb_sum);
        sb_sum = fma(fma(2.0f, z2,  float((mask >>  2) & 1u)), x0.z, sb_sum);
        sb_sum = fma(fma(2.0f, z3,  float((mask >>  3) & 1u)), x0.w, sb_sum);
        sb_sum = fma(fma(2.0f, z4,  float((mask >>  4) & 1u)), x1.x, sb_sum);
        sb_sum = fma(fma(2.0f, z5,  float((mask >>  5) & 1u)), x1.y, sb_sum);
        sb_sum = fma(fma(2.0f, z6,  float((mask >>  6) & 1u)), x1.z, sb_sum);
        sb_sum = fma(fma(2.0f, z7,  float((mask >>  7) & 1u)), x1.w, sb_sum);
        sb_sum = fma(fma(2.0f, z8,  float((mask >>  8) & 1u)), x2.x, sb_sum);
        sb_sum = fma(fma(2.0f, z9,  float((mask >>  9) & 1u)), x2.y, sb_sum);
        sb_sum = fma(fma(2.0f, z10, float((mask >> 10) & 1u)), x2.z, sb_sum);
        sb_sum = fma(fma(2.0f, z11, float((mask >> 11) & 1u)), x2.w, sb_sum);
        sb_sum = fma(fma(2.0f, z12, float((mask >> 12) & 1u)), x3.x, sb_sum);
        sb_sum = fma(fma(2.0f, z13, float((mask >> 13) & 1u)), x3.y, sb_sum);
        sb_sum = fma(fma(2.0f, z14, float((mask >> 14) & 1u)), x3.z, sb_sum);
        sb_sum = fma(fma(2.0f, z15, float((mask >> 15) & 1u)), x3.w, sb_sum);

        acc = fma(sb_sum, gs, acc);
    }

    if (args.has_escapes != 0u) {
        const uint ea = esc_row_ptr[row];
        const uint eb = esc_row_ptr[row + 1u];
        for (uint ei = ea + lane; ei < eb; ei += 32u) {
            const uint  col = esc_col[ei];
            const float gs  = (args.has_scales != 0u ? scales[g_off + (col >> 6)] : 1.0f) * args.delta;
            acc = fma(2.0f * float(int(esc_z[ei])) * gs, x[col], acc);
        }
    }

    const float tot = simd_sum(acc);
    if (lane == 0u) {
        y[row] = tot;
    }
}

/* -------------------------------------------------------------------------
 * Block-64 Normalized FWHT (Sylvester H_64 or BiIP sequency H_ip^T)
 * Grid: (n_elem / 64) threadgroups of 64 threads
 * ------------------------------------------------------------------------- */
kernel void kernel_fwht64_f32(
    constant ggml_fwht64_args & args [[buffer(0)]],
    const device float        * x    [[buffer(1)]],
    device float              * y    [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]])
{
    threadgroup float buf[64];
    const uint base = tgid * 64u;
    if (base + tid >= args.n_elem) {
        return;
    }

    if (args.is_sequency_t != 0u) {
        buf[GGML_FWHT64_SEQ_PERM[tid]] = x[base + tid];
    } else {
        buf[tid] = x[base + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 1u; stride < 64u; stride <<= 1) {
        const uint partner = tid ^ stride;
        const float a = buf[tid];
        const float b = buf[partner];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[tid] = (tid < partner) ? (a + b) : (b - a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    y[base + tid] = buf[tid] * 0.125f;
}
