"""Bit-exact E4M8 (12.01 bpw) Metal/MLX kernels for Selenite-Clear models on Apple Silicon.

Packs BF16 weight matrices losslessly (0 weight bit flips) into:
  - 8 bits/weight sign + 7-bit mantissa (``smb``), stored as coalesced ``uint2`` pairs
  - 4 bits/weight exponent LUT code (top-15 exponents cover ~99.96% of LLM BF16 weights)
  - CSR sparse escape table (``row_ptr``, ``esc_col``, ``esc_val``) for the remaining ~0.04%

Provides:
  - ``E4M8LinearMLX``: M=1..4 multi-token fused Metal GEMV (for single-token decode & MTP)
    with exact dense fallback for large-M prefill.
  - ``E4M8MoE9MLX``: 2-launch fused 9-slot (8 routed + 1 shared) MoE block combining
    ``gate_up + SiLU`` and ``down + router_w weighted reduction`` in registers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

try:
    import mlx.core as mx
except ImportError:  # pragma: no cover
    mx = None


_LINEAR_KERNEL_CACHE: Dict[Tuple[int, int, int], object] = {}
_MOE_KERNELS: Dict[str, object] = {}


@dataclass
class E4M8PackedLinear:
    """Host-side bit-exact E4M8 packed representation of a 2D (N, K) BF16 matrix."""
    packed: np.ndarray   # (N, K//256, 96) uint32: [64 x smb_u32 (32 uint2), 32 x nib_u32]
    lut: np.ndarray      # (16,) uint32: top-15 exponents pre-shifted << 23 (slot 0 = 0)
    row_ptr: np.ndarray  # (N+1,) uint32
    esc_col: np.ndarray  # (max(1, n_esc),) uint16
    esc_val: np.ndarray  # (max(1, n_esc),) uint16
    shape: Tuple[int, int]
    n_escapes: int


@dataclass
class E4M8PackedMoE:
    """Host-side bit-exact E4M8 packed representation of a 3D (E, N, K) BF16 expert bank."""
    packed: np.ndarray   # (E, N, K//256, 96) uint32
    lut: np.ndarray      # (16,) uint32
    row_ptr: np.ndarray  # (E*N+1,) uint32
    esc_col: np.ndarray  # (max(1, n_esc),) uint16
    esc_val: np.ndarray  # (max(1, n_esc),) uint16
    shape: Tuple[int, int, int]
    n_escapes: int


def pack_e4m8_linear(w_u16: np.ndarray) -> E4M8PackedLinear:
    """Pack a contiguous 2D uint16 BF16 weight matrix (N, K) into bit-exact E4M8 SoA."""
    w = np.ascontiguousarray(w_u16, dtype=np.uint16)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D uint16 weight, got shape {w.shape}")
    N, K = w.shape
    if K % 256 != 0:
        raise ValueError(f"E4M8 SoA requires K divisible by 256, got K={K}")

    exps = ((w >> 7) & 0xFF).astype(np.uint8)
    counts = np.bincount(exps.ravel(), minlength=256)
    top15 = np.argsort(counts)[::-1][:15].astype(np.uint8)
    lut = np.zeros(16, dtype=np.uint32)
    lut[1:] = top15.astype(np.uint32) << 23

    inv = np.zeros(256, dtype=np.uint8)
    for idx, exp_val in enumerate(top15, start=1):
        inv[int(exp_val)] = idx

    codes = inv[exps]
    esc_mask = codes == 0
    smb = (((w >> 8) & 0x80) | (w & 0x7F)).astype(np.uint8)
    smb[esc_mask] = 0
    nib = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)

    n_blk = K // 256
    s_u32 = smb.view(np.uint32).reshape(N, n_blk, 64)
    nb_u32 = nib.view(np.uint32).reshape(N, n_blk, 32)
    packed = np.ascontiguousarray(np.concatenate([s_u32, nb_u32], axis=2))

    er, ec = np.nonzero(esc_mask)
    n_esc = int(len(ec))
    rc = np.bincount(er, minlength=N).astype(np.uint32)
    row_ptr = np.zeros(N + 1, dtype=np.uint32)
    np.cumsum(rc, out=row_ptr[1:])
    esc_col = ec.astype(np.uint16) if n_esc else np.zeros(1, dtype=np.uint16)
    esc_val = w[er, ec].astype(np.uint16) if n_esc else np.zeros(1, dtype=np.uint16)

    return E4M8PackedLinear(
        packed=packed,
        lut=lut,
        row_ptr=row_ptr,
        esc_col=esc_col,
        esc_val=esc_val,
        shape=(N, K),
        n_escapes=n_esc,
    )


def decode_e4m8_linear_to_u16(p: E4M8PackedLinear) -> np.ndarray:
    """Bit-exact CPU roundtrip decode of an E4M8PackedLinear back to uint16 BF16."""
    N, K = p.shape
    n_blk = K // 256
    s_u32 = np.ascontiguousarray(p.packed[:, :, :64])
    nb_u32 = np.ascontiguousarray(p.packed[:, :, 64:])
    smb = s_u32.view(np.uint8).reshape(N, K)
    nib = nb_u32.view(np.uint8).reshape(N, K // 2)

    codes = np.empty((N, K), dtype=np.uint8)
    codes[:, 0::2] = nib & 0x0F
    codes[:, 1::2] = nib >> 4

    exp_table = (p.lut >> 23).astype(np.uint16)
    exps = exp_table[codes]
    w = ((smb.astype(np.uint16) & 0x80) << 8) | (exps << 7) | (smb.astype(np.uint16) & 0x7F)

    if p.n_escapes > 0:
        for r in range(N):
            a, b = int(p.row_ptr[r]), int(p.row_ptr[r + 1])
            if a < b:
                w[r, p.esc_col[a:b]] = p.esc_val[a:b]
    return w


def pack_e4m8_moe(w_u16_3d: np.ndarray) -> E4M8PackedMoE:
    """Pack a contiguous 3D uint16 BF16 expert bank (E, N, K) into bit-exact E4M8 SoA."""
    w = np.ascontiguousarray(w_u16_3d, dtype=np.uint16)
    if w.ndim != 3:
        raise ValueError(f"Expected 3D uint16 expert bank, got shape {w.shape}")
    E, N, K = w.shape
    if K % 256 != 0:
        raise ValueError(f"E4M8 SoA requires K divisible by 256, got K={K}")

    exps = ((w >> 7) & 0xFF).astype(np.uint8)
    counts = np.bincount(exps.ravel(), minlength=256)
    top15 = np.argsort(counts)[::-1][:15].astype(np.uint8)
    lut = np.zeros(16, dtype=np.uint32)
    lut[1:] = top15.astype(np.uint32) << 23

    inv = np.zeros(256, dtype=np.uint8)
    for idx, exp_val in enumerate(top15, start=1):
        inv[int(exp_val)] = idx

    codes = inv[exps]
    esc_mask = codes == 0
    smb = (((w >> 8) & 0x80) | (w & 0x7F)).astype(np.uint8)
    smb[esc_mask] = 0
    nib = (codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)).astype(np.uint8)

    n_blk = K // 256
    s_u32 = smb.view(np.uint32).reshape(E, N, n_blk, 64)
    nb_u32 = nib.view(np.uint32).reshape(E, N, n_blk, 32)
    packed = np.ascontiguousarray(np.concatenate([s_u32, nb_u32], axis=3))

    flat_mask = esc_mask.reshape(E * N, K)
    er, ec = np.nonzero(flat_mask)
    n_esc = int(len(ec))
    rc = np.bincount(er, minlength=E * N).astype(np.uint32)
    row_ptr = np.zeros(E * N + 1, dtype=np.uint32)
    np.cumsum(rc, out=row_ptr[1:])
    esc_col = ec.astype(np.uint16) if n_esc else np.zeros(1, dtype=np.uint16)
    esc_val = w.reshape(E * N, K)[er, ec].astype(np.uint16) if n_esc else np.zeros(1, dtype=np.uint16)

    return E4M8PackedMoE(
        packed=packed,
        lut=lut,
        row_ptr=row_ptr,
        esc_col=esc_col,
        esc_val=esc_val,
        shape=(E, N, K),
        n_escapes=n_esc,
    )


def _get_linear_kernel(m_val: int, rows_per_sg: int, sgs_per_tg: int = 8):
    key = (m_val, rows_per_sg, sgs_per_tg)
    if key in _LINEAR_KERNEL_CACHE:
        return _LINEAR_KERNEL_CACHE[key]
    if mx is None:
        raise RuntimeError("MLX is required for Metal E4M8 execution")

    acc_decls = "\n".join(
        f"    float acc_{m}_{r} = 0.0f;" for m in range(m_val) for r in range(rows_per_sg)
    )
    x_loads = "\n".join(
        f"        uint4 xq{m} = xv[{m}u * (n_blk * 32u) + blk * 32u + lane];\n"
        f"        float x{m}_0 = as_type<float>(xq{m}.x << 16), x{m}_1 = as_type<float>(xq{m}.x & 0xFFFF0000u);\n"
        f"        float x{m}_2 = as_type<float>(xq{m}.y << 16), x{m}_3 = as_type<float>(xq{m}.y & 0xFFFF0000u);\n"
        f"        float x{m}_4 = as_type<float>(xq{m}.z << 16), x{m}_5 = as_type<float>(xq{m}.z & 0xFFFF0000u);\n"
        f"        float x{m}_6 = as_type<float>(xq{m}.w << 16), x{m}_7 = as_type<float>(xq{m}.w & 0xFFFF0000u);"
        for m in range(m_val)
    )
    row_blocks = []
    for r in range(rows_per_sg):
        fmas = "\n".join(
            f"            acc_{m}_{r} = fma(fw0, x{m}_0, acc_{m}_{r}); acc_{m}_{r} = fma(fw1, x{m}_1, acc_{m}_{r});\n"
            f"            acc_{m}_{r} = fma(fw2, x{m}_2, acc_{m}_{r}); acc_{m}_{r} = fma(fw3, x{m}_3, acc_{m}_{r});\n"
            f"            acc_{m}_{r} = fma(fw4, x{m}_4, acc_{m}_{r}); acc_{m}_{r} = fma(fw5, x{m}_5, acc_{m}_{r});\n"
            f"            acc_{m}_{r} = fma(fw6, x{m}_6, acc_{m}_{r}); acc_{m}_{r} = fma(fw7, x{m}_7, acc_{m}_{r});"
            for m in range(m_val)
        )
        guard = "" if r == 0 else f"if (row0 + {r}u < N) "
        row_blocks.append(
            f"""
        {guard}{{
            const device uint* bp = packed + (uint64_t(row0 + {r}u) * n_blk + blk) * 96u;
            uint2 s01 = ((const device uint2*)bp)[lane];
            uint s0 = s01.x, s1 = s01.y, nb = bp[64u + lane];
            float fw0 = as_type<float>(((s0 & 0x00000080u) << 24) | elut[ nb        & 0xFu] | ((s0 & 0x0000007Fu) << 16));
            float fw1 = as_type<float>(((s0 & 0x00008000u) << 16) | elut[(nb >>  4) & 0xFu] | ((s0 & 0x00007F00u) <<  8));
            float fw2 = as_type<float>(((s0 & 0x00800000u) <<  8) | elut[(nb >>  8) & 0xFu] | ((s0 & 0x007F0000u)      ));
            float fw3 = as_type<float>(((s0 & 0x80000000u)      ) | elut[(nb >> 12) & 0xFu] | ((s0 & 0x7F000000u) >>  8));
            float fw4 = as_type<float>(((s1 & 0x00000080u) << 24) | elut[(nb >> 16) & 0xFu] | ((s1 & 0x0000007Fu) << 16));
            float fw5 = as_type<float>(((s1 & 0x00008000u) << 16) | elut[(nb >> 20) & 0xFu] | ((s1 & 0x00007F00u) <<  8));
            float fw6 = as_type<float>(((s1 & 0x00800000u) <<  8) | elut[(nb >> 24) & 0xFu] | ((s1 & 0x007F0000u)      ));
            float fw7 = as_type<float>(((s1 & 0x80000000u)      ) | elut[(nb >> 28) & 0xFu] | ((s1 & 0x7F000000u) >>  8));
{fmas}
        }}"""
        )

    fix_blocks = []
    for r in range(rows_per_sg):
        esc_m = "\n".join(
            f"            acc_{m}_{r} = fma(wv, as_type<float>(uint(xs[{m}u * K + ec]) << 16), acc_{m}_{r});"
            for m in range(m_val)
        )
        stores = "\n".join(
            f"        {{ float tot = simd_sum(acc_{m}_{r}); if (lane == 0u) out[{m}u * N + row0 + {r}u] = bfloat16_t(tot); }}"
            for m in range(m_val)
        )
        fix_blocks.append(
            f"""
    if (row0 + {r}u < N) {{
        uint ea = row_ptr[row0 + {r}u], eb = row_ptr[row0 + {r+1}u];
        for (uint ei = ea + lane; ei < eb; ei += 32u) {{
            float wv = as_type<float>(uint(esc_val[ei]) << 16);
            uint ec = esc_col[ei];
{esc_m}
        }}
{stores}
    }}"""
        )

    src = f"""
    uint lane = thread_index_in_simdgroup;
    uint sgid = simdgroup_index_in_threadgroup;
    uint tgid = threadgroup_position_in_grid.x;
    uint tid  = thread_position_in_threadgroup.x;
    threadgroup uint elut[16];
    if (tid < 16u) elut[tid] = lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint N = dims[0], K = dims[1];
    uint row0 = (tgid * {sgs_per_tg}u + sgid) * {rows_per_sg}u;
    if (row0 >= N) return;
    uint n_blk = K >> 8;
    const device uint4* xv = (const device uint4*)x;
{acc_decls}
    for (uint blk = 0u; blk < n_blk; blk++) {{
{x_loads}
{"".join(row_blocks)}
    }}
    const device ushort* xs = (const device ushort*)x;
{"".join(fix_blocks)}
"""
    kern = mx.fast.metal_kernel(
        name=f"selenite_e4m8_linear_m{m_val}_r{rows_per_sg}_g{sgs_per_tg}",
        input_names=["x", "packed", "lut", "row_ptr", "esc_col", "esc_val", "dims"],
        output_names=["out"],
        source=src,
    )
    _LINEAR_KERNEL_CACHE[key] = kern
    return kern


_SRC_DECODE_2D = r"""
    uint lane = thread_index_in_simdgroup;
    uint sgid = simdgroup_index_in_threadgroup;
    uint tgid = threadgroup_position_in_grid.x;
    uint tid  = thread_position_in_threadgroup.x;
    threadgroup uint elut[16];
    if (tid < 16u) elut[tid] = lut[tid] >> 16;  // pre-shifted to bf16 bits [14:7]
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint N = dims[0], K = dims[1];
    uint row = tgid * 8u + sgid;
    if (row >= N) return;
    uint n_blk = K >> 8;
    device uint4* dst = (device uint4*)(out + uint64_t(row) * K);

    for (uint blk = 0u; blk < n_blk; blk++) {
        const device uint* bp = packed + (uint64_t(row) * n_blk + blk) * 96u;
        uint2 s01 = ((const device uint2*)bp)[lane];
        uint s0 = s01.x, s1 = s01.y, nb = bp[64u + lane];
        uint w0 = ((s0 & 0x00000080u) << 8) | elut[ nb        & 0xFu] | (s0 & 0x0000007Fu);
        uint w1 = ((s0 & 0x00008000u)     ) | elut[(nb >>  4) & 0xFu] | ((s0 >>  8) & 0x7Fu);
        uint w2 = ((s0 & 0x00800000u) >> 8) | elut[(nb >>  8) & 0xFu] | ((s0 >> 16) & 0x7Fu);
        uint w3 = ((s0 & 0x80000000u) >>16) | elut[(nb >> 12) & 0xFu] | ((s0 >> 24) & 0x7Fu);
        uint w4 = ((s1 & 0x00000080u) << 8) | elut[(nb >> 16) & 0xFu] | (s1 & 0x0000007Fu);
        uint w5 = ((s1 & 0x00008000u)     ) | elut[(nb >> 20) & 0xFu] | ((s1 >>  8) & 0x7Fu);
        uint w6 = ((s1 & 0x00800000u) >> 8) | elut[(nb >> 24) & 0xFu] | ((s1 >> 16) & 0x7Fu);
        uint w7 = ((s1 & 0x80000000u) >>16) | elut[(nb >> 28) & 0xFu] | ((s1 >> 24) & 0x7Fu);
        dst[blk * 32u + lane] = uint4(w0 | (w1 << 16), w2 | (w3 << 16), w4 | (w5 << 16), w6 | (w7 << 16));
    }
    uint ea = row_ptr[row], eb = row_ptr[row + 1u];
    device ushort* dst16 = (device ushort*)(out + uint64_t(row) * K);
    for (uint ei = ea + lane; ei < eb; ei += 32u) {
        dst16[esc_col[ei]] = esc_val[ei];
    }
"""


_SRC_MOE_GATE_UP_SILU = r"""
    uint lane = thread_index_in_simdgroup;
    uint sgid = simdgroup_index_in_threadgroup;
    uint tgid = threadgroup_position_in_grid.x;
    uint slot = threadgroup_position_in_grid.y;
    uint tid  = thread_position_in_threadgroup.x;

    threadgroup uint elut[16];
    if (tid < 16u) elut[tid] = lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint Nh = dims[0];
    uint K  = dims[1];
    uint exp_id = expert_ids[slot];

    uint r0 = (tgid * 8u + sgid) * 2u;
    if (r0 >= Nh) return;

    uint n_blk = K >> 8;
    const device uint4* xv = (const device uint4*)x;
    const device uint* exp_base = packed + (uint64_t(exp_id) * (2u * Nh)) * (n_blk * 96u);

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;

    #define ACC_U2(ROW_IDX, ACC) { \
        const device uint* bp = exp_base + ((ROW_IDX) * n_blk + blk) * 96u; \
        uint2 s01 = ((const device uint2*)bp)[lane]; \
        uint s0 = s01.x, s1 = s01.y, nb = bp[64u + lane]; \
        uint w0 = ((s0 & 0x00000080u) << 24) | elut[ nb        & 0xFu] | ((s0 & 0x0000007Fu) << 16); \
        uint w1 = ((s0 & 0x00008000u) << 16) | elut[(nb >>  4) & 0xFu] | ((s0 & 0x00007F00u) <<  8); \
        uint w2 = ((s0 & 0x00800000u) <<  8) | elut[(nb >>  8) & 0xFu] | ((s0 & 0x007F0000u)      ); \
        uint w3 = ((s0 & 0x80000000u)      ) | elut[(nb >> 12) & 0xFu] | ((s0 & 0x7F000000u) >>  8); \
        uint w4 = ((s1 & 0x00000080u) << 24) | elut[(nb >> 16) & 0xFu] | ((s1 & 0x0000007Fu) << 16); \
        uint w5 = ((s1 & 0x00008000u) << 16) | elut[(nb >> 20) & 0xFu] | ((s1 & 0x00007F00u) <<  8); \
        uint w6 = ((s1 & 0x00800000u) <<  8) | elut[(nb >> 24) & 0xFu] | ((s1 & 0x007F0000u)      ); \
        uint w7 = ((s1 & 0x80000000u)      ) | elut[(nb >> 28) & 0xFu] | ((s1 & 0x7F000000u) >>  8); \
        (ACC) = fma(as_type<float>(w0), x0, (ACC)); \
        (ACC) = fma(as_type<float>(w1), x1, (ACC)); \
        (ACC) = fma(as_type<float>(w2), x2, (ACC)); \
        (ACC) = fma(as_type<float>(w3), x3, (ACC)); \
        (ACC) = fma(as_type<float>(w4), x4, (ACC)); \
        (ACC) = fma(as_type<float>(w5), x5, (ACC)); \
        (ACC) = fma(as_type<float>(w6), x6, (ACC)); \
        (ACC) = fma(as_type<float>(w7), x7, (ACC)); \
    }

    for (uint blk = 0u; blk < n_blk; blk++) {
        uint4 xq = xv[blk * 32u + lane];
        float x0 = as_type<float>( xq.x        << 16);
        float x1 = as_type<float>( xq.x & 0xFFFF0000u);
        float x2 = as_type<float>( xq.y        << 16);
        float x3 = as_type<float>( xq.y & 0xFFFF0000u);
        float x4 = as_type<float>( xq.z        << 16);
        float x5 = as_type<float>( xq.z & 0xFFFF0000u);
        float x6 = as_type<float>( xq.w        << 16);
        float x7 = as_type<float>( xq.w & 0xFFFF0000u);

        ACC_U2(r0,      g0);
        ACC_U2(r0 + Nh, u0);
        if (r0 + 1u < Nh) {
            ACC_U2(r0 + 1u,      g1);
            ACC_U2(r0 + 1u + Nh, u1);
        }
    }
    #undef ACC_U2

    const device ushort* xs = (const device ushort*)x;
    uint ebase = exp_id * (2u * Nh);
    #define FIX_ESC(R_ABS, ACC) { \
        uint ea = row_ptr[(R_ABS)], eb = row_ptr[(R_ABS) + 1u]; \
        for (uint ei = ea + lane; ei < eb; ei += 32u) { \
            (ACC) = fma(as_type<float>(uint(esc_val[ei]) << 16), as_type<float>(uint(xs[esc_col[ei]]) << 16), (ACC)); \
        } \
    }
    FIX_ESC(ebase + r0,      g0);
    FIX_ESC(ebase + r0 + Nh, u0);
    float tg0 = simd_sum(g0), tu0 = simd_sum(u0);
    if (lane == 0u) {
        out[slot * Nh + r0] = bfloat16_t((tg0 / (1.0f + exp(-tg0))) * tu0);
    }
    if (r0 + 1u < Nh) {
        FIX_ESC(ebase + r0 + 1u,      g1);
        FIX_ESC(ebase + r0 + 1u + Nh, u1);
        float tg1 = simd_sum(g1), tu1 = simd_sum(u1);
        if (lane == 0u) {
            out[slot * Nh + r0 + 1u] = bfloat16_t((tg1 / (1.0f + exp(-tg1))) * tu1);
        }
    }
    #undef FIX_ESC
"""


_SRC_MOE_DOWN_REDUCE = r"""
    uint lane = thread_index_in_simdgroup;
    uint sgid = simdgroup_index_in_threadgroup;
    uint tgid = threadgroup_position_in_grid.x;
    uint tid  = thread_position_in_threadgroup.x;

    threadgroup uint elut[16];
    if (tid < 16u) elut[tid] = lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint N = dims[0];
    uint K = dims[1];
    uint n_slots = dims[2];

    uint row0 = (tgid * 8u + sgid) * 4u;
    if (row0 >= N) return;

    uint n_blk = K >> 8;
    float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f, out3 = 0.0f;

    #define ACC_D(R_OFF, ACC) { \
        const device uint* bp = exp_base + ((row0 + (R_OFF)) * n_blk + blk) * 96u; \
        uint2 s01 = ((const device uint2*)bp)[lane]; \
        uint s0 = s01.x, s1 = s01.y, nb = bp[64u + lane]; \
        uint w0 = ((s0 & 0x00000080u) << 24) | elut[ nb        & 0xFu] | ((s0 & 0x0000007Fu) << 16); \
        uint w1 = ((s0 & 0x00008000u) << 16) | elut[(nb >>  4) & 0xFu] | ((s0 & 0x00007F00u) <<  8); \
        uint w2 = ((s0 & 0x00800000u) <<  8) | elut[(nb >>  8) & 0xFu] | ((s0 & 0x007F0000u)      ); \
        uint w3 = ((s0 & 0x80000000u)      ) | elut[(nb >> 12) & 0xFu] | ((s0 & 0x7F000000u) >>  8); \
        uint w4 = ((s1 & 0x00000080u) << 24) | elut[(nb >> 16) & 0xFu] | ((s1 & 0x0000007Fu) << 16); \
        uint w5 = ((s1 & 0x00008000u) << 16) | elut[(nb >> 20) & 0xFu] | ((s1 & 0x00007F00u) <<  8); \
        uint w6 = ((s1 & 0x00800000u) <<  8) | elut[(nb >> 24) & 0xFu] | ((s1 & 0x007F0000u)      ); \
        uint w7 = ((s1 & 0x80000000u)      ) | elut[(nb >> 28) & 0xFu] | ((s1 & 0x7F000000u) >>  8); \
        (ACC) = fma(as_type<float>(w0), x0, (ACC)); \
        (ACC) = fma(as_type<float>(w1), x1, (ACC)); \
        (ACC) = fma(as_type<float>(w2), x2, (ACC)); \
        (ACC) = fma(as_type<float>(w3), x3, (ACC)); \
        (ACC) = fma(as_type<float>(w4), x4, (ACC)); \
        (ACC) = fma(as_type<float>(w5), x5, (ACC)); \
        (ACC) = fma(as_type<float>(w6), x6, (ACC)); \
        (ACC) = fma(as_type<float>(w7), x7, (ACC)); \
    }

    for (uint slot = 0u; slot < n_slots; slot++) {
        uint exp_id = expert_ids[slot];
        float rw = float(router_w[slot]);
        const device uint4* xv = (const device uint4*)(x + slot * K);
        const device ushort* xs = (const device ushort*)(x + slot * K);
        const device uint* exp_base = packed + (uint64_t(exp_id) * N) * (n_blk * 96u);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint blk = 0u; blk < n_blk; blk++) {
            uint4 xq = xv[blk * 32u + lane];
            float x0 = as_type<float>( xq.x        << 16);
            float x1 = as_type<float>( xq.x & 0xFFFF0000u);
            float x2 = as_type<float>( xq.y        << 16);
            float x3 = as_type<float>( xq.y & 0xFFFF0000u);
            float x4 = as_type<float>( xq.z        << 16);
            float x5 = as_type<float>( xq.z & 0xFFFF0000u);
            float x6 = as_type<float>( xq.w        << 16);
            float x7 = as_type<float>( xq.w & 0xFFFF0000u);
            ACC_D(0u, a0);
            if (row0 + 1u < N) ACC_D(1u, a1);
            if (row0 + 2u < N) ACC_D(2u, a2);
            if (row0 + 3u < N) ACC_D(3u, a3);
        }
        uint erow_base = exp_id * N + row0;
        #define FIX_D(R_OFF, A, O) { \
            if (row0 + (R_OFF) < N) { \
                uint ea = row_ptr[erow_base + (R_OFF)], eb = row_ptr[erow_base + (R_OFF) + 1u]; \
                for (uint ei = ea + lane; ei < eb; ei += 32u) { \
                    (A) = fma(as_type<float>(uint(esc_val[ei]) << 16), as_type<float>(uint(xs[esc_col[ei]]) << 16), (A)); \
                } \
                (O) = fma(rw, (A), (O)); \
            } \
        }
        FIX_D(0u, a0, out0); FIX_D(1u, a1, out1); FIX_D(2u, a2, out2); FIX_D(3u, a3, out3);
        #undef FIX_D
    }
    #undef ACC_D

    float t0 = simd_sum(out0), t1 = simd_sum(out1), t2 = simd_sum(out2), t3 = simd_sum(out3);
    if (lane == 0u) {
        out[row0] = bfloat16_t(t0);
        if (row0 + 1u < N) out[row0 + 1u] = bfloat16_t(t1);
        if (row0 + 2u < N) out[row0 + 2u] = bfloat16_t(t2);
        if (row0 + 3u < N) out[row0 + 3u] = bfloat16_t(t3);
    }
"""


def _get_decode_2d_kernel():
    if "decode_2d" not in _MOE_KERNELS:
        _MOE_KERNELS["decode_2d"] = mx.fast.metal_kernel(
            name="selenite_e4m8_decode_2d",
            input_names=["packed", "lut", "row_ptr", "esc_col", "esc_val", "dims"],
            output_names=["out"],
            source=_SRC_DECODE_2D,
        )
    return _MOE_KERNELS["decode_2d"]


def _get_moe_kernels():
    if "gate_up_silu" not in _MOE_KERNELS:
        _MOE_KERNELS["gate_up_silu"] = mx.fast.metal_kernel(
            name="selenite_e4m8_moe_gate_up_silu",
            input_names=["x", "packed", "lut", "row_ptr", "esc_col", "esc_val", "expert_ids", "dims"],
            output_names=["out"],
            source=_SRC_MOE_GATE_UP_SILU,
        )
        _MOE_KERNELS["down_reduce"] = mx.fast.metal_kernel(
            name="selenite_e4m8_moe_down_reduce",
            input_names=["x", "packed", "lut", "row_ptr", "esc_col", "esc_val", "expert_ids", "router_w", "dims"],
            output_names=["out"],
            source=_SRC_MOE_DOWN_REDUCE,
        )
    return _MOE_KERNELS["gate_up_silu"], _MOE_KERNELS["down_reduce"]


class E4M8LinearMLX:
    """Bit-exact E4M8 Metal Linear layer for MLX (M=1..4 fused GEMV + prefill decode)."""

    def __init__(self, p: E4M8PackedLinear, bias: Optional[object] = None) -> None:
        if mx is None:
            raise RuntimeError("MLX is required for E4M8LinearMLX")
        self.out_features, self.in_features = p.shape
        self.packed = mx.array(p.packed)
        self.lut = mx.array(p.lut)
        self.row_ptr = mx.array(p.row_ptr)
        self.esc_col = mx.array(p.esc_col)
        self.esc_val = mx.array(p.esc_val)
        self.dims = mx.array([self.out_features, self.in_features], dtype=mx.uint32)
        self.bias = bias

    def decode_bf16(self):
        """Materialize exact BF16 weight on GPU (used only for large-M prefill)."""
        k_dec = _get_decode_2d_kernel()
        n_tg = (self.out_features + 7) // 8
        return k_dec(
            inputs=[self.packed, self.lut, self.row_ptr, self.esc_col, self.esc_val, self.dims],
            template=[],
            grid=(n_tg * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(self.out_features, self.in_features)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def __call__(self, x):
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features)
        if x2d.dtype != mx.bfloat16:
            x2d = x2d.astype(mx.bfloat16)
        M = int(x2d.shape[0])
        if 1 <= M <= 4:
            rps = 4 if M == 1 else 2
            sgs = 8
            rows_tg = rps * sgs
            kern = _get_linear_kernel(M, rows_per_sg=rps, sgs_per_tg=sgs)
            n_tg = (self.out_features + rows_tg - 1) // rows_tg
            y = kern(
                inputs=[x2d, self.packed, self.lut, self.row_ptr, self.esc_col, self.esc_val, self.dims],
                template=[],
                grid=(n_tg * sgs * 32, 1, 1),
                threadgroup=(sgs * 32, 1, 1),
                output_shapes=[(M, self.out_features)],
                output_dtypes=[mx.bfloat16],
            )[0]
        else:
            w = self.decode_bf16()
            y = x2d @ w.T
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*orig_shape[:-1], self.out_features)


class E4M8MoE9MLX:
    """Bit-exact 2-launch Fused E4M8 MoE block (N routed + 1 shared expert)."""

    def __init__(self, gate_up: E4M8PackedMoE, down: E4M8PackedMoE) -> None:
        if mx is None:
            raise RuntimeError("MLX is required for E4M8MoE9MLX")
        E_gu, N_gu, K_gu = gate_up.shape
        E_dn, N_dn, K_dn = down.shape
        if E_gu != E_dn or N_gu != 2 * K_dn or K_gu != N_dn:
            raise ValueError(f"Incompatible MoE shapes: gate_up={gate_up.shape}, down={down.shape}")
        self.num_experts = E_gu
        self.hidden_size = K_gu
        self.intermediate_size = K_dn

        self.gu_packed = mx.array(gate_up.packed)
        self.gu_lut = mx.array(gate_up.lut)
        self.gu_rptr = mx.array(gate_up.row_ptr)
        self.gu_ecol = mx.array(gate_up.esc_col)
        self.gu_eval = mx.array(gate_up.esc_val)
        self.gu_dims = mx.array([self.intermediate_size, self.hidden_size], dtype=mx.uint32)

        self.dn_packed = mx.array(down.packed)
        self.dn_lut = mx.array(down.lut)
        self.dn_rptr = mx.array(down.row_ptr)
        self.dn_ecol = mx.array(down.esc_col)
        self.dn_eval = mx.array(down.esc_val)

    def __call__(self, x, expert_ids, router_weights):
        """Run fused 2-launch MoE for M=1 token: x=(1, K), expert_ids=(S,), router_weights=(S,)."""
        k_gu, k_dn = _get_moe_kernels()
        if x.dtype != mx.bfloat16:
            x = x.astype(mx.bfloat16)
        if router_weights.dtype != mx.bfloat16:
            router_weights = router_weights.astype(mx.bfloat16)
        if expert_ids.dtype != mx.uint32:
            expert_ids = expert_ids.astype(mx.uint32)
        n_slots = int(expert_ids.shape[0])
        dn_dims = mx.array([self.hidden_size, self.intermediate_size, n_slots], dtype=mx.uint32)

        h = k_gu(
            inputs=[
                x.reshape(1, self.hidden_size),
                self.gu_packed, self.gu_lut, self.gu_rptr, self.gu_ecol, self.gu_eval,
                expert_ids, self.gu_dims,
            ],
            template=[],
            grid=(((self.intermediate_size + 15) // 16) * 256, n_slots, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_slots, self.intermediate_size)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return k_dn(
            inputs=[
                h,
                self.dn_packed, self.dn_lut, self.dn_rptr, self.dn_ecol, self.dn_eval,
                expert_ids, router_weights, dn_dims,
            ],
            template=[],
            grid=(((self.hidden_size + 31) // 32) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, self.hidden_size)],
            output_dtypes=[mx.bfloat16],
        )[0]
