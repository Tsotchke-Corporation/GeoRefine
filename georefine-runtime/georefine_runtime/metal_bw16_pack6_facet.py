"""Fast Apple Silicon Metal/MLX kernels for Selenite-Facet BW16-Pack6 (~6.02 bpw).

Packs signed integer weight codes into coalesced 6-bit Structure-of-Arrays (SoA)
bitplanes (`p0`, `p1`, `p2` — 16 weights per 3 x uint32 = 6.000 bpw) with a CSR
sparse escape table (`esc_row_ptr`, `esc_col`, `esc_z`) for rare outliers outside
`[-31, 31]`, per-row or per-GSR64-group scales, optional Barnes-Wall Lambda_16
RM(1,4) parity masks (`cid`), and optional block-64 Walsh-Hadamard transforms.

Provides:
  - `pack_bw16_pack6_mlx`: Host/MLX packer with exact bit-layout parity to
    `vllm_facet_bw16_plugin.pack_bw16_pack6`.
  - `decode_bw16_pack6_cpu`: Exact CPU reference dequantizer to float32.
  - `metal_bw16_pack6_dequant`: Metal GPU dequantizer for large-M prefill.
  - `metal_bw16_pack6_linear`: Fused `mx.fast.metal_kernel` GEMV supporting
    `M = 1..4` (single-token decode & MTP multi-token weight reuse) with
    automatic Metal dequant + GEMM fallback for `M > 4`.
  - `BW16Pack6LinearMLX`: Stateful linear layer wrapper.
  - `benchmark_cold_dram_m2_ultra`: Cold-DRAM (>48 MB SLC ring) benchmark
    comparing BW16-Pack6 vs Dense MLX BF16.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import mlx.core as mx
except ImportError:  # pragma: no cover
    mx = None


# 32-entry RM(1,4) first-order Reed-Muller codeword masks (parity with glc_uni_core.c)
RM14_MASKS_U16 = np.array(
    [
        0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
        0xFF00, 0x55AA, 0x33CC, 0x9966, 0x0FF0, 0xA55A, 0xC33C, 0x6996,
        0xFFFF, 0x5555, 0x3333, 0x9999, 0x0F0F, 0xA5A5, 0xC3C3, 0x6969,
        0x00FF, 0xAA55, 0xCC33, 0x6699, 0xF00F, 0x5AA5, 0x3CC3, 0x9669,
    ],
    dtype=np.uint16,
)

_LINEAR_KERNEL_CACHE: Dict[Tuple[int, int, int, bool, bool, bool], object] = {}
_DEQUANT_KERNEL_CACHE: Dict[Tuple[bool, bool, bool], object] = {}
_FWHT64_MAT_CACHE: Dict[Tuple[bool, str], object] = {}


def _bitrev6(x: int) -> int:
    r = 0
    for _ in range(6):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r


_SEQUENCY_PERM_64 = [_bitrev6(j ^ (j >> 1)) for j in range(64)]


def _hadamard_64_np(sequency: bool = False) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]])
    h = (h / 8.0).astype(np.float32)
    if sequency:
        h = np.ascontiguousarray(h[:, _SEQUENCY_PERM_64])
    return h


def apply_fwht64_mlx(x: "mx.array", *, sequency: bool = False, transpose: bool = False) -> "mx.array":
    """Apply normalized 64x64 Walsh-Hadamard transform to the last dimension of `x`."""
    if mx is None:
        raise RuntimeError("MLX is required for apply_fwht64_mlx")
    d = int(x.shape[-1])
    if d % 64 != 0:
        raise ValueError(f"Last dimension must be divisible by 64 for FWHT-64, got {d}")
    dtype_key = str(x.dtype)
    key = (bool(sequency) and not bool(transpose), f"{sequency}_{transpose}_{dtype_key}")
    mat = _FWHT64_MAT_CACHE.get(key)
    if mat is None:
        h_np = _hadamard_64_np(sequency=sequency)
        if transpose:
            h_np = np.ascontiguousarray(h_np.T)
        mat = mx.array(h_np).astype(x.dtype)
        _FWHT64_MAT_CACHE[key] = mat
    orig_shape = x.shape
    return (x.reshape(*orig_shape[:-1], d // 64, 64) @ mat).reshape(orig_shape)


@dataclass
class BW16Pack6PackedMLX:
    """MLX/Metal-resident BW16-Pack6 packed representation of a 2D `(N, K)` weight matrix."""

    p0: object            # mx.array uint32 (N, K // 16)
    p1: object            # mx.array uint32 (N, K // 16)
    p2: object            # mx.array uint32 (N, K // 16)
    esc_row_ptr: object   # mx.array uint32 (N + 1,)
    esc_col: object       # mx.array uint16 (max(1, n_escapes),)
    esc_z: object         # mx.array int8   (max(1, n_escapes),)
    row_scale: object     # mx.array float32 (N,)
    dims: object          # mx.array uint32 (2,) = [N, K]
    shape: Tuple[int, int]
    n_escapes: int
    cid: Optional[object] = None          # mx.array uint8 (N, K // 16) for BW16 RM(1,4) parity
    group_scale: Optional[object] = None  # mx.array float32 (N, K // 64) for per-GSR64-group scale
    rm14_lut: Optional[object] = None     # mx.array uint16 (32,)
    fwht64: bool = False
    fwht64_sequency: bool = False

    @property
    def resident_bytes(self) -> int:
        nbytes = (
            int(self.p0.nbytes)
            + int(self.p1.nbytes)
            + int(self.p2.nbytes)
            + int(self.row_scale.nbytes)
        )
        if self.n_escapes > 0:
            nbytes += int(self.esc_row_ptr.nbytes) + int(self.esc_col.nbytes) + int(self.esc_z.nbytes)
        if self.cid is not None:
            nbytes += int(self.cid.nbytes)
        if self.group_scale is not None:
            nbytes += int(self.group_scale.nbytes)
        return nbytes

    @property
    def effective_bpw(self) -> float:
        N, K = self.shape
        return (self.resident_bytes * 8.0) / float(N * K)


def pack_bw16_pack6_mlx(
    z_codes: Union[np.ndarray, "mx.array"],
    scale: Union[float, np.ndarray, "mx.array"] = 1.0,
    *,
    cid: Optional[Union[np.ndarray, "mx.array"]] = None,
    delta: float = 1.0,
    fwht64: bool = False,
    fwht64_sequency: bool = False,
) -> BW16Pack6PackedMLX:
    """Pack integer `z_codes[N, K]` into Metal-friendly 6-bit SoA bitplanes + CSR escapes.

    Bit layout (16 codes per `(p0, p1, p2)` triple, exact parity with `vllm_facet_bw16_plugin.pack_bw16_pack6`):
      - Values in `[-31, 31]` are biased by `+32` into `[1, 63]`.
      - Outliers `|z| > 31` store `0` (`q = 32`) in the dense plane and are recorded in CSR
        `(esc_row_ptr, esc_col, esc_z)` as exact `int8` codes.

    Args:
        z_codes: 2D integer array of shape `(N, K)` with `K % 16 == 0` (values in `[-128, 127]`).
        scale: Scalar float (per-tensor), 1D `(N,)` per-row scale, or 2D `(N, K // 64)` per-group scale.
        cid: Optional `uint8[N, K // 16]` RM(1,4) codeword indices for full BW16 lattice parity
            `w = (2 * z + parity) * scale * delta`. When `None`, `w = z * scale * delta`.
        delta: Global scalar multiplier folded into `row_scale` or `group_scale`.
        fwht64: Whether to apply block-64 Walsh-Hadamard pre-transform to input activations.
        fwht64_sequency: Use sequency-ordered BiIP `H_ip` instead of Sylvester `H_64`.
    """
    if mx is None:
        raise RuntimeError("MLX is required for pack_bw16_pack6_mlx")

    z_np = np.ascontiguousarray(np.asarray(z_codes), dtype=np.int8)
    if z_np.ndim != 2:
        raise ValueError(f"Expected 2D z_codes, got shape {z_np.shape}")
    N, K = int(z_np.shape[0]), int(z_np.shape[1])
    if K % 16 != 0:
        raise ValueError(f"BW16-Pack6 requires K divisible by 16, got K={K}")
    if fwht64 and K % 64 != 0:
        raise ValueError(f"FWHT-64 requires K divisible by 64, got K={K}")

    esc_mask = (z_np < -31) | (z_np > 31)
    q = (np.where(esc_mask, 0, z_np).astype(np.int32) + 32).reshape(N, K // 16, 16).astype(np.uint32)

    p0 = np.ascontiguousarray(
        q[..., 0]
        | (q[..., 1] << 6)
        | (q[..., 2] << 12)
        | (q[..., 3] << 18)
        | (q[..., 4] << 24)
        | ((q[..., 5] & 3) << 30),
        dtype=np.uint32,
    )
    p1 = np.ascontiguousarray(
        (q[..., 5] >> 2)
        | (q[..., 6] << 4)
        | (q[..., 7] << 10)
        | (q[..., 8] << 16)
        | (q[..., 9] << 22)
        | ((q[..., 10] & 15) << 28),
        dtype=np.uint32,
    )
    p2 = np.ascontiguousarray(
        (q[..., 10] >> 4)
        | (q[..., 11] << 2)
        | (q[..., 12] << 8)
        | (q[..., 13] << 14)
        | (q[..., 14] << 20)
        | (q[..., 15] << 26),
        dtype=np.uint32,
    )

    rows, cols = np.nonzero(esc_mask)
    n_esc = int(rows.size)
    esc_row_ptr = np.zeros(N + 1, dtype=np.uint32)
    if n_esc > 0:
        counts = np.bincount(rows, minlength=N).astype(np.uint32)
        np.cumsum(counts, out=esc_row_ptr[1:])
        esc_col = np.ascontiguousarray(cols, dtype=np.uint16)
        esc_z = np.ascontiguousarray(z_np[rows, cols], dtype=np.int8)
    else:
        esc_col = np.zeros(1, dtype=np.uint16)
        esc_z = np.zeros(1, dtype=np.int8)

    scale_arr = np.asarray(scale, dtype=np.float32)
    group_scale_mx = None
    if scale_arr.ndim == 0:
        row_scale_np = np.full((N,), float(scale_arr) * float(delta), dtype=np.float32)
    elif scale_arr.ndim == 1:
        if scale_arr.shape[0] != N:
            raise ValueError(f"1D row scale length {scale_arr.shape[0]} != N={N}")
        row_scale_np = np.ascontiguousarray(scale_arr * np.float32(delta), dtype=np.float32)
    elif scale_arr.ndim == 2:
        if K % 64 != 0 or scale_arr.shape != (N, K // 64):
            raise ValueError(f"2D group scale must have shape {(N, K // 64)}, got {scale_arr.shape}")
        row_scale_np = np.ones((N,), dtype=np.float32)
        group_scale_mx = mx.array(np.ascontiguousarray(scale_arr * np.float32(delta), dtype=np.float32))
    else:
        raise ValueError(f"Unsupported scale ndim={scale_arr.ndim}")

    cid_mx = None
    rm14_mx = None
    if cid is not None:
        cid_np = np.ascontiguousarray(np.asarray(cid), dtype=np.uint8)
        if cid_np.shape != (N, K // 16):
            raise ValueError(f"cid must have shape {(N, K // 16)}, got {cid_np.shape}")
        cid_mx = mx.array(cid_np)
        rm14_mx = mx.array(RM14_MASKS_U16)

    return BW16Pack6PackedMLX(
        p0=mx.array(p0),
        p1=mx.array(p1),
        p2=mx.array(p2),
        esc_row_ptr=mx.array(esc_row_ptr),
        esc_col=mx.array(esc_col),
        esc_z=mx.array(esc_z),
        row_scale=mx.array(row_scale_np),
        dims=mx.array([N, K], dtype=mx.uint32),
        shape=(N, K),
        n_escapes=n_esc,
        cid=cid_mx,
        group_scale=group_scale_mx,
        rm14_lut=rm14_mx,
        fwht64=bool(fwht64),
        fwht64_sequency=bool(fwht64_sequency),
    )


def decode_bw16_pack6_cpu(packed: BW16Pack6PackedMLX) -> np.ndarray:
    """Exact CPU reference dequantizer returning `float32[N, K]`."""
    N, K = packed.shape
    p0 = np.asarray(packed.p0, dtype=np.uint32)
    p1 = np.asarray(packed.p1, dtype=np.uint32)
    p2 = np.asarray(packed.p2, dtype=np.uint32)

    q = np.empty((N, K // 16, 16), dtype=np.uint32)
    q[..., 0] = p0 & 63
    q[..., 1] = (p0 >> 6) & 63
    q[..., 2] = (p0 >> 12) & 63
    q[..., 3] = (p0 >> 18) & 63
    q[..., 4] = (p0 >> 24) & 63
    q[..., 5] = (p0 >> 30) | ((p1 & 15) << 2)
    q[..., 6] = (p1 >> 4) & 63
    q[..., 7] = (p1 >> 10) & 63
    q[..., 8] = (p1 >> 16) & 63
    q[..., 9] = (p1 >> 22) & 63
    q[..., 10] = (p1 >> 28) | ((p2 & 3) << 4)
    q[..., 11] = (p2 >> 2) & 63
    q[..., 12] = (p2 >> 8) & 63
    q[..., 13] = (p2 >> 14) & 63
    q[..., 14] = (p2 >> 20) & 63
    q[..., 15] = p2 >> 26

    z = (q.astype(np.int32) - 32).reshape(N, K)
    if packed.n_escapes > 0:
        rptr = np.asarray(packed.esc_row_ptr, dtype=np.uint32)
        ecol = np.asarray(packed.esc_col, dtype=np.uint16)
        ez = np.asarray(packed.esc_z, dtype=np.int8)
        for r in range(N):
            a, b = int(rptr[r]), int(rptr[r + 1])
            if a < b:
                z[r, ecol[a:b]] = ez[a:b].astype(np.int32)

    if packed.cid is not None:
        cid_np = np.asarray(packed.cid, dtype=np.uint8) & 31
        masks = RM14_MASKS_U16[cid_np]  # (N, K // 16)
        shifts = np.arange(16, dtype=np.uint16)
        parity = ((masks[..., None] >> shifts) & 1).reshape(N, K).astype(np.float32)
        w = 2.0 * z.astype(np.float32) + parity
    else:
        w = z.astype(np.float32)

    if packed.group_scale is not None:
        gs = np.asarray(packed.group_scale, dtype=np.float32)
        w = (w.reshape(N, K // 64, 64) * gs[..., None]).reshape(N, K)
    else:
        rs = np.asarray(packed.row_scale, dtype=np.float32)
        w = w * rs[:, None]
    return w


def _build_x_loads(m_val: int, act_is_f32: bool, compute_sum_x: bool) -> str:
    lines = []
    for m in range(m_val):
        if act_is_f32:
            lines.append(
                f"        float4 xa{m} = xv[{m}u * (n_g16 * 4u) + g * 4u + 0u];\n"
                f"        float4 xb{m} = xv[{m}u * (n_g16 * 4u) + g * 4u + 1u];\n"
                f"        float4 xc{m} = xv[{m}u * (n_g16 * 4u) + g * 4u + 2u];\n"
                f"        float4 xd{m} = xv[{m}u * (n_g16 * 4u) + g * 4u + 3u];\n"
                f"        float x{m}_0 = xa{m}.x, x{m}_1 = xa{m}.y, x{m}_2 = xa{m}.z, x{m}_3 = xa{m}.w;\n"
                f"        float x{m}_4 = xb{m}.x, x{m}_5 = xb{m}.y, x{m}_6 = xb{m}.z, x{m}_7 = xb{m}.w;\n"
                f"        float x{m}_8 = xc{m}.x, x{m}_9 = xc{m}.y, x{m}_10 = xc{m}.z, x{m}_11 = xc{m}.w;\n"
                f"        float x{m}_12 = xd{m}.x, x{m}_13 = xd{m}.y, x{m}_14 = xd{m}.z, x{m}_15 = xd{m}.w;"
            )
        else:
            lines.append(
                f"        uint4 xq{m}_a = xv[{m}u * (n_g16 * 2u) + g * 2u + 0u];\n"
                f"        uint4 xq{m}_b = xv[{m}u * (n_g16 * 2u) + g * 2u + 1u];\n"
                f"        float x{m}_0  = as_type<float>(xq{m}_a.x << 16), x{m}_1  = as_type<float>(xq{m}_a.x & 0xFFFF0000u);\n"
                f"        float x{m}_2  = as_type<float>(xq{m}_a.y << 16), x{m}_3  = as_type<float>(xq{m}_a.y & 0xFFFF0000u);\n"
                f"        float x{m}_4  = as_type<float>(xq{m}_a.z << 16), x{m}_5  = as_type<float>(xq{m}_a.z & 0xFFFF0000u);\n"
                f"        float x{m}_6  = as_type<float>(xq{m}_a.w << 16), x{m}_7  = as_type<float>(xq{m}_a.w & 0xFFFF0000u);\n"
                f"        float x{m}_8  = as_type<float>(xq{m}_b.x << 16), x{m}_9  = as_type<float>(xq{m}_b.x & 0xFFFF0000u);\n"
                f"        float x{m}_10 = as_type<float>(xq{m}_b.y << 16), x{m}_11 = as_type<float>(xq{m}_b.y & 0xFFFF0000u);\n"
                f"        float x{m}_12 = as_type<float>(xq{m}_b.z << 16), x{m}_13 = as_type<float>(xq{m}_b.z & 0xFFFF0000u);\n"
                f"        float x{m}_14 = as_type<float>(xq{m}_b.w << 16), x{m}_15 = as_type<float>(xq{m}_b.w & 0xFFFF0000u);"
            )
        if compute_sum_x:
            lines.append(
                f"        sum_x_{m} += ((x{m}_0 + x{m}_1) + (x{m}_2 + x{m}_3)) + ((x{m}_4 + x{m}_5) + (x{m}_6 + x{m}_7))\n"
                f"                   + ((x{m}_8 + x{m}_9) + (x{m}_10 + x{m}_11)) + ((x{m}_12 + x{m}_13) + (x{m}_14 + x{m}_15));"
            )
    return "\n".join(lines)


def _get_linear_kernel(
    m_val: int,
    rows_per_sg: int,
    sgs_per_tg: int,
    act_is_f32: bool,
    has_cid: bool,
    has_group_scale: bool,
):
    key = (m_val, rows_per_sg, sgs_per_tg, act_is_f32, has_cid, has_group_scale)
    if key in _LINEAR_KERNEL_CACHE:
        return _LINEAR_KERNEL_CACHE[key]
    if mx is None:
        raise RuntimeError("MLX is required for Metal BW16-Pack6 execution")

    use_sum_x_trick = (not has_group_scale) and (not has_cid)

    acc_decls = "\n".join(
        f"    float acc_{m}_{r} = 0.0f;" for m in range(m_val) for r in range(rows_per_sg)
    )
    sum_x_decls = (
        "\n".join(f"    float sum_x_{m} = 0.0f;" for m in range(m_val))
        if use_sum_x_trick
        else ""
    )

    rm14_setup = ""
    if has_cid:
        rm14_setup = """
    threadgroup ushort tg_rm14[32];
    if (tid < 32u) tg_rm14[tid] = rm14_lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""

    x_ptr_decl = (
        "    const device float4* xv = (const device float4*)x;\n"
        "    const device float*  xs = (const device float*)x;"
        if act_is_f32
        else "    const device uint4*  xv = (const device uint4*)x;\n"
        "    const device ushort* xs = (const device ushort*)x;"
    )

    if use_sum_x_trick:
        # Pipelined low-register-pressure fast path:
        # 1) Issue all (p0, p1, p2) loads for all rows_per_sg rows up front for MLP.
        # 2) Process columns 0..7 (Half A) then 8..15 (Half B) so x registers stay <= 32 even at M=4.
        w_loads = []
        for r in range(rows_per_sg):
            if r == 0:
                w_loads.append(
                    "        uint64_t off_0 = uint64_t(row0) * n_g16 + g;\n"
                    "        uint w0_0 = p0[off_0], w1_0 = p1[off_0], w2_0 = p2[off_0];"
                )
            else:
                w_loads.append(
                    f"        uint w0_{r} = 0u, w1_{r} = 0u, w2_{r} = 0u;\n"
                    f"        if (row0 + {r}u < N) {{\n"
                    f"            uint64_t off_{r} = uint64_t(row0 + {r}u) * n_g16 + g;\n"
                    f"            w0_{r} = p0[off_{r}]; w1_{r} = p1[off_{r}]; w2_{r} = p2[off_{r}];\n"
                    f"        }}"
                )

        xa_loads = []
        xb_loads = []
        for m in range(m_val):
            if act_is_f32:
                xa_loads.append(
                    f"        float4 xa{m}_0 = xv[{m}u * (n_g16 * 4u) + g * 4u + 0u];\n"
                    f"        float4 xa{m}_1 = xv[{m}u * (n_g16 * 4u) + g * 4u + 1u];\n"
                    f"        float x{m}_0 = xa{m}_0.x, x{m}_1 = xa{m}_0.y, x{m}_2 = xa{m}_0.z, x{m}_3 = xa{m}_0.w;\n"
                    f"        float x{m}_4 = xa{m}_1.x, x{m}_5 = xa{m}_1.y, x{m}_6 = xa{m}_1.z, x{m}_7 = xa{m}_1.w;\n"
                    f"        sum_x_{m} += ((x{m}_0 + x{m}_1) + (x{m}_2 + x{m}_3)) + ((x{m}_4 + x{m}_5) + (x{m}_6 + x{m}_7));"
                )
                xb_loads.append(
                    f"        float4 xb{m}_0 = xv[{m}u * (n_g16 * 4u) + g * 4u + 2u];\n"
                    f"        float4 xb{m}_1 = xv[{m}u * (n_g16 * 4u) + g * 4u + 3u];\n"
                    f"        float x{m}_8  = xb{m}_0.x, x{m}_9  = xb{m}_0.y, x{m}_10 = xb{m}_0.z, x{m}_11 = xb{m}_0.w;\n"
                    f"        float x{m}_12 = xb{m}_1.x, x{m}_13 = xb{m}_1.y, x{m}_14 = xb{m}_1.z, x{m}_15 = xb{m}_1.w;\n"
                    f"        sum_x_{m} += ((x{m}_8 + x{m}_9) + (x{m}_10 + x{m}_11)) + ((x{m}_12 + x{m}_13) + (x{m}_14 + x{m}_15));"
                )
            else:
                xa_loads.append(
                    f"        uint4 xq{m}_a = xv[{m}u * (n_g16 * 2u) + g * 2u + 0u];\n"
                    f"        float x{m}_0 = as_type<float>(xq{m}_a.x << 16), x{m}_1 = as_type<float>(xq{m}_a.x & 0xFFFF0000u);\n"
                    f"        float x{m}_2 = as_type<float>(xq{m}_a.y << 16), x{m}_3 = as_type<float>(xq{m}_a.y & 0xFFFF0000u);\n"
                    f"        float x{m}_4 = as_type<float>(xq{m}_a.z << 16), x{m}_5 = as_type<float>(xq{m}_a.z & 0xFFFF0000u);\n"
                    f"        float x{m}_6 = as_type<float>(xq{m}_a.w << 16), x{m}_7 = as_type<float>(xq{m}_a.w & 0xFFFF0000u);\n"
                    f"        sum_x_{m} += ((x{m}_0 + x{m}_1) + (x{m}_2 + x{m}_3)) + ((x{m}_4 + x{m}_5) + (x{m}_6 + x{m}_7));"
                )
                xb_loads.append(
                    f"        uint4 xq{m}_b = xv[{m}u * (n_g16 * 2u) + g * 2u + 1u];\n"
                    f"        float x{m}_8  = as_type<float>(xq{m}_b.x << 16), x{m}_9  = as_type<float>(xq{m}_b.x & 0xFFFF0000u);\n"
                    f"        float x{m}_10 = as_type<float>(xq{m}_b.y << 16), x{m}_11 = as_type<float>(xq{m}_b.y & 0xFFFF0000u);\n"
                    f"        float x{m}_12 = as_type<float>(xq{m}_b.z << 16), x{m}_13 = as_type<float>(xq{m}_b.z & 0xFFFF0000u);\n"
                    f"        float x{m}_14 = as_type<float>(xq{m}_b.w << 16), x{m}_15 = as_type<float>(xq{m}_b.w & 0xFFFF0000u);\n"
                    f"        sum_x_{m} += ((x{m}_8 + x{m}_9) + (x{m}_10 + x{m}_11)) + ((x{m}_12 + x{m}_13) + (x{m}_14 + x{m}_15));"
                )

        half_a_rows = []
        half_b_rows = []
        for r in range(rows_per_sg):
            fmas_a = "\n".join(
                f"            acc_{m}_{r} = fma(fq0, x{m}_0, acc_{m}_{r}); acc_{m}_{r} = fma(fq1, x{m}_1, acc_{m}_{r});\n"
                f"            acc_{m}_{r} = fma(fq2, x{m}_2, acc_{m}_{r}); acc_{m}_{r} = fma(fq3, x{m}_3, acc_{m}_{r});\n"
                f"            acc_{m}_{r} = fma(fq4, x{m}_4, acc_{m}_{r}); acc_{m}_{r} = fma(fq5, x{m}_5, acc_{m}_{r});\n"
                f"            acc_{m}_{r} = fma(fq6, x{m}_6, acc_{m}_{r}); acc_{m}_{r} = fma(fq7, x{m}_7, acc_{m}_{r});"
                for m in range(m_val)
            )
            fmas_b = "\n".join(
                f"            acc_{m}_{r} = fma(fq8,  x{m}_8,  acc_{m}_{r}); acc_{m}_{r} = fma(fq9,  x{m}_9,  acc_{m}_{r});\n"
                f"            acc_{m}_{r} = fma(fq10, x{m}_10, acc_{m}_{r}); acc_{m}_{r} = fma(fq11, x{m}_11, acc_{m}_{r});\n"
                f"            acc_{m}_{r} = fma(fq12, x{m}_12, acc_{m}_{r}); acc_{m}_{r} = fma(fq13, x{m}_13, acc_{m}_{r});\n"
                f"            acc_{m}_{r} = fma(fq14, x{m}_14, acc_{m}_{r}); acc_{m}_{r} = fma(fq15, x{m}_15, acc_{m}_{r});"
                for m in range(m_val)
            )
            half_a_rows.append(
                f"        {{\n"
                f"            float fq0 = float( w0_{r}        & 63u); float fq1 = float((w0_{r} >>  6) & 63u);\n"
                f"            float fq2 = float((w0_{r} >> 12) & 63u); float fq3 = float((w0_{r} >> 18) & 63u);\n"
                f"            float fq4 = float((w0_{r} >> 24) & 63u); float fq5 = float((w0_{r} >> 30) | ((w1_{r} & 15u) << 2));\n"
                f"            float fq6 = float((w1_{r} >>  4) & 63u); float fq7 = float((w1_{r} >> 10) & 63u);\n"
                f"{fmas_a}\n"
                f"        }}"
            )
            half_b_rows.append(
                f"        {{\n"
                f"            float fq8  = float((w1_{r} >> 16) & 63u); float fq9  = float((w1_{r} >> 22) & 63u);\n"
                f"            float fq10 = float((w1_{r} >> 28) | ((w2_{r} & 3u) << 4));\n"
                f"            float fq11 = float((w2_{r} >>  2) & 63u); float fq12 = float((w2_{r} >>  8) & 63u);\n"
                f"            float fq13 = float((w2_{r} >> 14) & 63u); float fq14 = float((w2_{r} >> 20) & 63u);\n"
                f"            float fq15 = float((w2_{r} >> 26));\n"
                f"{fmas_b}\n"
                f"        }}"
            )

        loop_body = (
            "\n".join(w_loads)
            + "\n        {\n"
            + "\n".join(xa_loads)
            + "\n"
            + "\n".join(half_a_rows)
            + "\n        }\n        {\n"
            + "\n".join(xb_loads)
            + "\n"
            + "\n".join(half_b_rows)
            + "\n        }"
        )
    else:
        x_loads = _build_x_loads(m_val, act_is_f32=act_is_f32, compute_sum_x=False)
        row_blocks = []
        for r in range(rows_per_sg):
            guard = "" if r == 0 else f"if (row0 + {r}u < N) "
            gs_expr = (
                f"float gs = group_scale[uint64_t(row0 + {r}u) * n_g64 + (g >> 2)];"
                if has_group_scale
                else "float gs = 1.0f;"
            )
            if has_cid:
                mask_expr = f"uint mask = uint(tg_rm14[cid[off] & 31u]);"
                w_defs = "\n".join(
                    f"            float fw{i} = fma(2.0f, float(int(q{i}) - 32), float((mask >> {i}) & 1u));"
                    for i in range(16)
                )
            else:
                mask_expr = ""
                w_defs = "\n".join(
                    f"            float fw{i} = float(int(q{i}) - 32);"
                    for i in range(16)
                )
            extra_unpack = f"            {gs_expr}\n            {mask_expr}\n{w_defs}\n"
            fma_lines = []
            for m in range(m_val):
                fma_lines.append(
                    f"            float dp_{m} = 0.0f;\n"
                    f"            dp_{m} = fma(fw0,  x{m}_0,  dp_{m}); dp_{m} = fma(fw1,  x{m}_1,  dp_{m});\n"
                    f"            dp_{m} = fma(fw2,  x{m}_2,  dp_{m}); dp_{m} = fma(fw3,  x{m}_3,  dp_{m});\n"
                    f"            dp_{m} = fma(fw4,  x{m}_4,  dp_{m}); dp_{m} = fma(fw5,  x{m}_5,  dp_{m});\n"
                    f"            dp_{m} = fma(fw6,  x{m}_6,  dp_{m}); dp_{m} = fma(fw7,  x{m}_7,  dp_{m});\n"
                    f"            dp_{m} = fma(fw8,  x{m}_8,  dp_{m}); dp_{m} = fma(fw9,  x{m}_9,  dp_{m});\n"
                    f"            dp_{m} = fma(fw10, x{m}_10, dp_{m}); dp_{m} = fma(fw11, x{m}_11, dp_{m});\n"
                    f"            dp_{m} = fma(fw12, x{m}_12, dp_{m}); dp_{m} = fma(fw13, x{m}_13, dp_{m});\n"
                    f"            dp_{m} = fma(fw14, x{m}_14, dp_{m}); dp_{m} = fma(fw15, x{m}_15, dp_{m});\n"
                    f"            acc_{m}_{r} = fma(dp_{m}, gs, acc_{m}_{r});"
                )
            fmas = "\n".join(fma_lines)

            row_blocks.append(
                f"""
        {guard}{{
            uint64_t off = uint64_t(row0 + {r}u) * n_g16 + g;
            uint w0 = p0[off];
            uint w1 = p1[off];
            uint w2 = p2[off];
            uint q0  =  w0        & 63u;
            uint q1  = (w0 >>  6) & 63u;
            uint q2  = (w0 >> 12) & 63u;
            uint q3  = (w0 >> 18) & 63u;
            uint q4  = (w0 >> 24) & 63u;
            uint q5  = (w0 >> 30) | ((w1 & 15u) << 2);
            uint q6  = (w1 >>  4) & 63u;
            uint q7  = (w1 >> 10) & 63u;
            uint q8  = (w1 >> 16) & 63u;
            uint q9  = (w1 >> 22) & 63u;
            uint q10 = (w1 >> 28) | ((w2 &  3u) << 4);
            uint q11 = (w2 >>  2) & 63u;
            uint q12 = (w2 >>  8) & 63u;
            uint q13 = (w2 >> 14) & 63u;
            uint q14 = (w2 >> 20) & 63u;
            uint q15 = (w2 >> 26);
{extra_unpack}{fmas}
        }}"""
            )
        loop_body = x_loads + "\n" + "".join(row_blocks)

    fix_blocks = []
    esc_mult = "2.0f" if has_cid else "1.0f"
    for r in range(rows_per_sg):
        bias_adj = (
            "\n".join(
                f"        acc_{m}_{r} = fma(-32.0f, sum_x_{m}, acc_{m}_{r});"
                for m in range(m_val)
            )
            if use_sum_x_trick
            else ""
        )
        esc_gs = (
            f"float egs = group_scale[uint64_t(row0 + {r}u) * n_g64 + (ec >> 6)];"
            if has_group_scale
            else "float egs = 1.0f;"
        )
        esc_m = "\n".join(
            (
                f"            acc_{m}_{r} = fma(wv, xs[{m}u * K + ec], acc_{m}_{r});"
                if act_is_f32
                else f"            acc_{m}_{r} = fma(wv, as_type<float>(uint(xs[{m}u * K + ec]) << 16), acc_{m}_{r});"
            )
            for m in range(m_val)
        )
        out_cast = (
            "tot" if act_is_f32 else "bfloat16_t(tot)"
        )
        rs_mul = "" if has_group_scale else " * rs"
        stores = "\n".join(
            f"        {{ float tot = simd_sum(acc_{m}_{r}){rs_mul}; if (lane == 0u) out[{m}u * N + row0 + {r}u] = {out_cast}; }}"
            for m in range(m_val)
        )
        rs_load = "" if has_group_scale else f"        float rs = row_scale[row0 + {r}u];\n"
        fix_blocks.append(
            f"""
    if (row0 + {r}u < N) {{
{bias_adj}
        uint ea = esc_row_ptr[row0 + {r}u], eb = esc_row_ptr[row0 + {r + 1}u];
        for (uint ei = ea + lane; ei < eb; ei += 32u) {{
            uint ec = uint(esc_col[ei]);
            {esc_gs}
            float wv = float(esc_z[ei]) * {esc_mult} * egs;
{esc_m}
        }}
{rs_load}{stores}
    }}"""
        )

    input_names = ["x", "p0", "p1", "p2", "esc_row_ptr", "esc_col", "esc_z", "row_scale", "dims"]
    if has_cid:
        input_names.extend(["cid", "rm14_lut"])
    if has_group_scale:
        input_names.append("group_scale")

    n_g64_decl = "    uint n_g64 = K >> 6;\n" if has_group_scale else ""
    src = f"""
    uint lane = thread_index_in_simdgroup;
    uint sgid = simdgroup_index_in_threadgroup;
    uint tgid = threadgroup_position_in_grid.x;
    uint tid  = thread_position_in_threadgroup.x;
{rm14_setup}
    uint N = dims[0], K = dims[1];
    uint row0 = (tgid * {sgs_per_tg}u + sgid) * {rows_per_sg}u;
    if (row0 >= N) return;
    uint n_g16 = K >> 4;
{n_g64_decl}{x_ptr_decl}
{acc_decls}
{sum_x_decls}
    for (uint g = lane; g < n_g16; g += 32u) {{
{loop_body}
    }}
{"".join(fix_blocks)}
"""
    kern_name = (
        f"georefine_bw16_pack6_m{m_val}_r{rows_per_sg}_g{sgs_per_tg}"
        f"_{'f32' if act_is_f32 else 'bf16'}"
        f"{'_cid' if has_cid else ''}"
        f"{'_gs' if has_group_scale else ''}"
    )
    kern = mx.fast.metal_kernel(
        name=kern_name,
        input_names=input_names,
        output_names=["out"],
        source=src,
    )
    _LINEAR_KERNEL_CACHE[key] = kern
    return kern


def _get_dequant_kernel(out_is_f32: bool, has_cid: bool, has_group_scale: bool):
    key = (out_is_f32, has_cid, has_group_scale)
    if key in _DEQUANT_KERNEL_CACHE:
        return _DEQUANT_KERNEL_CACHE[key]
    if mx is None:
        raise RuntimeError("MLX is required for Metal BW16-Pack6 dequant")

    rm14_setup = ""
    if has_cid:
        rm14_setup = """
    threadgroup ushort tg_rm14[32];
    if (tid < 32u) tg_rm14[tid] = rm14_lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
    gs_expr = (
        "float sc = group_scale[uint64_t(row) * n_g64 + (g >> 2)];"
        if has_group_scale
        else "float sc = rs;"
    )
    if has_cid:
        mask_expr = "uint mask = uint(tg_rm14[cid[off] & 31u]);"
        w_store_lines = "\n".join(
            f"        dst[base + {i}u] = {'(fma(2.0f, float(int(q' + str(i) + ') - 32), float((mask >> ' + str(i) + ') & 1u)) * sc)' if out_is_f32 else 'bfloat16_t(fma(2.0f, float(int(q' + str(i) + ') - 32), float((mask >> ' + str(i) + ') & 1u)) * sc)'};"
            for i in range(16)
        )
        esc_fix = (
            "float par = float((uint(tg_rm14[cid[uint64_t(row) * n_g16 + (ec >> 4)] & 31u]) >> (ec & 15u)) & 1u);\n"
            "        float ev = fma(2.0f, float(esc_z[ei]), par) * esc_sc;"
        )
    else:
        mask_expr = ""
        w_store_lines = "\n".join(
            f"        dst[base + {i}u] = {'(float(int(q' + str(i) + ') - 32) * sc)' if out_is_f32 else 'bfloat16_t(float(int(q' + str(i) + ') - 32) * sc)'};"
            for i in range(16)
        )
        esc_fix = "float ev = float(esc_z[ei]) * esc_sc;"

    esc_sc_expr = (
        "float esc_sc = group_scale[uint64_t(row) * n_g64 + (ec >> 6)];"
        if has_group_scale
        else "float esc_sc = rs;"
    )
    esc_store = "dst[ec] = ev;" if out_is_f32 else "dst[ec] = bfloat16_t(ev);"
    dst_type = "device float*" if out_is_f32 else "device bfloat16_t*"
    n_g64_decl = "    uint n_g64 = K >> 6;\n" if has_group_scale else ""

    src = f"""
    uint lane = thread_index_in_simdgroup;
    uint sgid = simdgroup_index_in_threadgroup;
    uint tgid = threadgroup_position_in_grid.x;
    uint tid  = thread_position_in_threadgroup.x;
{rm14_setup}
    uint N = dims[0], K = dims[1];
    uint row = tgid * 8u + sgid;
    if (row >= N) return;
    uint n_g16 = K >> 4;
{n_g64_decl}    float rs = row_scale[row];
    {dst_type} dst = ({dst_type})(out + uint64_t(row) * K);

    for (uint g = lane; g < n_g16; g += 32u) {{
        uint64_t off = uint64_t(row) * n_g16 + g;
        uint w0 = p0[off];
        uint w1 = p1[off];
        uint w2 = p2[off];
        uint q0  =  w0        & 63u;
        uint q1  = (w0 >>  6) & 63u;
        uint q2  = (w0 >> 12) & 63u;
        uint q3  = (w0 >> 18) & 63u;
        uint q4  = (w0 >> 24) & 63u;
        uint q5  = (w0 >> 30) | ((w1 & 15u) << 2);
        uint q6  = (w1 >>  4) & 63u;
        uint q7  = (w1 >> 10) & 63u;
        uint q8  = (w1 >> 16) & 63u;
        uint q9  = (w1 >> 22) & 63u;
        uint q10 = (w1 >> 28) | ((w2 &  3u) << 4);
        uint q11 = (w2 >>  2) & 63u;
        uint q12 = (w2 >>  8) & 63u;
        uint q13 = (w2 >> 14) & 63u;
        uint q14 = (w2 >> 20) & 63u;
        uint q15 = (w2 >> 26);
        {gs_expr}
        {mask_expr}
        uint base = g << 4;
{w_store_lines}
    }}
    uint ea = esc_row_ptr[row], eb = esc_row_ptr[row + 1u];
    for (uint ei = ea + lane; ei < eb; ei += 32u) {{
        uint ec = uint(esc_col[ei]);
        {esc_sc_expr}
        {esc_fix}
        {esc_store}
    }}
"""
    input_names = ["p0", "p1", "p2", "esc_row_ptr", "esc_col", "esc_z", "row_scale", "dims"]
    if has_cid:
        input_names.extend(["cid", "rm14_lut"])
    if has_group_scale:
        input_names.append("group_scale")

    kern = mx.fast.metal_kernel(
        name=f"georefine_bw16_pack6_dequant_{'f32' if out_is_f32 else 'bf16'}{'_cid' if has_cid else ''}{'_gs' if has_group_scale else ''}",
        input_names=input_names,
        output_names=["out"],
        source=src,
    )
    _DEQUANT_KERNEL_CACHE[key] = kern
    return kern


def metal_bw16_pack6_dequant(packed: BW16Pack6PackedMLX, dtype=None) -> "mx.array":
    """Dequantize a `BW16Pack6PackedMLX` matrix on Metal GPU (used for large-M prefill)."""
    if mx is None:
        raise RuntimeError("MLX is required for metal_bw16_pack6_dequant")
    if dtype is None:
        dtype = mx.bfloat16
    out_is_f32 = dtype == mx.float32
    has_cid = packed.cid is not None
    has_gs = packed.group_scale is not None
    kern = _get_dequant_kernel(out_is_f32=out_is_f32, has_cid=has_cid, has_group_scale=has_gs)

    N, K = packed.shape
    inputs = [
        packed.p0,
        packed.p1,
        packed.p2,
        packed.esc_row_ptr,
        packed.esc_col,
        packed.esc_z,
        packed.row_scale,
        packed.dims,
    ]
    if has_cid:
        inputs.extend([packed.cid, packed.rm14_lut])
    if has_gs:
        inputs.append(packed.group_scale)

    n_tg = (N + 7) // 8
    return kern(
        inputs=inputs,
        template=[],
        grid=(n_tg * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(N, K)],
        output_dtypes=[mx.float32 if out_is_f32 else mx.bfloat16],
    )[0]


def metal_bw16_pack6_linear(
    x: "mx.array",
    packed: BW16Pack6PackedMLX,
    *,
    bias: Optional["mx.array"] = None,
    out_dtype=None,
    rows_per_sg: Optional[int] = None,
    sgs_per_tg: Optional[int] = None,
) -> "mx.array":
    """Execute fused Metal BW16-Pack6 linear projection `y = x @ W.T + bias`.

    Uses fused `mx.fast.metal_kernel` GEMV for `M = 1..4` (decode & MTP multi-token reuse)
    and Metal GPU dequant + `x @ W.T` for `M > 4` (prefill).
    """
    if mx is None:
        raise RuntimeError("MLX is required for metal_bw16_pack6_linear")

    N, K = packed.shape
    orig_shape = x.shape
    if int(orig_shape[-1]) != K:
        raise ValueError(f"Input feature mismatch: got {orig_shape[-1]}, expected {K}")

    x2d = x.reshape(-1, K)
    if x2d.dtype not in (mx.bfloat16, mx.float32):
        x2d = x2d.astype(mx.bfloat16)

    if packed.fwht64:
        x2d = apply_fwht64_mlx(x2d, sequency=packed.fwht64_sequency, transpose=packed.fwht64_sequency)

    M = int(x2d.shape[0])
    act_is_f32 = x2d.dtype == mx.float32
    has_cid = packed.cid is not None
    has_gs = packed.group_scale is not None

    if 1 <= M <= 4:
        rps = rows_per_sg if rows_per_sg is not None else (2 if (M == 3 and N >= 4096) else 4)
        sgs = sgs_per_tg if sgs_per_tg is not None else (4 if M <= 2 else 8)
        rows_tg = rps * sgs
        kern = _get_linear_kernel(
            m_val=M,
            rows_per_sg=rps,
            sgs_per_tg=sgs,
            act_is_f32=act_is_f32,
            has_cid=has_cid,
            has_group_scale=has_gs,
        )
        inputs = [
            x2d,
            packed.p0,
            packed.p1,
            packed.p2,
            packed.esc_row_ptr,
            packed.esc_col,
            packed.esc_z,
            packed.row_scale,
            packed.dims,
        ]
        if has_cid:
            inputs.extend([packed.cid, packed.rm14_lut])
        if has_gs:
            inputs.append(packed.group_scale)

        n_tg = (N + rows_tg - 1) // rows_tg
        y = kern(
            inputs=inputs,
            template=[],
            grid=(n_tg * sgs * 32, 1, 1),
            threadgroup=(sgs * 32, 1, 1),
            output_shapes=[(M, N)],
            output_dtypes=[mx.float32 if act_is_f32 else mx.bfloat16],
        )[0]
    else:
        w = metal_bw16_pack6_dequant(packed, dtype=mx.float32 if act_is_f32 else mx.bfloat16)
        y = x2d @ w.T

    if bias is not None:
        y = y + bias.astype(y.dtype)
    if out_dtype is not None and y.dtype != out_dtype:
        y = y.astype(out_dtype)
    return y.reshape(*orig_shape[:-1], N)


class BW16Pack6LinearMLX:
    """Stateful Apple Silicon Metal/MLX linear layer backed by `BW16Pack6PackedMLX`."""

    def __init__(self, packed: BW16Pack6PackedMLX, bias: Optional["mx.array"] = None) -> None:
        self.packed = packed
        self.out_features, self.in_features = packed.shape
        self.bias = bias

    def __call__(self, x: "mx.array") -> "mx.array":
        return metal_bw16_pack6_linear(x, self.packed, bias=self.bias)


def benchmark_cold_dram_m2_ultra(
    shapes: Sequence[Tuple[int, int]] = ((8192, 2048), (2048, 8192)),
    m_values: Sequence[int] = (1, 2, 3, 4),
    min_ring_bytes: int = 96 * 1024 * 1024,
    warmup_iters: int = 8,
    bench_iters: int = 40,
    escape_rate: float = 0.0005,
    seed: int = 42,
) -> list[dict]:
    """Cold-DRAM (>48 MB SLC ring) benchmark comparing BW16-Pack6 vs Dense MLX BF16.

    Allocates an independent ring of packed and dense matrices exceeding `min_ring_bytes`
    (default 96 MB > 48 MB M2 Ultra SLC) so every timed iteration streams cold from DRAM.
    """
    if mx is None:
        raise RuntimeError("MLX is required for benchmark_cold_dram_m2_ultra")

    rng = np.random.default_rng(seed)
    results: list[dict] = []

    for N, K in shapes:
        # Size the ring so even the compressed BW16-Pack6 ring exceeds min_ring_bytes (>48 MB SLC)
        est_packed_bytes = int(N * K * 6 / 8)
        n_ring = max(4, (min_ring_bytes + est_packed_bytes - 1) // est_packed_bytes)

        packed_ring = []
        dense_ring = []
        for slot in range(n_ring):
            # Realistic Gaussian-like integer codes centered at 0 with rare outliers > 31
            z = np.clip(np.round(rng.normal(0.0, 6.0, size=(N, K))), -31, 31).astype(np.int8)
            n_out = max(1, int(N * K * escape_rate))
            er = rng.integers(0, N, size=n_out)
            ec = rng.integers(0, K, size=n_out)
            z[er, ec] = rng.choice(np.array([-64, -48, 48, 64], dtype=np.int8), size=n_out)
            rs = rng.uniform(0.0005, 0.002, size=(N,)).astype(np.float32)

            p = pack_bw16_pack6_mlx(z, rs)
            w_bf16 = metal_bw16_pack6_dequant(p, dtype=mx.bfloat16)
            mx.eval(p.p0, p.p1, p.p2, p.esc_row_ptr, p.esc_col, p.esc_z, p.row_scale, w_bf16)
            packed_ring.append(p)
            dense_ring.append(w_bf16)

        bpw = packed_ring[0].effective_bpw
        packed_ring_mb = sum(p.resident_bytes for p in packed_ring) / (1024 * 1024)
        dense_ring_mb = sum(w.nbytes for w in dense_ring) / (1024 * 1024)

        for M in m_values:
            x = mx.random.normal((M, K)).astype(mx.bfloat16)
            mx.eval(x)

            # Warmup both paths (pipelined over the cold ring)
            mx.eval([x @ dense_ring[i % n_ring].T for i in range(warmup_iters)])
            mx.eval([metal_bw16_pack6_linear(x, packed_ring[i % n_ring]) for i in range(warmup_iters)])

            # Time Dense MLX BF16 & BW16-Pack6 Metal (median of 3 pipelined cold-DRAM sweeps)
            d_samples = []
            p_samples = []
            for _ in range(3):
                t0 = time.perf_counter()
                outs_d = [x @ dense_ring[i % n_ring].T for i in range(bench_iters)]
                mx.eval(outs_d)
                d_samples.append(((time.perf_counter() - t0) / bench_iters) * 1e6)

                t0 = time.perf_counter()
                outs_p = [metal_bw16_pack6_linear(x, packed_ring[i % n_ring]) for i in range(bench_iters)]
                mx.eval(outs_p)
                p_samples.append(((time.perf_counter() - t0) / bench_iters) * 1e6)

            t_dense_us = float(np.median(d_samples))
            t_pack6_us = float(np.median(p_samples))

            speedup = t_dense_us / t_pack6_us
            dense_bw_gbs = (dense_ring[0].nbytes / 1e9) / (t_dense_us / 1e6)
            pack6_bw_gbs = (packed_ring[0].resident_bytes / 1e9) / (t_pack6_us / 1e6)

            results.append(
                {
                    "shape": (N, K),
                    "M": M,
                    "n_ring": n_ring,
                    "packed_ring_mb": round(packed_ring_mb, 1),
                    "dense_ring_mb": round(dense_ring_mb, 1),
                    "bpw": round(bpw, 4),
                    "dense_bf16_us": round(t_dense_us, 2),
                    "bw16_pack6_us": round(t_pack6_us, 2),
                    "speedup": round(speedup, 3),
                    "dense_bw_gbs": round(dense_bw_gbs, 1),
                    "pack6_bw_gbs": round(pack6_bw_gbs, 1),
                }
            )

    return results


if __name__ == "__main__":
    rows = benchmark_cold_dram_m2_ultra()
    print("Atlas M2 Ultra Cold-DRAM (>48 MB SLC ring) BW16-Pack6 vs Dense BF16:")
    print(
        f"{'Shape':>12} {'M':>2} {'RingMB(P/D)':>13} {'BPW':>6} "
        f"{'Dense(us)':>10} {'Pack6(us)':>10} {'Speedup':>8} {'BW(D/P GB/s)':>14}"
    )
    for r in rows:
        sh = f"{r['shape'][0]}x{r['shape'][1]}"
        rmb = f"{r['packed_ring_mb']:.0f}/{r['dense_ring_mb']:.0f}"
        bws = f"{r['dense_bw_gbs']:.0f}/{r['pack6_bw_gbs']:.0f}"
        print(
            f"{sh:>12} {r['M']:>2} {rmb:>13} {r['bpw']:>6.3f} "
            f"{r['dense_bf16_us']:>10.1f} {r['bw16_pack6_us']:>10.1f} {r['speedup']:>7.2f}x {bws:>14}"
        )
