"""Apple Silicon MLX `nn.Module` adapters for Selenite-Clear E4M8 and Selenite-Facet BW16-Pack6.

Provides drop-in `E4M8Linear` and `BW16Pack6Linear` `mlx.nn.Module` layers plus
`convert_mlx_model_to_georefine(model, mode="clear_e4m8"|"facet_bw16")` so stock `mlx-lm`
models execute our native `` 1.38-2.21x faster Metal kernels directly.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Union

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as mx_nn

    MLX_AVAILABLE = True
    _ModuleBase = mx_nn.Module
except ImportError:  # pragma: no cover
    mx = None  # type: ignore[assignment]
    mx_nn = None  # type: ignore[assignment]
    MLX_AVAILABLE = False

    class _ModuleBase:  # type: ignore[no-redef]
        pass


def _require_mlx() -> None:
    if not MLX_AVAILABLE:
        raise RuntimeError("Apple Silicon MLX (`mlx`) is required for georefine_runtime.mlx_adapter")


def _mx_bf16_to_u16_np(weight: "mx.array") -> np.ndarray:
    w_bf16 = weight if weight.dtype == mx.bfloat16 else weight.astype(mx.bfloat16)
    mx.eval(w_bf16)
    return np.ascontiguousarray(np.array(w_bf16.view(mx.uint16)), dtype=np.uint16)


def _quantize_weight_for_bw16_pack6(
    weight_f32: np.ndarray,
    *,
    group_size: Optional[int] = None,
    max_code: int = 31,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2D float32 weight matrix `(N, K)` into signed integer codes + per-row or GSR-64 scales."""
    w = np.ascontiguousarray(weight_f32, dtype=np.float32)
    N, K = w.shape
    if group_size is not None:
        if group_size != 64:
            raise ValueError(f"BW16-Pack6 group quantization requires group_size=64, got {group_size}")
        if K % 64 != 0:
            raise ValueError(f"group_size=64 requires K divisible by 64, got K={K}")
        blocks = w.reshape(N, K // 64, 64)
        amax = np.maximum(np.max(np.abs(blocks), axis=2), 1e-8)
        scale = (amax / float(max_code)).astype(np.float32)
        z = np.clip(np.rint(blocks / scale[..., None]), -127, 127).astype(np.int8).reshape(N, K)
        return z, scale
    amax = np.maximum(np.max(np.abs(w), axis=1), 1e-8)
    scale = (amax / float(max_code)).astype(np.float32)
    z = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
    return z, scale


class E4M8Linear(_ModuleBase):
    """Drop-in `mlx.nn.Module` wrapping `georefine_runtime.metal_e4m8_clear.E4M8LinearMLX`."""

    def __init__(self, packed: Any, bias: Optional["mx.array"] = None) -> None:
        _require_mlx()
        super().__init__()
        from georefine_runtime.metal_e4m8_clear import E4M8LinearMLX

        self._impl = E4M8LinearMLX(packed, bias=bias)
        self.out_features: int = self._impl.out_features
        self.in_features: int = self._impl.in_features
        self.n_escapes: int = int(packed.n_escapes)
        self.packed = self._impl.packed
        self.lut = self._impl.lut
        self.row_ptr = self._impl.row_ptr
        self.esc_col = self._impl.esc_col
        self.esc_val = self._impl.esc_val
        self.dims = self._impl.dims
        if bias is not None:
            self.bias = bias

    @classmethod
    def from_bf16_weight(cls, weight: "mx.array", bias: Optional["mx.array"] = None) -> "E4M8Linear":
        """Pack an MLX 2D weight tensor `(out_features, in_features)` losslessly into `E4M8Linear`."""
        _require_mlx()
        from georefine_runtime.metal_e4m8_clear import pack_e4m8_linear

        w_u16 = _mx_bf16_to_u16_np(weight)
        packed = pack_e4m8_linear(w_u16)
        b = bias.astype(mx.bfloat16) if bias is not None else None
        return cls(packed, bias=b)

    @classmethod
    def from_linear(cls, linear: "mx_nn.Linear") -> "E4M8Linear":
        """Convert a stock `mlx.nn.Linear` layer losslessly into `E4M8Linear`."""
        _require_mlx()
        bias = getattr(linear, "bias", None)
        return cls.from_bf16_weight(linear.weight, bias=bias)

    def decode_bf16(self) -> "mx.array":
        """Materialize the bit-exact BF16 weight matrix on Metal GPU."""
        return self._impl.decode_bf16()

    def __call__(self, x: "mx.array") -> "mx.array":
        return self._impl(x)


class BW16Pack6Linear(_ModuleBase):
    """Drop-in `mlx.nn.Module` wrapping `georefine_runtime.metal_bw16_pack6_facet.BW16Pack6LinearMLX`."""

    def __init__(self, packed: Any, bias: Optional["mx.array"] = None) -> None:
        _require_mlx()
        super().__init__()
        from georefine_runtime.metal_bw16_pack6_facet import BW16Pack6LinearMLX

        self._impl = BW16Pack6LinearMLX(packed, bias=bias)
        self.packed = packed
        self.out_features: int = self._impl.out_features
        self.in_features: int = self._impl.in_features
        self.n_escapes: int = int(packed.n_escapes)
        self.p0 = packed.p0
        self.p1 = packed.p1
        self.p2 = packed.p2
        self.esc_row_ptr = packed.esc_row_ptr
        self.esc_col = packed.esc_col
        self.esc_z = packed.esc_z
        self.row_scale = packed.row_scale
        self.dims = packed.dims
        if packed.group_scale is not None:
            self.group_scale = packed.group_scale
        if packed.cid is not None:
            self.cid = packed.cid
        if bias is not None:
            self.bias = bias

    @classmethod
    def from_codes(
        cls,
        z_codes: Union[np.ndarray, "mx.array"],
        scale: Union[float, np.ndarray, "mx.array"] = 1.0,
        *,
        cid: Optional[Union[np.ndarray, "mx.array"]] = None,
        delta: float = 1.0,
        fwht64: bool = False,
        fwht64_sequency: bool = False,
        bias: Optional["mx.array"] = None,
    ) -> "BW16Pack6Linear":
        """Build a `BW16Pack6Linear` layer directly from pre-quantized integer codes and scales."""
        _require_mlx()
        from georefine_runtime.metal_bw16_pack6_facet import pack_bw16_pack6_mlx

        packed = pack_bw16_pack6_mlx(
            z_codes,
            scale,
            cid=cid,
            delta=delta,
            fwht64=fwht64,
            fwht64_sequency=fwht64_sequency,
        )
        return cls(packed, bias=bias)

    @classmethod
    def from_linear(
        cls,
        linear: "mx_nn.Linear",
        *,
        group_size: Optional[int] = None,
        fwht64: bool = False,
        fwht64_sequency: bool = False,
    ) -> "BW16Pack6Linear":
        """Convert a stock `mlx.nn.Linear` layer into `BW16Pack6Linear`."""
        _require_mlx()
        w_f32 = np.asarray(linear.weight.astype(mx.float32), dtype=np.float32)
        if fwht64:
            from georefine_runtime.metal_bw16_pack6_facet import _hadamard_64_np

            h64 = _hadamard_64_np(sequency=fwht64_sequency)
            N, K = w_f32.shape
            if K % 64 != 0:
                raise ValueError(f"FWHT-64 requires K divisible by 64, got K={K}")
            # Apply matching orthogonal transform on right so (x @ H_in) @ (W @ H_in)^T == x @ W^T
            h_in = h64.T if fwht64_sequency else h64
            w_f32 = (w_f32.reshape(N, K // 64, 64) @ h_in).reshape(N, K)
        z, scale = _quantize_weight_for_bw16_pack6(w_f32, group_size=group_size)
        bias = getattr(linear, "bias", None)
        return cls.from_codes(
            z,
            scale,
            fwht64=fwht64,
            fwht64_sequency=fwht64_sequency,
            bias=bias,
        )

    def dequantize(self, dtype: Any = None) -> "mx.array":
        """Dequantize the packed BW16-Pack6 weight matrix on Metal GPU."""
        from georefine_runtime.metal_bw16_pack6_facet import metal_bw16_pack6_dequant

        return metal_bw16_pack6_dequant(self.packed, dtype=dtype)

    def __call__(self, x: "mx.array") -> "mx.array":
        return self._impl(x)


def convert_mlx_model_to_georefine(
    model: "mx_nn.Module",
    mode: str = "clear_e4m8",
    *,
    predicate: Optional[Callable[[str, Any], bool]] = None,
    group_size: Optional[int] = None,
) -> "mx_nn.Module":
    """In-place convert stock `mlx-lm` / `mlx.nn.Module` Linear layers to GeoRefine Metal layers.

    Args:
        model: Root `mlx.nn.Module` (e.g. from `mlx_lm.load`).
        mode: `"clear_e4m8"` (bit-exact 12.01 bpw E4M8) or `"facet_bw16"` (~6.02 bpw BW16-Pack6).
        predicate: Optional `(module_path, module) -> bool` filter; when `None`, converts all
            aligned `mlx.nn.Linear` layers.
        group_size: Optional `64` for per-GSR64-group scales in `"facet_bw16"` mode.

    Returns:
        The mutated `model` with converted `E4M8Linear` or `BW16Pack6Linear` layers.
    """
    _require_mlx()
    norm_mode = mode.strip().lower()
    if norm_mode in ("clear_e4m8", "georefine_clear_e4m8"):
        norm_mode = "clear_e4m8"
        k_align = 256
    elif norm_mode in ("facet_bw16", "georefine_facet_bw16"):
        norm_mode = "facet_bw16"
        k_align = 64 if group_size == 64 else 16
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'clear_e4m8' or 'facet_bw16'")

    converted = 0
    skipped = 0

    def _maybe_convert(path: str, mod: Any) -> Any:
        nonlocal converted, skipped
        if isinstance(mod, mx_nn.Linear):
            if predicate is not None and not predicate(path, mod):
                skipped += 1
                return mod
            in_features = int(mod.weight.shape[-1])
            if in_features % k_align != 0:
                skipped += 1
                return mod
            if norm_mode == "clear_e4m8":
                converted += 1
                return E4M8Linear.from_linear(mod)
            converted += 1
            return BW16Pack6Linear.from_linear(mod, group_size=group_size)
        return mod

    def _walk(obj: Any, prefix: str) -> None:
        if isinstance(obj, mx_nn.Module):
            for key, child in list(obj.children().items()):
                child_path = f"{prefix}.{key}" if prefix else str(key)
                if isinstance(child, mx_nn.Linear):
                    new_mod = _maybe_convert(child_path, child)
                    if new_mod is not child:
                        obj[key] = new_mod
                elif isinstance(child, mx_nn.Module):
                    _walk(child, child_path)
                elif isinstance(child, list):
                    for idx, elem in enumerate(child):
                        elem_path = f"{child_path}.{idx}"
                        if isinstance(elem, mx_nn.Linear):
                            new_mod = _maybe_convert(elem_path, elem)
                            if new_mod is not elem:
                                child[idx] = new_mod
                        else:
                            _walk(elem, elem_path)
                elif isinstance(child, dict):
                    for k2, elem in list(child.items()):
                        elem_path = f"{child_path}.{k2}"
                        if isinstance(elem, mx_nn.Linear):
                            new_mod = _maybe_convert(elem_path, elem)
                            if new_mod is not elem:
                                child[k2] = new_mod
                        else:
                            _walk(elem, elem_path)

    _walk(model, "")
    model._georefine_conversion_stats = {
        "mode": norm_mode,
        "converted": converted,
        "skipped": skipped,
    }
    return model


__all__ = [
    "BW16Pack6Linear",
    "E4M8Linear",
    "MLX_AVAILABLE",
    "convert_mlx_model_to_georefine",
]
