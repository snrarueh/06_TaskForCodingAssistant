"""Array class for multi_prec_array."""
from __future__ import annotations

import math
import operator
from typing import Any, Optional, Sequence, Tuple, Union
import builtins

from ._dtypes import (
    DType, bool as _bool_dt, int8, int16, int32, int64,
    uint8, uint16, uint32, uint64, float32, float64,
    complex64, complex128, mpfloat, mpcomplex,
    result_type, cast_scalar, _scalar_to_dtype, _clamp_int,
    _is_integer_dtype, _is_float_dtype, _is_complex_dtype,
    _is_boolean_dtype, _dtype_ranges, _promotion_table,
    _result_type_two,
)

import mpmath


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------
def _compute_size(shape: Tuple[int, ...]) -> int:
    r = 1
    for s in shape:
        r *= s
    return r


def _broadcast_shapes(*shapes: Tuple[int, ...]) -> Tuple[int, ...]:
    if not shapes:
        return ()
    ndim = max(len(s) for s in shapes)
    padded = [(1,) * (ndim - len(s)) + s for s in shapes]
    result = []
    for dims in zip(*padded):
        sizes = set(d for d in dims if d != 1)
        if len(sizes) > 1:
            raise ValueError(f"Cannot broadcast shapes {shapes}")
        if sizes:
            result.append(sizes.pop())  # the unique non-1 value (may be 0)
        else:
            result.append(1)
    return tuple(result)


def _broadcast_index(idx: Tuple[int, ...], from_shape: Tuple[int, ...], to_shape: Tuple[int, ...]) -> Tuple[int, ...]:
    """Map a multi-index in to_shape to an index in from_shape (broadcasting)."""
    pad = len(to_shape) - len(from_shape)
    result = []
    for i, s in enumerate(from_shape):
        to_i = i + pad
        if s == 1:
            result.append(0)
        else:
            result.append(idx[to_i])
    return tuple(result)


def _ravel_index(idx: Tuple[int, ...], shape: Tuple[int, ...]) -> int:
    """Convert a multi-index to a flat index."""
    flat = 0
    stride = 1
    for i in range(len(shape) - 1, -1, -1):
        flat += idx[i] * stride
        stride *= shape[i]
    return flat


def _unravel_index(flat: int, shape: Tuple[int, ...]) -> Tuple[int, ...]:
    """Convert a flat index to a multi-index."""
    idx = []
    for s in reversed(shape):
        idx.append(flat % s)
        flat //= s
    return tuple(reversed(idx))


def _ndindex(shape: Tuple[int, ...]):
    """Iterate over all multi-indices of a given shape."""
    size = _compute_size(shape)
    for i in range(size):
        yield _unravel_index(i, shape)


# ---------------------------------------------------------------------------
# Array class
# ---------------------------------------------------------------------------
class Array:
    """Multidimensional array following the Array API specification."""

    __slots__ = ("_data", "_shape", "_dtype", "_device")

    def __init__(self, data: list, shape: Tuple[int, ...], dtype: DType):
        self._data = data
        self._shape = tuple(shape)
        self._dtype = dtype
        self._device = "cpu"

    # ---- spec attributes --------------------------------------------------
    @property
    def dtype(self) -> DType:
        return self._dtype

    @property
    def device(self):
        return self._device

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def size(self) -> int:
        return _compute_size(self._shape)

    @property
    def T(self) -> Array:
        if self.ndim < 2:
            raise ValueError("T requires ndim >= 2")
        perm = list(range(self.ndim))
        perm.reverse()
        return _permute_dims(self, tuple(perm))

    @property
    def mT(self) -> Array:
        if self.ndim < 2:
            raise ValueError("mT requires ndim >= 2")
        perm = list(range(self.ndim))
        perm[-1], perm[-2] = perm[-2], perm[-1]
        return _permute_dims(self, tuple(perm))

    # ---- namespace --------------------------------------------------------
    def __array_namespace__(self, /, *, api_version=None):
        import multi_prec_array
        return multi_prec_array

    # ---- scalar conversions -----------------------------------------------
    def __bool__(self) -> builtins.bool:
        if self.size != 1:
            raise ValueError("Only size-1 arrays can be converted to Python scalars")
        return builtins.bool(self._data[0])

    def __int__(self) -> int:
        if self.size != 1:
            raise ValueError("Only size-1 arrays can be converted to Python scalars")
        val = self._data[0]
        if isinstance(val, (complex, mpmath.mpc)):
            val = val.real
        return int(val)

    def __float__(self) -> float:
        if self.size != 1:
            raise ValueError("Only size-1 arrays can be converted to Python scalars")
        val = self._data[0]
        if isinstance(val, (complex, mpmath.mpc)):
            val = val.real
        if isinstance(val, mpmath.mpf):
            return float(val)
        return float(val)

    def __complex__(self) -> complex:
        if self.size != 1:
            raise ValueError("Only size-1 arrays can be converted to Python scalars")
        val = self._data[0]
        if isinstance(val, (mpmath.mpf, mpmath.mpc)):
            return complex(val)
        return complex(val)

    def __index__(self) -> int:
        if self.size != 1:
            raise ValueError("Only size-1 arrays can be converted to Python scalars")
        if not _is_integer_dtype(self._dtype):
            raise TypeError("Only integer arrays can be used as indices")
        return int(self._data[0])

    # ---- dlpack stubs (xfail-able) ----------------------------------------
    def __dlpack__(self, /, *, stream=None, max_version=None, dl_device=None, copy=None):
        raise NotImplementedError("DLPack is not supported")

    def __dlpack_device__(self, /):
        raise NotImplementedError("DLPack is not supported")

    # ---- repr -------------------------------------------------------------
    def __repr__(self):
        if self.size <= 20:
            return f"Array({self._to_nested_list()!r}, dtype={self._dtype})"
        return f"Array(shape={self._shape}, dtype={self._dtype})"

    def _to_nested_list(self):
        if self.ndim == 0:
            return self._data[0]
        return self._build_nested(0, ())

    def _build_nested(self, dim, prefix):
        if dim == self.ndim:
            return self._data[_ravel_index(prefix, self._shape)]
        result = []
        for i in range(self._shape[dim]):
            result.append(self._build_nested(dim + 1, prefix + (i,)))
        return result

    # ---- indexing ---------------------------------------------------------
    def __getitem__(self, key):
        return _getitem(self, key)

    def __setitem__(self, key, value):
        _setitem(self, key, value)

    # ---- unary operators --------------------------------------------------
    def __pos__(self):
        if _is_boolean_dtype(self._dtype):
            raise TypeError("Cannot apply __pos__ to boolean dtype")
        return _elementwise_unary(self, operator.pos)

    def __neg__(self):
        if _is_boolean_dtype(self._dtype):
            raise TypeError("Cannot apply __neg__ to boolean dtype")
        return _elementwise_unary(self, operator.neg)

    def __abs__(self):
        if _is_boolean_dtype(self._dtype):
            raise TypeError("Cannot apply __abs__ to boolean dtype")
        if _is_complex_dtype(self._dtype):
            # abs of complex returns real
            if self._dtype == complex64:
                out_dtype = float32
            elif self._dtype == complex128:
                out_dtype = float64
            elif self._dtype == mpcomplex:
                out_dtype = mpfloat
            else:
                out_dtype = float64
            data = [cast_scalar(abs(v), out_dtype) for v in self._data]
            return Array(data, self._shape, out_dtype)
        return _elementwise_unary(self, abs)

    def __invert__(self):
        if self._dtype == _bool_dt:
            data = [not v for v in self._data]
            return Array(data, self._shape, _bool_dt)
        if _is_integer_dtype(self._dtype):
            data = [cast_scalar(~v, self._dtype) for v in self._data]
            return Array(data, self._shape, self._dtype)
        raise TypeError(f"Cannot apply __invert__ to {self._dtype}")

    # ---- binary arithmetic operators --------------------------------------
    def __add__(self, other):
        return _binary_op(self, other, operator.add)

    def __radd__(self, other):
        return _binary_op(other, self, operator.add)

    def __sub__(self, other):
        return _binary_op(self, other, operator.sub)

    def __rsub__(self, other):
        return _binary_op(other, self, operator.sub)

    def __mul__(self, other):
        return _binary_op(self, other, operator.mul)

    def __rmul__(self, other):
        return _binary_op(other, self, operator.mul)

    def __truediv__(self, other):
        return _binary_op(self, other, _safe_truediv)

    def __rtruediv__(self, other):
        return _binary_op(other, self, _safe_truediv)

    def __floordiv__(self, other):
        return _binary_op(self, other, _safe_floordiv)

    def __rfloordiv__(self, other):
        return _binary_op(other, self, _safe_floordiv)

    def __mod__(self, other):
        return _binary_op(self, other, _safe_mod)

    def __rmod__(self, other):
        return _binary_op(other, self, _safe_mod)

    def __pow__(self, other):
        return _binary_op(self, other, _safe_pow)

    def __rpow__(self, other):
        return _binary_op(other, self, _safe_pow)

    def __matmul__(self, other):
        return _matmul_impl(self, _ensure_array(other))

    def __rmatmul__(self, other):
        return _matmul_impl(_ensure_array(other), self)

    # ---- bitwise operators ------------------------------------------------
    def __and__(self, other):
        return _binary_op(self, other, _safe_and)

    def __rand__(self, other):
        return _binary_op(other, self, _safe_and)

    def __or__(self, other):
        return _binary_op(self, other, _safe_or)

    def __ror__(self, other):
        return _binary_op(other, self, _safe_or)

    def __xor__(self, other):
        return _binary_op(self, other, _safe_xor)

    def __rxor__(self, other):
        return _binary_op(other, self, _safe_xor)

    def __lshift__(self, other):
        return _binary_op(self, other, _safe_lshift)

    def __rlshift__(self, other):
        return _binary_op(other, self, _safe_lshift)

    def __rshift__(self, other):
        return _binary_op(self, other, _safe_rshift)

    def __rrshift__(self, other):
        return _binary_op(other, self, _safe_rshift)

    # ---- comparison operators ---------------------------------------------
    def __eq__(self, other):
        return _comparison_op(self, other, operator.eq)

    def __ne__(self, other):
        return _comparison_op(self, other, operator.ne)

    def __lt__(self, other):
        return _comparison_op(self, other, operator.lt)

    def __le__(self, other):
        return _comparison_op(self, other, operator.le)

    def __gt__(self, other):
        return _comparison_op(self, other, operator.gt)

    def __ge__(self, other):
        return _comparison_op(self, other, operator.ge)

    # ---- in-place operators -----------------------------------------------
    def __iadd__(self, other):
        return _inplace_op(self, other, operator.add)

    def __isub__(self, other):
        return _inplace_op(self, other, operator.sub)

    def __imul__(self, other):
        return _inplace_op(self, other, operator.mul)

    def __itruediv__(self, other):
        return _inplace_op(self, other, _safe_truediv)

    def __ifloordiv__(self, other):
        return _inplace_op(self, other, _safe_floordiv)

    def __imod__(self, other):
        return _inplace_op(self, other, _safe_mod)

    def __ipow__(self, other):
        return _inplace_op(self, other, _safe_pow)

    def __imatmul__(self, other):
        result = _matmul_impl(self, _ensure_array(other))
        if result.shape != self.shape:
            raise ValueError("In-place matmul shape mismatch")
        self._data[:] = [cast_scalar(v, self._dtype) for v in result._data]
        return self

    def __iand__(self, other):
        return _inplace_op(self, other, _safe_and)

    def __ior__(self, other):
        return _inplace_op(self, other, _safe_or)

    def __ixor__(self, other):
        return _inplace_op(self, other, _safe_xor)

    def __ilshift__(self, other):
        return _inplace_op(self, other, _safe_lshift)

    def __irshift__(self, other):
        return _inplace_op(self, other, _safe_rshift)

    # ---- to_device --------------------------------------------------------
    def to_device(self, device, /, *, stream=None):
        if device != "cpu":
            raise ValueError(f"Only 'cpu' device is supported, got {device!r}")
        return self


# ---------------------------------------------------------------------------
# Safe math operations
# ---------------------------------------------------------------------------
def _safe_truediv(a, b):
    if isinstance(a, (mpmath.mpf, mpmath.mpc)) or isinstance(b, (mpmath.mpf, mpmath.mpc)):
        if isinstance(b, (mpmath.mpf,)) and b == 0:
            if isinstance(a, (mpmath.mpf,)):
                if a == 0:
                    return mpmath.mpf('nan')
                return mpmath.mpf('inf') if a > 0 else mpmath.mpf('-inf')
        if isinstance(b, (mpmath.mpc,)) and b == 0:
            return mpmath.mpc('nan', 'nan')
        return a / b
    if isinstance(a, builtins.bool):
        a = int(a)
    if isinstance(b, builtins.bool):
        b = int(b)
    if isinstance(b, int) and b == 0:
        if isinstance(a, (float, complex)):
            if isinstance(a, complex):
                return complex(float('nan'), float('nan'))
            if a == 0:
                return float('nan')
            return math.copysign(float('inf'), a)
        if isinstance(a, int):
            if a == 0:
                return float('nan')
            return float('inf') if a > 0 else float('-inf')
    if isinstance(a, int) and isinstance(b, int):
        return a / b
    try:
        return a / b
    except ZeroDivisionError:
        if isinstance(a, complex):
            return complex(float('nan'), float('nan'))
        return float('nan')


def _safe_floordiv(a, b):
    if isinstance(a, (mpmath.mpf, mpmath.mpc)) or isinstance(b, (mpmath.mpf, mpmath.mpc)):
        if isinstance(b, (mpmath.mpf,)) and b == 0:
            if a == 0:
                return mpmath.mpf('nan')
            return mpmath.mpf('inf') if a > 0 else mpmath.mpf('-inf')
        return mpmath.floor(a / b) if isinstance(a / b, mpmath.mpf) else int(a // b)
    if isinstance(a, builtins.bool):
        a = int(a)
    if isinstance(b, builtins.bool):
        b = int(b)
    if isinstance(b, (int, float)) and b == 0:
        if isinstance(a, float):
            if a == 0.0:
                return float('nan')
            return math.copysign(float('inf'), a)
        if isinstance(a, int):
            if a == 0:
                return float('nan')
            return float('inf') if a > 0 else float('-inf')
    try:
        return a // b
    except ZeroDivisionError:
        return float('nan')


def _safe_mod(a, b):
    if isinstance(a, builtins.bool):
        a = int(a)
    if isinstance(b, builtins.bool):
        b = int(b)
    if isinstance(b, (int, float)) and b == 0:
        if isinstance(a, float) or isinstance(b, float):
            return float('nan')
        return 0  # integer mod 0 - spec says undefined, return 0
    try:
        return a % b
    except ZeroDivisionError:
        return float('nan')


def _safe_pow(a, b):
    if isinstance(a, builtins.bool):
        a = int(a)
    if isinstance(b, builtins.bool):
        b = int(b)
    if isinstance(a, (mpmath.mpf, mpmath.mpc)) or isinstance(b, (mpmath.mpf, mpmath.mpc)):
        return mpmath.power(a, b)
    try:
        result = a ** b
        if isinstance(result, complex) and isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return float('nan')
        return result
    except (ZeroDivisionError, ValueError, OverflowError):
        return float('nan')


def _safe_and(a, b):
    if isinstance(a, builtins.bool) and isinstance(b, builtins.bool):
        return a and b
    return a & b


def _safe_or(a, b):
    if isinstance(a, builtins.bool) and isinstance(b, builtins.bool):
        return a or b
    return a | b


def _safe_xor(a, b):
    if isinstance(a, builtins.bool) and isinstance(b, builtins.bool):
        return a ^ b
    return a ^ b


def _safe_lshift(a, b):
    return a << b


def _safe_rshift(a, b):
    return a >> b


# ---------------------------------------------------------------------------
# Ensure array
# ---------------------------------------------------------------------------
def _ensure_array(x) -> Array:
    """Convert scalar to 0-D array if needed."""
    if isinstance(x, Array):
        return x
    if isinstance(x, (builtins.bool, int, float, complex, mpmath.mpf, mpmath.mpc)):
        dt = _scalar_to_dtype(x)
        return Array([cast_scalar(x, dt)], (), dt)
    raise TypeError(f"Cannot convert {type(x)} to Array")


def _scalar_type_to_dtype(scalar, array_dtype):
    """Per Array API spec: Python scalar type promotion with arrays.

    - Python bool  -> bool dtype (always)
    - Python int   -> array's dtype if int/float/complex, else int64
    - Python float -> array's dtype if float, component dtype if complex, else float64
    - Python complex -> array's dtype if complex, else promote float->complex
    """
    if isinstance(scalar, builtins.bool):
        return _bool_dt
    elif isinstance(scalar, int):
        # Per spec: Python int + integer array -> array's dtype
        # Python int + float/complex array -> array's dtype
        if _is_integer_dtype(array_dtype) or _is_float_dtype(array_dtype) or _is_complex_dtype(array_dtype):
            return array_dtype
        return int64
    elif isinstance(scalar, float):
        # Per spec: Python float with float array -> array's dtype
        if _is_float_dtype(array_dtype):
            return array_dtype
        if _is_complex_dtype(array_dtype):
            # float + complex64 -> complex64
            if array_dtype == complex64:
                return float32
            elif array_dtype == complex128:
                return float64
            else:
                return mpfloat
        return float64
    elif isinstance(scalar, complex):
        if _is_complex_dtype(array_dtype):
            return array_dtype
        # complex scalar + real float array
        if array_dtype == float32:
            return complex64
        elif array_dtype == float64:
            return complex128
        elif array_dtype == mpfloat:
            return mpcomplex
        return complex128
    elif isinstance(scalar, mpmath.mpf):
        return mpfloat
    elif isinstance(scalar, mpmath.mpc):
        return mpcomplex
    else:
        raise TypeError(f"Unsupported scalar type {type(scalar)}")


# ---------------------------------------------------------------------------
# Binary operation helper
# ---------------------------------------------------------------------------
def _binary_op(left, right, op):
    """Apply a binary operation with broadcasting and type promotion."""
    # Convert scalars
    if not isinstance(left, Array) and not isinstance(right, Array):
        raise TypeError("At least one operand must be an Array")

    if isinstance(left, Array) and not isinstance(right, Array):
        # scalar on right
        right_dt = _scalar_type_to_dtype(right, left.dtype)
        right = Array([cast_scalar(right, right_dt)], (), right_dt)
    elif isinstance(right, Array) and not isinstance(left, Array):
        # scalar on left
        left_dt = _scalar_type_to_dtype(left, right.dtype)
        left = Array([cast_scalar(left, left_dt)], (), left_dt)

    out_dtype = result_type(left.dtype, right.dtype)
    out_shape = _broadcast_shapes(left.shape, right.shape)
    size = _compute_size(out_shape)

    data = []
    for idx in _ndindex(out_shape):
        li = _broadcast_index(idx, left.shape, out_shape)
        ri = _broadcast_index(idx, right.shape, out_shape)
        lv = cast_scalar(left._data[_ravel_index(li, left.shape)], out_dtype)
        rv = cast_scalar(right._data[_ravel_index(ri, right.shape)], out_dtype)
        data.append(cast_scalar(op(lv, rv), out_dtype))

    return Array(data, out_shape, out_dtype)


def _comparison_op(left, right, op):
    """Apply a comparison operation returning a boolean array."""
    if not isinstance(left, Array) and not isinstance(right, Array):
        raise TypeError("At least one operand must be an Array")

    if isinstance(left, Array) and not isinstance(right, Array):
        right_dt = _scalar_type_to_dtype(right, left.dtype)
        right = Array([cast_scalar(right, right_dt)], (), right_dt)
    elif isinstance(right, Array) and not isinstance(left, Array):
        left_dt = _scalar_type_to_dtype(left, right.dtype)
        left = Array([cast_scalar(left, left_dt)], (), left_dt)

    # Promote to common type for comparison
    common_dtype = result_type(left.dtype, right.dtype)
    out_shape = _broadcast_shapes(left.shape, right.shape)

    data = []
    for idx in _ndindex(out_shape):
        li = _broadcast_index(idx, left.shape, out_shape)
        ri = _broadcast_index(idx, right.shape, out_shape)
        lv = cast_scalar(left._data[_ravel_index(li, left.shape)], common_dtype)
        rv = cast_scalar(right._data[_ravel_index(ri, right.shape)], common_dtype)
        try:
            result = op(lv, rv)
            if isinstance(result, builtins.bool):
                data.append(result)
            else:
                data.append(builtins.bool(result))
        except TypeError:
            data.append(False)

    return Array(data, out_shape, _bool_dt)


def _elementwise_unary(arr: Array, op) -> Array:
    """Apply a unary operation element-wise."""
    data = [cast_scalar(op(v), arr.dtype) for v in arr._data]
    return Array(data, arr.shape, arr.dtype)


def _inplace_op(self: Array, other, op) -> Array:
    """In-place binary operation - must not change dtype or shape."""
    if not isinstance(other, Array):
        other_dt = _scalar_type_to_dtype(other, self.dtype)
        other = Array([cast_scalar(other, other_dt)], (), other_dt)

    bshape = _broadcast_shapes(self.shape, other.shape)
    if bshape != self.shape:
        raise ValueError("In-place operation cannot change shape")

    for idx in _ndindex(self.shape):
        oi = _broadcast_index(idx, other.shape, self.shape)
        fi = _ravel_index(idx, self.shape)
        oi_flat = _ravel_index(oi, other.shape)
        lv = self._data[fi]
        rv = cast_scalar(other._data[oi_flat], self.dtype)
        self._data[fi] = cast_scalar(op(lv, rv), self.dtype)

    return self


# ---------------------------------------------------------------------------
# Permute dims helper (used by T and mT)
# ---------------------------------------------------------------------------
def _permute_dims(x: Array, axes: Tuple[int, ...]) -> Array:
    """Permute the dimensions of an array."""
    if len(axes) != x.ndim:
        raise ValueError("axes must have same length as ndim")
    # Normalize negative axes
    axes = tuple(a + x.ndim if a < 0 else a for a in axes)
    new_shape = tuple(x.shape[a] for a in axes)
    size = _compute_size(new_shape)
    data = [None] * size
    for new_idx in _ndindex(new_shape):
        # new_shape[i] = old_shape[axes[i]]
        # old_idx[axes[i]] = new_idx[i]
        old_idx_list = [0] * x.ndim
        for i, a in enumerate(axes):
            old_idx_list[a] = new_idx[i]
        old_idx = tuple(old_idx_list)
        fi_new = _ravel_index(new_idx, new_shape)
        fi_old = _ravel_index(old_idx, x.shape)
        data[fi_new] = x._data[fi_old]

    return Array(data, new_shape, x.dtype)


# ---------------------------------------------------------------------------
# Indexing implementation
# ---------------------------------------------------------------------------
def _normalize_key(key, shape):
    """Normalize an indexing key to a canonical form."""
    if not isinstance(key, tuple):
        key = (key,)

    # Expand ellipsis
    expanded = []
    ndim = len(shape)
    n_ellipsis = sum(1 for k in key if k is Ellipsis)
    if n_ellipsis > 1:
        raise IndexError("Only one ellipsis allowed")

    # Count non-newaxis, non-ellipsis items
    n_real = sum(1 for k in key if k is not None and k is not Ellipsis)
    n_expand = ndim - n_real

    for k in key:
        if k is Ellipsis:
            expanded.extend([slice(None)] * max(0, n_expand))
        elif k is None:
            expanded.append(None)  # newaxis
        else:
            expanded.append(k)

    # Pad with slice(None) if needed
    n_real_after = sum(1 for k in expanded if k is not None)
    while n_real_after < ndim:
        expanded.append(slice(None))
        n_real_after += 1

    return tuple(expanded)


def _getitem(arr: Array, key) -> Array:
    """Implement __getitem__."""
    shape = arr.shape
    ndim = arr.ndim

    # Handle boolean array indexing
    if isinstance(key, Array) and key.dtype == _bool_dt:
        # Validate: each key dimension must equal corresponding array dimension
        # or be 0 (meaning "select nothing from that axis").
        if key.ndim > ndim:
            raise IndexError("Boolean index has too many dimensions")
        for ks, xs in zip(key.shape, shape):
            if ks != xs and ks != 0:
                raise IndexError("Boolean index shape mismatch")
        # When key is 0-d: True→keep as 1-element, False→empty
        if key.ndim == 0:
            if key._data and key._data[0]:
                return Array(list(arr._data), (1,) + shape, arr.dtype)
            else:
                return Array([], (0,) + shape, arr.dtype)
        # Collect flat indices where True (only over the leading key.ndim dims)
        indices = [i for i, v in enumerate(key._data) if v]
        # Result is (count,) + x.shape[key.ndim:]
        trailing = shape[key.ndim:]
        trailing_size = _compute_size(trailing)
        if trailing_size == 0 or not trailing:
            data = [arr._data[i] for i in indices] if not trailing else []
        else:
            data = []
            for i in indices:
                start = i * trailing_size
                data.extend(arr._data[start:start + trailing_size])
        return Array(data, (len(indices),) + trailing, arr.dtype)

    # Handle integer array indexing
    if isinstance(key, Array) and _is_integer_dtype(key.dtype):
        data = []
        for v in key._data:
            idx = int(v)
            if idx < 0:
                idx += shape[0]
            data.extend(arr._data[idx * _compute_size(shape[1:]): (idx + 1) * _compute_size(shape[1:])])
        new_shape = key.shape + shape[1:]
        return Array(data, new_shape, arr.dtype)

    key = _normalize_key(key, shape)

    # Check if any element is an integer Array (fancy indexing)
    has_fancy = any(isinstance(k, Array) and _is_integer_dtype(k.dtype) for k in key)

    if has_fancy:
        return _fancy_getitem(arr, key)

    # Simple indexing: ints, slices, newaxis only
    return _simple_getitem(arr, key)


def _fancy_getitem(arr, key):
    """Handle indexing with integer arrays (fancy / advanced indexing).

    All integer indices (scalar ints and integer Arrays) are broadcast together.
    Output shape = broadcast_shape + any remaining (slice / newaxis) dims.
    """
    shape = arr.shape
    ndim = arr.ndim

    # 1.  Classify each key element and track which source dim it consumes.
    fancy_items = []        # list of (source_dim, Array)  — fancy indices
    slice_items = []        # list of (source_dim_or_None, kind, value)
    dim = 0
    for k in key:
        if k is None:
            slice_items.append((None, 'newaxis', None))
        elif isinstance(k, int):
            actual = k if k >= 0 else k + shape[dim]
            fancy_items.append((dim, Array([actual], (), int64)))
            dim += 1
        elif isinstance(k, slice):
            indices = list(range(*k.indices(shape[dim])))
            slice_items.append((dim, 'slice', indices))
            dim += 1
        elif isinstance(k, Array) and _is_integer_dtype(k.dtype):
            idx_data = []
            for v in k._data:
                iv = int(v)
                if iv < 0:
                    iv += shape[dim]
                idx_data.append(iv)
            fancy_items.append((dim, Array(idx_data, k.shape, int64)))
            dim += 1

    # 2. Broadcast all fancy arrays together.
    fancy_shapes = [a.shape for _, a in fancy_items]
    bcast_shape = _broadcast_shapes(*fancy_shapes) if fancy_shapes else ()

    # Broadcast each array to bcast_shape.
    bcast_arrays = []
    for d, a in fancy_items:
        if a.shape == bcast_shape:
            bcast_arrays.append((d, a))
        else:
            new_data = []
            for idx in _ndindex(bcast_shape):
                bi = _broadcast_index(idx, a.shape, bcast_shape)
                new_data.append(a._data[_ravel_index(bi, a.shape)])
            bcast_arrays.append((d, Array(new_data, bcast_shape, int64)))

    # 3. Build trailing shape from slice / newaxis entries.
    trailing_shape = []
    trailing_info = []          # (source_dim_or_None, indices_or_None)
    for src_dim, kind, value in slice_items:
        if kind == 'newaxis':
            trailing_shape.append(1)
            trailing_info.append((None, None))
        else:  # slice
            trailing_shape.append(len(value))
            trailing_info.append((src_dim, value))

    # 4. Result shape and data.
    result_shape = tuple(bcast_shape) + tuple(trailing_shape)
    if _compute_size(result_shape) == 0:
        return Array([], result_shape, arr.dtype)

    bcast_size = _compute_size(bcast_shape)
    data = []
    for bi in _ndindex(bcast_shape):
        source_base = [0] * ndim
        flat_bi = _ravel_index(bi, bcast_shape) if bcast_shape else 0
        for d, a in bcast_arrays:
            source_base[d] = int(a._data[flat_bi])

        if not trailing_shape:
            flat = _ravel_index(tuple(source_base), shape)
            data.append(arr._data[flat])
        else:
            for ti in _ndindex(tuple(trailing_shape)):
                source_idx = list(source_base)
                t = 0
                for src_dim, indices in trailing_info:
                    if src_dim is not None:
                        source_idx[src_dim] = indices[ti[t]]
                    t += 1
                flat = _ravel_index(tuple(source_idx), shape)
                data.append(arr._data[flat])

    return Array(data, result_shape, arr.dtype)


def _simple_getitem(arr, key):
    """Handle simple indexing: ints, slices, newaxis only."""
    shape = arr.shape
    ndim = arr.ndim

    mapping = []
    new_shape = []
    dim = 0
    for k in key:
        if k is None:
            new_shape.append(1)
            mapping.append((None, [0], True))
        elif isinstance(k, int):
            actual = k if k >= 0 else k + shape[dim]
            if actual < 0 or actual >= shape[dim]:
                raise IndexError(f"Index {k} out of range for dimension {dim} with size {shape[dim]}")
            mapping.append((dim, [actual], False))
            dim += 1
        elif isinstance(k, slice):
            indices = list(range(*k.indices(shape[dim])))
            new_shape.append(len(indices))
            mapping.append((dim, indices, True))
            dim += 1

    result_shape = tuple(new_shape)
    if _compute_size(result_shape) == 0:
        return Array([], result_shape, arr.dtype)

    data = []
    for out_idx in _ndindex(result_shape):
        source_idx = [0] * ndim
        out_d = 0
        for src_dim, indices, adds_dim in mapping:
            if src_dim is not None:
                if adds_dim:
                    source_idx[src_dim] = indices[out_idx[out_d]]
                    out_d += 1
                else:
                    source_idx[src_dim] = indices[0]
            else:
                out_d += 1
        flat = _ravel_index(tuple(source_idx), shape)
        data.append(arr._data[flat])

    return Array(data, result_shape, arr.dtype)


def _setitem(arr: Array, key, value):
    """Implement __setitem__."""
    if isinstance(value, (int, float, complex, builtins.bool, mpmath.mpf, mpmath.mpc)):
        value = cast_scalar(value, arr.dtype)
        scalar_val = True
    elif isinstance(value, Array):
        scalar_val = False
    else:
        raise TypeError(f"Cannot set array with {type(value)}")

    # Handle boolean array indexing
    if isinstance(key, Array) and key.dtype == _bool_dt:
        indices = [i for i, v in enumerate(key._data) if v]
        if scalar_val:
            for i in indices:
                arr._data[i] = value
        elif value.ndim == 0:
            # 0-d array is broadcast to all True positions
            v = cast_scalar(value._data[0], arr.dtype)
            for i in indices:
                arr._data[i] = v
        else:
            for j, i in enumerate(indices):
                arr._data[i] = cast_scalar(value._data[j], arr.dtype)
        return

    shape = arr.shape
    key = _normalize_key(key, shape)

    # Build same mapping as getitem
    mapping = []
    dim = 0
    new_shape = []
    for k in key:
        if k is None:
            mapping.append((None, [0], True))
            new_shape.append(1)
        elif isinstance(k, int):
            actual = k if k >= 0 else k + shape[dim]
            mapping.append((dim, [actual], False))
            dim += 1
        elif isinstance(k, slice):
            indices = list(range(*k.indices(shape[dim])))
            mapping.append((dim, indices, True))
            new_shape.append(len(indices))
            dim += 1

    result_shape = tuple(new_shape)

    for out_idx in _ndindex(result_shape):
        source_idx = [0] * arr.ndim
        out_d = 0
        for src_dim, indices, adds_dim in mapping:
            if src_dim is not None:
                if adds_dim:
                    source_idx[src_dim] = indices[out_idx[out_d]]
                    out_d += 1
                else:
                    source_idx[src_dim] = indices[0]
            else:
                out_d += 1

        flat = _ravel_index(tuple(source_idx), shape)
        if scalar_val:
            arr._data[flat] = value
        else:
            vi = _broadcast_index(out_idx, value.shape, result_shape)
            arr._data[flat] = cast_scalar(value._data[_ravel_index(vi, value.shape)], arr.dtype)


# ---------------------------------------------------------------------------
# Matmul implementation
# ---------------------------------------------------------------------------
def _matmul_impl(a: Array, b: Array) -> Array:
    out_dtype = result_type(a.dtype, b.dtype)

    if a.ndim == 0 or b.ndim == 0:
        raise ValueError("matmul does not support 0-D arrays")

    # 1D @ 1D -> scalar (0-D)
    if a.ndim == 1 and b.ndim == 1:
        if a.shape[0] != b.shape[0]:
            raise ValueError(f"matmul shape mismatch: {a.shape} @ {b.shape}")
        s = cast_scalar(0, out_dtype)
        for i in range(a.shape[0]):
            av = cast_scalar(a._data[i], out_dtype)
            bv = cast_scalar(b._data[i], out_dtype)
            s = cast_scalar(s + av * bv, out_dtype)
        return Array([s], (), out_dtype)

    # 2D @ 2D -> 2D
    if a.ndim == 2 and b.ndim == 2:
        m, k = a.shape
        k2, n = b.shape
        if k != k2:
            raise ValueError(f"matmul shape mismatch: {a.shape} @ {b.shape}")
        data = []
        for i in range(m):
            for j in range(n):
                s = cast_scalar(0, out_dtype)
                for p in range(k):
                    av = cast_scalar(a._data[i * k + p], out_dtype)
                    bv = cast_scalar(b._data[p * n + j], out_dtype)
                    s = cast_scalar(s + av * bv, out_dtype)
                data.append(s)
        return Array(data, (m, n), out_dtype)

    # 1D @ 2D -> 1D
    if a.ndim == 1 and b.ndim == 2:
        # Prepend 1 to a's shape: (1, k) @ (k, n) -> (1, n) -> (n,)
        a2 = Array(a._data[:], (1, a.shape[0]), a.dtype)
        result = _matmul_impl(a2, b)
        return Array(result._data, (result.shape[1],), result.dtype)

    # 2D @ 1D -> 1D
    if a.ndim == 2 and b.ndim == 1:
        # Append 1 to b's shape: (m, k) @ (k, 1) -> (m, 1) -> (m,)
        b2 = Array(b._data[:], (b.shape[0], 1), b.dtype)
        result = _matmul_impl(a, b2)
        return Array(result._data, (result.shape[0],), result.dtype)

    # Batched matmul
    # Get the matrix dimensions
    a_mat = a.shape[-2:]
    b_mat = b.shape[-2:]
    batch_a = a.shape[:-2]
    batch_b = b.shape[:-2]

    if a.ndim == 1:
        a_mat = (1, a.shape[-1])
        batch_a = ()
    if b.ndim == 1:
        b_mat = (b.shape[-1], 1)
        batch_b = ()

    if a_mat[-1] != b_mat[0]:
        raise ValueError(f"matmul shape mismatch: {a.shape} @ {b.shape}")

    batch_shape = _broadcast_shapes(batch_a, batch_b) if (batch_a or batch_b) else ()
    out_mat = (a_mat[0], b_mat[1])

    if a.ndim == 1:
        out_shape = batch_shape + (out_mat[1],)
    elif b.ndim == 1:
        out_shape = batch_shape + (out_mat[0],)
    else:
        out_shape = batch_shape + out_mat

    m, k, n = a_mat[0], a_mat[-1], b_mat[1]
    batch_size = _compute_size(batch_shape) if batch_shape else 1
    mat_a_size = m * k
    mat_b_size = k * n

    data = []
    for bi in range(batch_size):
        b_idx = _unravel_index(bi, batch_shape) if batch_shape else ()
        a_bi = _broadcast_index(b_idx, batch_a, batch_shape) if batch_a else ()
        b_bi = _broadcast_index(b_idx, batch_b, batch_shape) if batch_b else ()

        for i in range(m):
            for j in range(n):
                s = cast_scalar(0, out_dtype)
                for p in range(k):
                    if a.ndim == 1:
                        a_flat = p
                    else:
                        a_full_idx = a_bi + (i, p)
                        a_flat = _ravel_index(a_full_idx, a.shape)
                    if b.ndim == 1:
                        b_flat = p
                    else:
                        b_full_idx = b_bi + (p, j)
                        b_flat = _ravel_index(b_full_idx, b.shape)
                    av = cast_scalar(a._data[a_flat], out_dtype)
                    bv = cast_scalar(b._data[b_flat], out_dtype)
                    s = cast_scalar(s + av * bv, out_dtype)
                data.append(s)

    # Remove prepended/appended dims
    if a.ndim == 1:
        # Remove the m=1 dim
        final_data = []
        for bi in range(batch_size):
            for j in range(n):
                final_data.append(data[bi * m * n + j])
        data = final_data
    elif b.ndim == 1:
        # Remove the n=1 dim
        final_data = []
        for bi in range(batch_size):
            for i in range(m):
                final_data.append(data[bi * m * n + i * n])
        data = final_data

    return Array(data, out_shape, out_dtype)
