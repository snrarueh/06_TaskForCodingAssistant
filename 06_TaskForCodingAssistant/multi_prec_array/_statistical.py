"""Statistical functions for multi_prec_array."""
from __future__ import annotations

import math
from typing import Optional, Tuple, Union
import builtins

import mpmath


def _isnan(v):
    """Check if a scalar is NaN."""
    try:
        if isinstance(v, (mpmath.mpf, mpmath.mpc)):
            return mpmath.isnan(v) if isinstance(v, mpmath.mpf) else (mpmath.isnan(v.real) or mpmath.isnan(v.imag))
        if isinstance(v, complex):
            return math.isnan(v.real) or math.isnan(v.imag)
        return math.isnan(float(v))
    except (TypeError, ValueError):
        return False

from ._dtypes import (
    DType, bool as _bool_dt, int64, uint64, float64, cast_scalar, result_type,
    _is_integer_dtype, _is_float_dtype, _is_complex_dtype, _dtype_ranges,
    _int_dtypes, _uint_dtypes,
)
from ._array import Array, _compute_size, _ndindex, _ravel_index


def _reduce_axes(x: Array, axis, keepdims):
    """Compute shapes and index generators for reduction operations."""
    if axis is None:
        axes = tuple(range(x.ndim))
    elif isinstance(axis, int):
        axes = (axis % x.ndim,)
    else:
        axes = tuple(a % x.ndim for a in axis)

    out_shape = []
    for i, s in enumerate(x.shape):
        if i in axes:
            if keepdims:
                out_shape.append(1)
        else:
            out_shape.append(s)
    out_shape = tuple(out_shape)

    return axes, out_shape


def _gather_along_axes(x, axes, outer_idx, keepdims):
    """Gather values along reduction axes for a given outer index."""
    ndim = len(x.shape)
    reduction_dims = [x.shape[a] for a in sorted(axes)]
    values = []

    for inner in _ndindex(tuple(reduction_dims)):
        full_idx = [0] * ndim
        inner_i = 0
        outer_i = 0
        for d in range(ndim):
            if d in axes:
                full_idx[d] = inner[inner_i]
                inner_i += 1
            else:
                if keepdims:
                    full_idx[d] = outer_idx[d]
                else:
                    full_idx[d] = outer_idx[outer_i]
                    outer_i += 1
        fi = _ravel_index(tuple(full_idx), x.shape)
        values.append(x._data[fi])
    return values


def _accumulation_dtype(x_dtype, dtype_kwarg=None):
    """Determine the result dtype for sum/prod accumulations."""
    if dtype_kwarg is not None:
        return dtype_kwarg
    if _is_integer_dtype(x_dtype):
        # Use int64 or uint64 as default
        if x_dtype in _uint_dtypes:
            return uint64
        return int64
    return x_dtype


def cumulative_sum(x: Array, /, *, axis: Optional[int] = None, dtype: Optional[DType] = None, include_initial: builtins.bool = False) -> Array:
    """Cumulative sum along an axis."""
    if dtype is None:
        dtype = _accumulation_dtype(x.dtype)

    if axis is None:
        if x.ndim != 1:
            raise ValueError("axis must be specified for ndim > 1")
        axis = 0

    if axis < 0:
        axis += x.ndim

    outer_shape = x.shape[:axis] + x.shape[axis + 1:]
    n = x.shape[axis]

    if include_initial:
        new_n = n + 1
    else:
        new_n = n

    out_shape = x.shape[:axis] + (new_n,) + x.shape[axis + 1:]
    data = [None] * _compute_size(out_shape)

    for outer_idx in _ndindex(outer_shape):
        cumsum = cast_scalar(0, dtype)
        for i in range(new_n):
            out_full = list(outer_idx)
            out_full.insert(axis, i)

            if include_initial:
                if i == 0:
                    fi_out = _ravel_index(tuple(out_full), out_shape)
                    data[fi_out] = cumsum
                else:
                    in_full = list(outer_idx)
                    in_full.insert(axis, i - 1)
                    fi_in = _ravel_index(tuple(in_full), x.shape)
                    cumsum = cast_scalar(cumsum + cast_scalar(x._data[fi_in], dtype), dtype)
                    fi_out = _ravel_index(tuple(out_full), out_shape)
                    data[fi_out] = cumsum
            else:
                in_full = list(outer_idx)
                in_full.insert(axis, i)
                fi_in = _ravel_index(tuple(in_full), x.shape)
                cumsum = cast_scalar(cumsum + cast_scalar(x._data[fi_in], dtype), dtype)
                fi_out = _ravel_index(tuple(out_full), out_shape)
                data[fi_out] = cumsum

    return Array(data, out_shape, dtype)


def cumulative_prod(x: Array, /, *, axis: Optional[int] = None, dtype: Optional[DType] = None, include_initial: builtins.bool = False) -> Array:
    """Cumulative product along an axis."""
    if dtype is None:
        dtype = _accumulation_dtype(x.dtype)

    if axis is None:
        if x.ndim != 1:
            raise ValueError("axis must be specified for ndim > 1")
        axis = 0

    if axis < 0:
        axis += x.ndim

    outer_shape = x.shape[:axis] + x.shape[axis + 1:]
    n = x.shape[axis]

    if include_initial:
        new_n = n + 1
    else:
        new_n = n

    out_shape = x.shape[:axis] + (new_n,) + x.shape[axis + 1:]
    data = [None] * _compute_size(out_shape)

    for outer_idx in _ndindex(outer_shape):
        cumprod = cast_scalar(1, dtype)
        for i in range(new_n):
            out_full = list(outer_idx)
            out_full.insert(axis, i)

            if include_initial:
                if i == 0:
                    fi_out = _ravel_index(tuple(out_full), out_shape)
                    data[fi_out] = cumprod
                else:
                    in_full = list(outer_idx)
                    in_full.insert(axis, i - 1)
                    fi_in = _ravel_index(tuple(in_full), x.shape)
                    cumprod = cast_scalar(cumprod * cast_scalar(x._data[fi_in], dtype), dtype)
                    fi_out = _ravel_index(tuple(out_full), out_shape)
                    data[fi_out] = cumprod
            else:
                in_full = list(outer_idx)
                in_full.insert(axis, i)
                fi_in = _ravel_index(tuple(in_full), x.shape)
                cumprod = cast_scalar(cumprod * cast_scalar(x._data[fi_in], dtype), dtype)
                fi_out = _ravel_index(tuple(out_full), out_shape)
                data[fi_out] = cumprod

    return Array(data, out_shape, dtype)


def max(x: Array, /, *, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: builtins.bool = False) -> Array:
    """Maximum value."""
    axes, out_shape = _reduce_axes(x, axis, keepdims)

    if x.size == 0:
        return Array([], out_shape, x.dtype)

    data = []
    for outer_idx in _ndindex(out_shape):
        values = _gather_along_axes(x, axes, outer_idx, keepdims)
        m = values[0]
        for v in values[1:]:
            if _isnan(v):
                m = v
                break
            if not _isnan(m) and v > m:
                m = v
        data.append(cast_scalar(m, x.dtype))

    return Array(data, out_shape, x.dtype)


def mean(x: Array, /, *, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: builtins.bool = False) -> Array:
    """Arithmetic mean."""
    axes, out_shape = _reduce_axes(x, axis, keepdims)
    n = 1
    for a in axes:
        n *= x.shape[a]

    data = []
    for outer_idx in _ndindex(out_shape):
        values = _gather_along_axes(x, axes, outer_idx, keepdims)
        s = cast_scalar(0, x.dtype)
        for v in values:
            s = s + v
        if n == 0:
            data.append(cast_scalar(float('nan'), x.dtype))
        else:
            data.append(cast_scalar(s / n, x.dtype))

    return Array(data, out_shape, x.dtype)


def min(x: Array, /, *, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: builtins.bool = False) -> Array:
    """Minimum value."""
    axes, out_shape = _reduce_axes(x, axis, keepdims)

    if x.size == 0:
        return Array([], out_shape, x.dtype)

    data = []
    for outer_idx in _ndindex(out_shape):
        values = _gather_along_axes(x, axes, outer_idx, keepdims)
        m = values[0]
        for v in values[1:]:
            if _isnan(v):
                m = v
                break
            if not _isnan(m) and v < m:
                m = v
        data.append(cast_scalar(m, x.dtype))

    return Array(data, out_shape, x.dtype)


def prod(x: Array, /, *, axis: Optional[Union[int, Tuple[int, ...]]] = None, dtype: Optional[DType] = None, keepdims: builtins.bool = False) -> Array:
    """Product of elements."""
    if dtype is None:
        dtype = _accumulation_dtype(x.dtype)

    axes, out_shape = _reduce_axes(x, axis, keepdims)

    data = []
    for outer_idx in _ndindex(out_shape):
        values = _gather_along_axes(x, axes, outer_idx, keepdims)
        p = cast_scalar(1, dtype)
        for v in values:
            p = cast_scalar(p * cast_scalar(v, dtype), dtype)
        data.append(p)

    return Array(data, out_shape, dtype)


def std(x: Array, /, *, axis: Optional[Union[int, Tuple[int, ...]]] = None, correction: Union[int, float] = 0.0, keepdims: builtins.bool = False) -> Array:
    """Standard deviation."""
    v = var(x, axis=axis, correction=correction, keepdims=keepdims)
    import math as _math
    data = []
    for val in v._data:
        if isinstance(val, mpmath.mpf):
            data.append(mpmath.sqrt(val))
        elif isinstance(val, mpmath.mpc):
            data.append(mpmath.sqrt(val))
        elif isinstance(val, complex):
            import cmath
            data.append(cmath.sqrt(val))
        else:
            data.append(_math.sqrt(val))
    return Array(data, v.shape, v.dtype)


def sum(x: Array, /, *, axis: Optional[Union[int, Tuple[int, ...]]] = None, dtype: Optional[DType] = None, keepdims: builtins.bool = False) -> Array:
    """Sum of elements."""
    if dtype is None:
        dtype = _accumulation_dtype(x.dtype)

    axes, out_shape = _reduce_axes(x, axis, keepdims)

    data = []
    for outer_idx in _ndindex(out_shape):
        values = _gather_along_axes(x, axes, outer_idx, keepdims)
        s = cast_scalar(0, dtype)
        for v in values:
            s = cast_scalar(s + cast_scalar(v, dtype), dtype)
        data.append(s)

    return Array(data, out_shape, dtype)


def var(x: Array, /, *, axis: Optional[Union[int, Tuple[int, ...]]] = None, correction: Union[int, float] = 0.0, keepdims: builtins.bool = False) -> Array:
    """Variance."""
    axes, out_shape = _reduce_axes(x, axis, keepdims)
    n = 1
    for a in axes:
        n *= x.shape[a]

    data = []
    for outer_idx in _ndindex(out_shape):
        values = _gather_along_axes(x, axes, outer_idx, keepdims)
        if n == 0:
            data.append(cast_scalar(float('nan'), x.dtype))
            continue
        # Compute mean
        s = cast_scalar(0, x.dtype)
        for v in values:
            s = s + v
        m = s / n
        # Compute variance
        var_sum = cast_scalar(0, x.dtype)
        for v in values:
            diff = v - m
            if isinstance(diff, complex):
                var_sum = var_sum + diff.real ** 2 + diff.imag ** 2
            else:
                var_sum = var_sum + diff * diff
        denom = n - correction
        if denom <= 0:
            data.append(cast_scalar(float('nan'), x.dtype))
        else:
            data.append(cast_scalar(var_sum / denom, x.dtype))

    # For complex dtypes, variance returns real float
    from ._dtypes import complex64, complex128, mpcomplex as _mpcomplex, float32, mpfloat as _mpfloat
    out_dtype = x.dtype
    if x.dtype == complex64:
        out_dtype = float32
    elif x.dtype == complex128:
        out_dtype = float64
    elif x.dtype == _mpcomplex:
        out_dtype = _mpfloat

    if out_dtype != x.dtype:
        data = [cast_scalar(v, out_dtype) for v in data]

    return Array(data, out_shape, out_dtype)
