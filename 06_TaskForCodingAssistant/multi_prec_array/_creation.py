"""Creation functions for multi_prec_array."""
from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple, Union
import builtins

import mpmath

from ._dtypes import (
    DType, bool as _bool_dt, int8, int16, int32, int64,
    uint8, uint16, uint32, uint64, float32, float64,
    complex64, complex128, mpfloat, mpcomplex,
    cast_scalar, _scalar_to_dtype, result_type,
    _is_integer_dtype, _is_float_dtype, _is_complex_dtype,
)
from ._array import Array, _compute_size, _broadcast_shapes


def _default_dtype_for(value):
    """Get default dtype for a value."""
    if isinstance(value, builtins.bool):
        return _bool_dt
    elif isinstance(value, int):
        return int64
    elif isinstance(value, float):
        return float64
    elif isinstance(value, complex):
        return complex128
    elif isinstance(value, mpmath.mpf):
        return mpfloat
    elif isinstance(value, mpmath.mpc):
        return mpcomplex
    return float64


def _infer_dtype_from_sequence(obj):
    """Infer dtype from a nested Python sequence."""
    if isinstance(obj, (builtins.bool, int, float, complex, mpmath.mpf, mpmath.mpc)):
        return _default_dtype_for(obj)
    if isinstance(obj, (list, tuple)):
        if len(obj) == 0:
            return float64
        dtypes = [_infer_dtype_from_sequence(x) for x in obj]
        dt = dtypes[0]
        for d in dtypes[1:]:
            try:
                dt = result_type(dt, d)
            except TypeError:
                # Cross-kind promotion for sequence inference
                dt = _cross_kind_promote(dt, d)
        return dt
    if isinstance(obj, Array):
        return obj.dtype
    return float64


def _cross_kind_promote(d1, d2):
    """Handle cross-kind type promotion for sequence dtype inference."""
    # Determine the 'higher' kind: complex > float > int > bool
    def _kind_rank(d):
        if _is_complex_dtype(d):
            return 3
        if _is_float_dtype(d):
            return 2
        if _is_integer_dtype(d):
            return 1
        return 0  # bool

    r1, r2 = _kind_rank(d1), _kind_rank(d2)
    
    # If one is mp-type, result should be mp
    if d1 in (mpfloat, mpcomplex) or d2 in (mpfloat, mpcomplex):
        if r1 >= 3 or r2 >= 3:
            return mpcomplex
        return mpfloat
    
    # Complex wins
    if r1 >= 3 or r2 >= 3:
        # int/float + complex → complex128
        higher_complex = complex128
        if d1 == complex64 and r2 <= 1:
            higher_complex = complex64
        if d2 == complex64 and r1 <= 1:
            higher_complex = complex64
        return higher_complex
    
    # Float wins over int
    if r1 >= 2 or r2 >= 2:
        if d1 == float64 or d2 == float64:
            return float64
        return float32
    
    # Both int or bool — shouldn't get here since result_type handles same-kind
    return float64


def _flatten_sequence(obj):
    """Flatten a nested sequence to a list and return (flat_list, shape)."""
    if isinstance(obj, (builtins.bool, int, float, complex, mpmath.mpf, mpmath.mpc)):
        return [obj], ()
    if isinstance(obj, Array):
        return list(obj._data), obj.shape

    if not isinstance(obj, (list, tuple)):
        return [obj], ()

    if len(obj) == 0:
        return [], (0,)

    sub_results = [_flatten_sequence(x) for x in obj]
    sub_shapes = [s for _, s in sub_results]

    # Check all sub-shapes are the same
    if len(set(sub_shapes)) > 1:
        raise ValueError(f"Inconsistent sub-array shapes: {sub_shapes}")

    flat = []
    for data, _ in sub_results:
        flat.extend(data)

    shape = (len(obj),) + sub_shapes[0]
    return flat, shape


def asarray(
    obj,
    /,
    *,
    dtype: Optional[DType] = None,
    device=None,
    copy: Optional[builtins.bool] = None,
) -> Array:
    """Convert input to an array."""
    if device is not None and device != "cpu":
        raise ValueError(f"Only 'cpu' device is supported, got {device!r}")

    if isinstance(obj, Array):
        if dtype is None:
            dtype = obj.dtype
        if dtype == obj.dtype and copy is not True:
            if copy is False:
                return obj
            # Return a copy
            return Array(list(obj._data), obj.shape, obj.dtype)
        # Cast
        data = [cast_scalar(v, dtype) for v in obj._data]
        return Array(data, obj.shape, dtype)

    # Python scalar
    if isinstance(obj, (builtins.bool, int, float, complex, mpmath.mpf, mpmath.mpc)):
        if dtype is None:
            dtype = _default_dtype_for(obj)
        return Array([cast_scalar(obj, dtype)], (), dtype)

    # Sequence
    flat, shape = _flatten_sequence(obj)

    if dtype is None:
        dtype = _infer_dtype_from_sequence(obj)

    data = [cast_scalar(v, dtype) for v in flat]
    return Array(data, shape, dtype)


def arange(
    start,
    /,
    stop=None,
    step=1,
    *,
    dtype: Optional[DType] = None,
    device=None,
) -> Array:
    """Return evenly spaced values within a given interval."""
    if device is not None and device != "cpu":
        raise ValueError(f"Only 'cpu' device supported")

    if stop is None:
        stop = start
        start = 0

    if dtype is None:
        # Infer from arguments
        vals = [start, stop, step]
        has_float = any(isinstance(v, float) for v in vals)
        has_complex = any(isinstance(v, complex) for v in vals)
        has_mp = any(isinstance(v, mpmath.mpf) for v in vals)
        if has_mp:
            dtype = mpfloat
        elif has_complex:
            dtype = complex128
        elif has_float:
            dtype = float64
        else:
            dtype = int64

    # Generate values
    data = []
    current = start
    if step > 0:
        while current < stop:
            data.append(cast_scalar(current, dtype))
            current = current + step
    elif step < 0:
        while current > stop:
            data.append(cast_scalar(current, dtype))
            current = current + step
    else:
        raise ValueError("step must not be zero")

    return Array(data, (len(data),), dtype)


def empty(
    shape,
    *,
    dtype: Optional[DType] = None,
    device=None,
) -> Array:
    """Return a new array of given shape without initializing entries."""
    if dtype is None:
        dtype = float64
    if isinstance(shape, int):
        shape = (shape,)
    shape = tuple(shape)
    size = _compute_size(shape)
    data = [cast_scalar(0, dtype)] * size
    return Array(data, shape, dtype)


def empty_like(
    x: Array,
    /,
    *,
    dtype: Optional[DType] = None,
    device=None,
    shape=None,
) -> Array:
    """Return a new array with same shape/dtype as x without initializing."""
    if dtype is None:
        dtype = x.dtype
    if shape is None:
        shape = x.shape
    if isinstance(shape, int):
        shape = (shape,)
    return empty(shape, dtype=dtype, device=device)


def eye(
    n_rows: int,
    n_cols: Optional[int] = None,
    /,
    *,
    k: int = 0,
    dtype: Optional[DType] = None,
    device=None,
) -> Array:
    """Return a 2-D array with ones on the diagonal."""
    if dtype is None:
        dtype = float64
    if n_cols is None:
        n_cols = n_rows

    data = []
    for i in range(n_rows):
        for j in range(n_cols):
            if j - i == k:
                data.append(cast_scalar(1, dtype))
            else:
                data.append(cast_scalar(0, dtype))

    return Array(data, (n_rows, n_cols), dtype)


def from_dlpack(x, /, *, device=None, copy=None):
    """Create an array from a DLPack capsule."""
    raise NotImplementedError("DLPack not supported")


def full(
    shape,
    fill_value,
    *,
    dtype: Optional[DType] = None,
    device=None,
) -> Array:
    """Return a new array filled with fill_value."""
    if isinstance(shape, int):
        shape = (shape,)
    shape = tuple(shape)

    if dtype is None:
        dtype = _default_dtype_for(fill_value)

    val = cast_scalar(fill_value, dtype)
    size = _compute_size(shape)
    data = [val] * size
    return Array(data, shape, dtype)


def full_like(
    x: Array,
    /,
    fill_value,
    *,
    dtype: Optional[DType] = None,
    device=None,
    shape=None,
) -> Array:
    """Return a filled array with same shape/dtype as x."""
    if dtype is None:
        dtype = x.dtype
    if shape is None:
        shape = x.shape
    if isinstance(shape, int):
        shape = (shape,)
    return full(shape, fill_value, dtype=dtype, device=device)


def linspace(
    start,
    stop,
    /,
    num: int,
    *,
    dtype: Optional[DType] = None,
    device=None,
    endpoint: builtins.bool = True,
) -> Array:
    """Return evenly spaced numbers over a specified interval."""
    if dtype is None:
        dtype = float64

    if num == 0:
        return Array([], (0,), dtype)

    if num == 1:
        return Array([cast_scalar(start, dtype)], (1,), dtype)

    if endpoint:
        step = (stop - start) / (num - 1)
    else:
        step = (stop - start) / num

    data = []
    for i in range(num):
        if i == 0:
            val = start
        elif endpoint and i == num - 1:
            val = stop
        else:
            if endpoint:
                val = start + (stop - start) * (i / (num - 1))
            else:
                val = start + (stop - start) * (i / num)
        data.append(cast_scalar(val, dtype))

    return Array(data, (num,), dtype)


def meshgrid(*arrays: Array, indexing: str = "xy") -> tuple:
    """Return coordinate matrices from coordinate vectors."""
    if len(arrays) == 0:
        return ()

    ndim = len(arrays)
    shapes = [a.shape[0] for a in arrays]

    if indexing == "xy" and ndim >= 2:
        # Swap first two
        shapes_for_grid = [shapes[1], shapes[0]] + shapes[2:]
    else:
        shapes_for_grid = shapes

    out_shape = tuple(shapes_for_grid)
    result = []

    for i, arr in enumerate(arrays):
        data = []
        for idx in _ndindex_helper(out_shape):
            if indexing == "xy" and ndim >= 2:
                if i == 0:
                    val_idx = idx[1]
                elif i == 1:
                    val_idx = idx[0]
                else:
                    val_idx = idx[i]
            else:
                val_idx = idx[i]
            data.append(arr._data[val_idx])
        result.append(Array(data, out_shape, arr.dtype))

    return tuple(result)


def _ndindex_helper(shape):
    """Generate all multi-indices for a shape."""
    size = _compute_size(shape)
    for i in range(size):
        yield _unravel(i, shape)


def _unravel(flat, shape):
    idx = []
    for s in reversed(shape):
        idx.append(flat % s)
        flat //= s
    return tuple(reversed(idx))


def ones(
    shape,
    *,
    dtype: Optional[DType] = None,
    device=None,
) -> Array:
    """Return a new array of given shape filled with ones."""
    if dtype is None:
        dtype = float64
    return full(shape, 1, dtype=dtype, device=device)


def ones_like(
    x: Array,
    /,
    *,
    dtype: Optional[DType] = None,
    device=None,
    shape=None,
) -> Array:
    """Return array of ones with same shape/dtype as x."""
    if dtype is None:
        dtype = x.dtype
    if shape is None:
        shape = x.shape
    if isinstance(shape, int):
        shape = (shape,)
    return ones(shape, dtype=dtype, device=device)


def tril(x: Array, /, *, k: int = 0) -> Array:
    """Return the lower triangular part."""
    if x.ndim < 2:
        raise ValueError("tril requires at least 2-D array")
    data = list(x._data)
    batch_shape = x.shape[:-2]
    m, n = x.shape[-2], x.shape[-1]
    mat_size = m * n
    batch_size = _compute_size(batch_shape)

    for b in range(batch_size):
        offset = b * mat_size
        for i in range(m):
            for j in range(n):
                if j > i + k:
                    data[offset + i * n + j] = cast_scalar(0, x.dtype)

    return Array(data, x.shape, x.dtype)


def triu(x: Array, /, *, k: int = 0) -> Array:
    """Return the upper triangular part."""
    if x.ndim < 2:
        raise ValueError("triu requires at least 2-D array")
    data = list(x._data)
    batch_shape = x.shape[:-2]
    m, n = x.shape[-2], x.shape[-1]
    mat_size = m * n
    batch_size = _compute_size(batch_shape)

    for b in range(batch_size):
        offset = b * mat_size
        for i in range(m):
            for j in range(n):
                if j < i + k:
                    data[offset + i * n + j] = cast_scalar(0, x.dtype)

    return Array(data, x.shape, x.dtype)


def zeros(
    shape,
    *,
    dtype: Optional[DType] = None,
    device=None,
) -> Array:
    """Return a new array of given shape filled with zeros."""
    if dtype is None:
        dtype = float64
    return full(shape, 0, dtype=dtype, device=device)


def zeros_like(
    x: Array,
    /,
    *,
    dtype: Optional[DType] = None,
    device=None,
    shape=None,
) -> Array:
    """Return array of zeros with same shape/dtype as x."""
    if dtype is None:
        dtype = x.dtype
    if shape is None:
        shape = x.shape
    if isinstance(shape, int):
        shape = (shape,)
    return zeros(shape, dtype=dtype, device=device)
