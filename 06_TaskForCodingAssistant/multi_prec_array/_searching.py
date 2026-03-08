"""Searching functions for multi_prec_array."""
from __future__ import annotations

import math
from typing import Optional, Tuple, Union
import builtins

from ._dtypes import (
    DType, bool as _bool_dt, int64, cast_scalar, result_type,
    _is_integer_dtype, _is_float_dtype, _is_complex_dtype,
)
from ._array import (
    Array, _compute_size, _ndindex, _ravel_index, _unravel_index,
    _broadcast_shapes, _broadcast_index, _scalar_type_to_dtype,
)


def argmax(x: Array, /, *, axis: Optional[int] = None, keepdims: builtins.bool = False) -> Array:
    """Index of maximum value."""
    if axis is None:
        best_idx = 0
        best_val = x._data[0]
        for i, v in enumerate(x._data):
            if _gt_for_argmax(v, best_val):
                best_val = v
                best_idx = i
        shape = (1,) * x.ndim if keepdims else ()
        return Array([best_idx], shape, int64)

    if axis < 0:
        axis += x.ndim

    out_shape = list(x.shape)
    out_shape.pop(axis)
    if keepdims:
        kd_shape = list(x.shape)
        kd_shape[axis] = 1
        out_shape_final = tuple(kd_shape)
    else:
        out_shape_final = tuple(out_shape)

    data = []
    for outer_idx in _ndindex(tuple(out_shape)):
        best_idx = 0
        best_val = None
        for i in range(x.shape[axis]):
            full_idx = list(outer_idx)
            full_idx.insert(axis, i)
            fi = _ravel_index(tuple(full_idx), x.shape)
            v = x._data[fi]
            if best_val is None or _gt_for_argmax(v, best_val):
                best_val = v
                best_idx = i
        data.append(best_idx)

    return Array(data, out_shape_final, int64)


def argmin(x: Array, /, *, axis: Optional[int] = None, keepdims: builtins.bool = False) -> Array:
    """Index of minimum value."""
    if axis is None:
        best_idx = 0
        best_val = x._data[0]
        for i, v in enumerate(x._data):
            if _lt_for_argmin(v, best_val):
                best_val = v
                best_idx = i
        shape = (1,) * x.ndim if keepdims else ()
        return Array([best_idx], shape, int64)

    if axis < 0:
        axis += x.ndim

    out_shape = list(x.shape)
    out_shape.pop(axis)
    if keepdims:
        kd_shape = list(x.shape)
        kd_shape[axis] = 1
        out_shape_final = tuple(kd_shape)
    else:
        out_shape_final = tuple(out_shape)

    data = []
    for outer_idx in _ndindex(tuple(out_shape)):
        best_idx = 0
        best_val = None
        for i in range(x.shape[axis]):
            full_idx = list(outer_idx)
            full_idx.insert(axis, i)
            fi = _ravel_index(tuple(full_idx), x.shape)
            v = x._data[fi]
            if best_val is None or _lt_for_argmin(v, best_val):
                best_val = v
                best_idx = i
        data.append(best_idx)

    return Array(data, out_shape_final, int64)


def _gt_for_argmax(a, b):
    try:
        return a > b
    except TypeError:
        return False


def _lt_for_argmin(a, b):
    try:
        return a < b
    except TypeError:
        return False


def count_nonzero(x: Array, /, *, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: builtins.bool = False) -> Array:
    """Count non-zero elements."""
    if axis is None:
        count = sum(1 for v in x._data if v)
        shape = (1,) * x.ndim if keepdims else ()
        return Array([count], shape, int64)

    if isinstance(axis, int):
        axis = (axis,)
    axis = tuple(a % x.ndim for a in axis)

    out_shape = tuple(s for i, s in enumerate(x.shape) if i not in axis)
    if keepdims:
        out_shape = tuple(1 if i in axis else s for i, s in enumerate(x.shape))

    data = []
    for outer_idx in _ndindex(out_shape):
        count = 0
        # Map outer_idx back
        for inner_idx in _inner_indices(x.shape, axis, outer_idx, keepdims):
            fi = _ravel_index(inner_idx, x.shape)
            if x._data[fi]:
                count += 1
        data.append(count)

    return Array(data, out_shape, int64)


def _inner_indices(shape, axes, outer_idx, keepdims):
    """Generate all indices along the reduced axes."""
    ndim = len(shape)
    reduction_shapes = [shape[a] for a in sorted(axes)]
    for inner in _ndindex(tuple(reduction_shapes)):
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
        yield tuple(full_idx)


def nonzero(x: Array, /) -> Tuple[Array, ...]:
    """Indices of non-zero elements."""
    if x.ndim == 0:
        raise ValueError("nonzero requires at least 1-D array")

    indices = [[] for _ in range(x.ndim)]
    for idx in _ndindex(x.shape):
        fi = _ravel_index(idx, x.shape)
        if x._data[fi]:
            for d in range(x.ndim):
                indices[d].append(idx[d])

    return tuple(Array(idx_list, (len(idx_list),), int64) for idx_list in indices)


def searchsorted(x1: Array, x2, /, *, side: str = "left", sorter: Optional[Array] = None) -> Array:
    """Find insertion points for sorted array."""
    import bisect

    # x2 can be an Array or a Python scalar (0-d result)
    scalar_input = not isinstance(x2, Array)
    if scalar_input:
        x2 = Array([x2], (), x1.dtype)

    if sorter is not None:
        sorted_data = [x1._data[int(s)] for s in sorter._data]
    else:
        sorted_data = list(x1._data)

    data = []
    for v in x2._data:
        if side == "left":
            idx = bisect.bisect_left(sorted_data, v)
        else:
            idx = bisect.bisect_right(sorted_data, v)
        data.append(idx)

    return Array(data, x2.shape, int64)


def where(condition: Array, x1: Array, x2: Array, /) -> Array:
    """Select elements based on condition."""
    # Handle scalar inputs
    if not isinstance(x1, Array) and isinstance(x2, Array):
        dt = _scalar_type_to_dtype(x1, x2.dtype)
        x1 = Array([cast_scalar(x1, dt)], (), dt)
    elif not isinstance(x2, Array) and isinstance(x1, Array):
        dt = _scalar_type_to_dtype(x2, x1.dtype)
        x2 = Array([cast_scalar(x2, dt)], (), dt)
    out_dtype = result_type(x1.dtype, x2.dtype)
    out_shape = _broadcast_shapes(condition.shape, x1.shape, x2.shape)

    data = []
    for idx in _ndindex(out_shape):
        ci = _broadcast_index(idx, condition.shape, out_shape)
        i1 = _broadcast_index(idx, x1.shape, out_shape)
        i2 = _broadcast_index(idx, x2.shape, out_shape)
        cond = condition._data[_ravel_index(ci, condition.shape)]
        if cond:
            data.append(cast_scalar(x1._data[_ravel_index(i1, x1.shape)], out_dtype))
        else:
            data.append(cast_scalar(x2._data[_ravel_index(i2, x2.shape)], out_dtype))

    return Array(data, out_shape, out_dtype)
