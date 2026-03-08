"""Utility functions for multi_prec_array."""
from __future__ import annotations

from typing import Optional, Tuple, Union
import builtins

from ._dtypes import DType, bool as _bool_dt, cast_scalar, result_type
from ._array import Array, _compute_size, _ndindex, _ravel_index
from ._searching import _inner_indices


def all(x: Array, /, *, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: builtins.bool = False) -> Array:
    """Test whether all elements are truthy."""
    if axis is None:
        result = builtins.all(builtins.bool(v) for v in x._data)
        shape = (1,) * x.ndim if keepdims else ()
        return Array([result], shape, _bool_dt)

    if isinstance(axis, int):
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

    data = []
    for outer_idx in _ndindex(out_shape):
        vals = list(_inner_indices(x.shape, axes, outer_idx, keepdims))
        result = builtins.all(builtins.bool(x._data[_ravel_index(idx, x.shape)]) for idx in vals)
        data.append(result)

    return Array(data, out_shape, _bool_dt)


def any(x: Array, /, *, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: builtins.bool = False) -> Array:
    """Test whether any element is truthy."""
    if axis is None:
        result = builtins.any(builtins.bool(v) for v in x._data)
        shape = (1,) * x.ndim if keepdims else ()
        return Array([result], shape, _bool_dt)

    if isinstance(axis, int):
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

    data = []
    for outer_idx in _ndindex(out_shape):
        vals = list(_inner_indices(x.shape, axes, outer_idx, keepdims))
        result = builtins.any(builtins.bool(x._data[_ravel_index(idx, x.shape)]) for idx in vals)
        data.append(result)

    return Array(data, out_shape, _bool_dt)


def diff(x: Array, /, *, axis: int = -1, n: int = 1, prepend: Optional[Array] = None, append: Optional[Array] = None) -> Array:
    """N-th discrete difference."""
    if axis < 0:
        axis += x.ndim

    # Handle prepend/append
    from ._manipulation import concat
    arrays = []
    if prepend is not None:
        arrays.append(prepend)
    arrays.append(x)
    if append is not None:
        arrays.append(append)

    if len(arrays) > 1:
        x = concat(arrays, axis=axis)

    result = x
    for _ in range(n):
        new_len = result.shape[axis] - 1
        if new_len <= 0:
            new_shape = result.shape[:axis] + (0,) + result.shape[axis + 1:]
            return Array([], new_shape, result.dtype)

        new_shape = result.shape[:axis] + (new_len,) + result.shape[axis + 1:]
        data = [None] * _compute_size(new_shape)

        outer_shape = result.shape[:axis] + result.shape[axis + 1:]
        for outer_idx in _ndindex(outer_shape):
            for i in range(new_len):
                idx1 = list(outer_idx)
                idx1.insert(axis, i + 1)
                idx2 = list(outer_idx)
                idx2.insert(axis, i)

                fi1 = _ravel_index(tuple(idx1), result.shape)
                fi2 = _ravel_index(tuple(idx2), result.shape)

                out_idx = list(outer_idx)
                out_idx.insert(axis, i)
                fi_out = _ravel_index(tuple(out_idx), new_shape)

                v1 = result._data[fi1]
                v2 = result._data[fi2]
                data[fi_out] = cast_scalar(v1 - v2, result.dtype)

        result = Array(data, new_shape, result.dtype)

    return result
