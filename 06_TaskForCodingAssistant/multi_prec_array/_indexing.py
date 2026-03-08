"""Indexing functions for multi_prec_array."""
from __future__ import annotations

from typing import Optional
import builtins

from ._dtypes import DType, int64, cast_scalar
from ._array import Array, _compute_size, _ndindex, _ravel_index


def take(x: Array, indices: Array, /, *, axis: Optional[int] = None) -> Array:
    """Select elements along an axis."""
    if axis is None:
        # Flatten x first
        flat = list(x._data)
        data = []
        for v in indices._data:
            idx = int(v)
            if idx < 0:
                idx += len(flat)
            data.append(flat[idx])
        return Array(data, indices.shape, x.dtype)

    if axis < 0:
        axis += x.ndim

    out_shape = x.shape[:axis] + indices.shape + x.shape[axis + 1:]
    data = [None] * _compute_size(out_shape)

    # For each outer index...
    before = x.shape[:axis]
    after = x.shape[axis + 1:]
    idx_shape = indices.shape

    for before_idx in _ndindex(before):
        for idx_idx in _ndindex(idx_shape):
            for after_idx in _ndindex(after):
                i = int(indices._data[_ravel_index(idx_idx, idx_shape)])
                if i < 0:
                    i += x.shape[axis]
                src_idx = before_idx + (i,) + after_idx
                dst_idx = before_idx + idx_idx + after_idx
                fi_src = _ravel_index(src_idx, x.shape)
                fi_dst = _ravel_index(dst_idx, out_shape)
                data[fi_dst] = x._data[fi_src]

    return Array(data, out_shape, x.dtype)


def take_along_axis(x: Array, indices: Array, /, *, axis: int = -1) -> Array:
    """Select elements using an index array along an axis."""
    if axis < 0:
        axis += x.ndim

    out_shape = indices.shape
    data = [None] * _compute_size(out_shape)

    for idx in _ndindex(out_shape):
        i = int(indices._data[_ravel_index(idx, out_shape)])
        if i < 0:
            i += x.shape[axis]
        src_idx = list(idx)
        src_idx[axis] = i
        fi_src = _ravel_index(tuple(src_idx), x.shape)
        fi_dst = _ravel_index(idx, out_shape)
        data[fi_dst] = x._data[fi_src]

    return Array(data, out_shape, x.dtype)
