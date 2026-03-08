"""Sorting functions for multi_prec_array."""
from __future__ import annotations

from typing import Optional
import builtins

from ._dtypes import DType, int64, cast_scalar
from ._array import Array, _compute_size, _ndindex, _ravel_index


def sort(x: Array, /, *, axis: int = -1, descending: builtins.bool = False, stable: builtins.bool = True) -> Array:
    """Sort array elements."""
    if x.ndim == 0:
        return Array(list(x._data), x.shape, x.dtype)

    if axis < 0:
        axis += x.ndim

    # Build output
    data = list(x._data)
    result = Array(data, x.shape, x.dtype)

    # Sort along axis
    outer_shape = x.shape[:axis] + x.shape[axis + 1:]
    for outer_idx in _ndindex(outer_shape):
        # Gather values along axis
        indices = []
        values = []
        for i in range(x.shape[axis]):
            full_idx = list(outer_idx)
            full_idx.insert(axis, i)
            fi = _ravel_index(tuple(full_idx), x.shape)
            indices.append(fi)
            values.append(x._data[fi])

        # Sort the values
        try:
            sorted_values = sorted(values, reverse=descending)
        except TypeError:
            sorted_values = values  # Can't sort, leave as-is

        for fi, sv in zip(indices, sorted_values):
            result._data[fi] = sv

    return result


def argsort(x: Array, /, *, axis: int = -1, descending: builtins.bool = False, stable: builtins.bool = True) -> Array:
    """Indices that would sort an array."""
    if x.ndim == 0:
        return Array([0], x.shape, int64)

    if axis < 0:
        axis += x.ndim

    data = [0] * len(x._data)
    result = Array(data, x.shape, int64)

    outer_shape = x.shape[:axis] + x.shape[axis + 1:]
    for outer_idx in _ndindex(outer_shape):
        values = []
        for i in range(x.shape[axis]):
            full_idx = list(outer_idx)
            full_idx.insert(axis, i)
            fi = _ravel_index(tuple(full_idx), x.shape)
            values.append((x._data[fi], i))

        try:
            sorted_indices = sorted(range(len(values)), key=lambda k: values[k][0], reverse=descending)
        except TypeError:
            sorted_indices = list(range(len(values)))

        for pos, orig_i in enumerate(sorted_indices):
            full_idx = list(outer_idx)
            full_idx.insert(axis, pos)
            fi = _ravel_index(tuple(full_idx), x.shape)
            result._data[fi] = orig_i

    return result
