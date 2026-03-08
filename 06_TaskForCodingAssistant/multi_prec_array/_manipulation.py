"""Manipulation functions for multi_prec_array."""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple, Union
import builtins

from ._dtypes import (
    DType, cast_scalar, result_type,
    _is_integer_dtype,
)
from ._array import (
    Array, _compute_size, _ndindex, _broadcast_shapes,
    _broadcast_index, _ravel_index, _unravel_index, _permute_dims,
)


def broadcast_arrays(*arrays: Array) -> tuple:
    """Broadcast arrays against each other."""
    if len(arrays) == 0:
        return ()
    shapes = [a.shape for a in arrays]
    bshape = _broadcast_shapes(*shapes)
    return tuple(broadcast_to(a, bshape) for a in arrays)


def broadcast_shapes(*shapes) -> Tuple[int, ...]:
    """Broadcast shapes."""
    return _broadcast_shapes(*shapes)


def broadcast_to(x: Array, /, shape: Tuple[int, ...]) -> Array:
    """Broadcast array to a given shape."""
    if isinstance(shape, int):
        shape = (shape,)
    shape = tuple(shape)
    if x.shape == shape:
        return Array(list(x._data), shape, x.dtype)
    # Validate compatibility
    _broadcast_shapes(x.shape, shape)

    size = _compute_size(shape)
    data = []
    for idx in _ndindex(shape):
        src_idx = _broadcast_index(idx, x.shape, shape)
        data.append(x._data[_ravel_index(src_idx, x.shape)])
    return Array(data, shape, x.dtype)


def concat(arrays, /, *, axis: Optional[int] = 0) -> Array:
    """Concatenate arrays along an axis."""
    arrays = list(arrays)
    if len(arrays) == 0:
        raise ValueError("Need at least one array to concatenate")

    if axis is None:
        # Flatten all and concatenate
        flat = []
        for a in arrays:
            flat.extend(a._data)
        dt = arrays[0].dtype
        for a in arrays[1:]:
            dt = result_type(dt, a.dtype)
        data = [cast_scalar(v, dt) for v in flat]
        return Array(data, (len(data),), dt)

    ndim = arrays[0].ndim
    if axis < 0:
        axis += ndim

    # Determine output dtype
    dt = arrays[0].dtype
    for a in arrays[1:]:
        dt = result_type(dt, a.dtype)

    # Determine output shape
    out_shape = list(arrays[0].shape)
    for a in arrays[1:]:
        if a.ndim != ndim:
            raise ValueError("All arrays must have the same number of dimensions")
        for i in range(ndim):
            if i == axis:
                out_shape[i] += a.shape[i]
            elif a.shape[i] != out_shape[i]:
                raise ValueError(f"Shape mismatch on non-concat axis {i}")

    out_shape = tuple(out_shape)
    data = [None] * _compute_size(out_shape)

    offset = 0
    for a in arrays:
        for idx in _ndindex(a.shape):
            out_idx = list(idx)
            out_idx[axis] += offset
            fi = _ravel_index(tuple(out_idx), out_shape)
            data[fi] = cast_scalar(a._data[_ravel_index(idx, a.shape)], dt)
        offset += a.shape[axis]

    return Array(data, out_shape, dt)


def expand_dims(x: Array, /, *, axis: Union[int, Tuple[int, ...]]) -> Array:
    """Insert one or more new axes."""
    if isinstance(axis, int):
        axis = (axis,)
    y_ndim = x.ndim + len(axis)
    # Normalize
    norm = []
    for a in axis:
        na = a + y_ndim if a < 0 else a
        if na < 0 or na >= y_ndim:
            raise IndexError(f"axis {a} out of range for expand_dims with {x.ndim}-D array")
        norm.append(na)
    if len(set(norm)) != len(norm):
        raise ValueError("repeated axis in expand_dims")
    # Build new shape by inserting 1s at sorted positions
    new_shape = list(x.shape)
    for pos in sorted(norm):
        new_shape.insert(pos, 1)
    return Array(list(x._data), tuple(new_shape), x.dtype)


def flip(x: Array, /, *, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> Array:
    """Reverse elements along an axis."""
    if axis is None:
        return Array(list(reversed(x._data)), x.shape, x.dtype)

    if isinstance(axis, int):
        axis = (axis,)

    axes = []
    for a in axis:
        if a < 0:
            a += x.ndim
        axes.append(a)

    data = [None] * len(x._data)
    for idx in _ndindex(x.shape):
        new_idx = list(idx)
        for a in axes:
            new_idx[a] = x.shape[a] - 1 - new_idx[a]
        fi_new = _ravel_index(tuple(new_idx), x.shape)
        fi_old = _ravel_index(idx, x.shape)
        data[fi_new] = x._data[fi_old]

    return Array(data, x.shape, x.dtype)


def moveaxis(x: Array, source: Union[int, Tuple[int, ...]], destination: Union[int, Tuple[int, ...]], /) -> Array:
    """Move array axes."""
    if isinstance(source, int):
        source = (source,)
    if isinstance(destination, int):
        destination = (destination,)

    ndim = x.ndim
    source = tuple(s % ndim for s in source)
    destination = tuple(d % ndim for d in destination)

    # Build permutation
    order = [n for n in range(ndim) if n not in source]
    for dst, src in sorted(zip(destination, source)):
        order.insert(dst, src)

    return permute_dims(x, tuple(order))


def permute_dims(x: Array, /, axes: Tuple[int, ...]) -> Array:
    """Permute array dimensions."""
    return _permute_dims(x, axes)


def _expand_repeats(repeats, n: int):
    """Convert repeats (int or Array) to a list of length n."""
    if isinstance(repeats, Array):
        vals = [int(v) for v in repeats._data]
        if len(vals) == 1:
            return vals * n
        return vals
    else:
        return [int(repeats)] * n


def repeat(x: Array, repeats: Union[int, Array], /, *, axis: Optional[int] = None) -> Array:
    """Repeat elements of an array."""
    if axis is None:
        # Flatten first
        flat = list(x._data)
        n = len(flat)
        reps = _expand_repeats(repeats, n)
        result = []
        for i, v in enumerate(flat):
            result.extend([v] * reps[i])
        return Array(result, (len(result),), x.dtype)

    if axis < 0:
        axis += x.ndim

    n = x.shape[axis]
    reps = _expand_repeats(repeats, n)

    new_shape = list(x.shape)
    new_shape[axis] = sum(reps)

    data = []
    for idx in _ndindex(tuple(new_shape)):
        src_idx = list(idx)
        # Find which source index this output index maps to
        cum = 0
        target = idx[axis]
        for si, r in enumerate(reps):
            if cum + r > target:
                src_idx[axis] = si
                break
            cum += r
        fi = _ravel_index(tuple(src_idx), x.shape)
        data.append(x._data[fi])

    return Array(data, tuple(new_shape), x.dtype)


def reshape(x: Array, /, shape: Tuple[int, ...], *, copy: Optional[builtins.bool] = None) -> Array:
    """Change array shape."""
    if isinstance(shape, int):
        shape = (shape,)
    shape = list(shape)

    # Handle -1
    neg_count = shape.count(-1)
    if neg_count > 1:
        raise ValueError("Can only specify one -1 in shape")
    if neg_count == 1:
        known = 1
        for s in shape:
            if s != -1:
                known *= s
        if known == 0:
            shape[shape.index(-1)] = 0
        else:
            shape[shape.index(-1)] = x.size // known

    shape = tuple(shape)
    if _compute_size(shape) != x.size:
        raise ValueError(f"Cannot reshape array of size {x.size} to shape {shape}")

    return Array(list(x._data), shape, x.dtype)


def roll(x: Array, /, shift: Union[int, Tuple[int, ...]], *, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> Array:
    """Roll array elements."""
    if axis is None:
        flat = list(x._data)
        if isinstance(shift, (tuple, list)):
            shift = shift[0]
        n = len(flat)
        if n == 0:
            return Array(flat, x.shape, x.dtype)
        shift = shift % n
        rolled = flat[-shift:] + flat[:-shift]
        return Array(rolled, x.shape, x.dtype)

    if isinstance(axis, int):
        axis = (axis,)
    if isinstance(shift, int):
        shift = (shift,) * len(axis)

    data = list(x._data)
    result = Array(data, x.shape, x.dtype)

    for ax, sh in zip(axis, shift):
        if ax < 0:
            ax += x.ndim
        new_data = [None] * len(result._data)
        for idx in _ndindex(result.shape):
            src_idx = list(idx)
            src_idx[ax] = (idx[ax] - sh) % result.shape[ax]
            fi_dst = _ravel_index(idx, result.shape)
            fi_src = _ravel_index(tuple(src_idx), result.shape)
            new_data[fi_dst] = result._data[fi_src]
        result = Array(new_data, result.shape, result.dtype)

    return result


def squeeze(x: Array, /, axis: Union[int, Tuple[int, ...]] = None) -> Array:
    """Remove singleton dimensions."""
    if axis is None:
        new_shape = tuple(s for s in x.shape if s != 1)
    else:
        if isinstance(axis, int):
            axis = (axis,)
        axis = tuple(a % x.ndim for a in axis)
        for a in axis:
            if x.shape[a] != 1:
                raise ValueError(f"Cannot squeeze axis {a} with size {x.shape[a]}")
        new_shape = tuple(s for i, s in enumerate(x.shape) if i not in axis)

    return Array(list(x._data), new_shape, x.dtype)


def stack(arrays, /, *, axis: int = 0) -> Array:
    """Stack arrays along a new axis."""
    arrays = list(arrays)
    if len(arrays) == 0:
        raise ValueError("Need at least one array to stack")

    shape = arrays[0].shape
    ndim = arrays[0].ndim
    dt = arrays[0].dtype
    for a in arrays[1:]:
        if a.shape != shape:
            raise ValueError("All arrays must have the same shape")
        dt = result_type(dt, a.dtype)

    if axis < 0:
        axis += ndim + 1

    new_shape = list(shape)
    new_shape.insert(axis, len(arrays))
    new_shape = tuple(new_shape)

    data = [None] * _compute_size(new_shape)
    for i, arr in enumerate(arrays):
        for idx in _ndindex(arr.shape):
            out_idx = list(idx)
            out_idx.insert(axis, i)
            fi = _ravel_index(tuple(out_idx), new_shape)
            data[fi] = cast_scalar(arr._data[_ravel_index(idx, arr.shape)], dt)

    return Array(data, new_shape, dt)


def tile(x: Array, repetitions: Tuple[int, ...], /) -> Array:
    """Tile an array."""
    if isinstance(repetitions, int):
        repetitions = (repetitions,)
    repetitions = tuple(repetitions)

    # Pad shapes
    ndim = builtins.max(x.ndim, len(repetitions))
    x_shape = (1,) * (ndim - x.ndim) + x.shape
    reps = (1,) * (ndim - len(repetitions)) + repetitions

    out_shape = tuple(s * r for s, r in zip(x_shape, reps))

    # Reshape x to target ndim
    if x.ndim < ndim:
        x = reshape(x, x_shape)

    data = [None] * _compute_size(out_shape)
    for idx in _ndindex(out_shape):
        src_idx = tuple(i % s for i, s in zip(idx, x_shape))
        fi_out = _ravel_index(idx, out_shape)
        fi_src = _ravel_index(src_idx, x_shape)
        data[fi_out] = x._data[fi_src]

    return Array(data, out_shape, x.dtype)


def unstack(x: Array, /, *, axis: int = 0) -> tuple:
    """Decompose array along an axis."""
    if axis < 0:
        axis += x.ndim

    n = x.shape[axis]
    new_shape = x.shape[:axis] + x.shape[axis + 1:]
    results = []
    for i in range(n):
        data = []
        for idx in _ndindex(new_shape):
            full_idx = list(idx)
            full_idx.insert(axis, i)
            fi = _ravel_index(tuple(full_idx), x.shape)
            data.append(x._data[fi])
        results.append(Array(data, new_shape, x.dtype))
    return tuple(results)
