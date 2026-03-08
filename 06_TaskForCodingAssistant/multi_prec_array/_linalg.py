"""Linear algebra functions for multi_prec_array."""
from __future__ import annotations

from typing import Optional, Tuple, Union
import builtins
import mpmath

from ._dtypes import DType, cast_scalar, result_type
from ._array import Array, _compute_size, _ndindex, _ravel_index, _matmul_impl, _permute_dims
from ._manipulation import broadcast_shapes


def matmul(x1: Array, x2: Array, /) -> Array:
    """Matrix product of two arrays."""
    return _matmul_impl(x1, x2)


def matrix_transpose(x: Array, /) -> Array:
    """Transpose of a matrix (or stack of matrices)."""
    if x.ndim < 2:
        raise ValueError("matrix_transpose requires at least 2 dimensions")
    perm = list(range(x.ndim))
    perm[-1], perm[-2] = perm[-2], perm[-1]
    return _permute_dims(x, tuple(perm))


def tensordot(x1: Array, x2: Array, /, *, axes: Union[int, Tuple] = 2) -> Array:
    """Tensor dot product."""
    out_dtype = result_type(x1.dtype, x2.dtype)

    if isinstance(axes, int):
        axes_x1 = list(range(x1.ndim - axes, x1.ndim))
        axes_x2 = list(range(0, axes))
    else:
        axes_x1, axes_x2 = axes
        if isinstance(axes_x1, int):
            axes_x1 = [axes_x1]
        if isinstance(axes_x2, int):
            axes_x2 = [axes_x2]
        axes_x1 = list(axes_x1)
        axes_x2 = list(axes_x2)

    # Normalize negative axes
    axes_x1 = [a % x1.ndim if x1.ndim > 0 else a for a in axes_x1]
    axes_x2 = [a % x2.ndim if x2.ndim > 0 else a for a in axes_x2]

    # Check contracted dimensions match
    for a1, a2 in zip(axes_x1, axes_x2):
        if x1.shape[a1] != x2.shape[a2]:
            raise ValueError(f"Contracted dimensions don't match: {x1.shape[a1]} vs {x2.shape[a2]}")

    # Output shape: non-contracted dims of x1 followed by non-contracted dims of x2
    free_x1 = [i for i in range(x1.ndim) if i not in axes_x1]
    free_x2 = [i for i in range(x2.ndim) if i not in axes_x2]

    out_shape = tuple(x1.shape[i] for i in free_x1) + tuple(x2.shape[i] for i in free_x2)

    # Contract dimensions
    contract_shape = tuple(x1.shape[a] for a in axes_x1)
    contract_size = _compute_size(contract_shape)

    out_shape_x1 = tuple(x1.shape[i] for i in free_x1)
    out_shape_x2 = tuple(x2.shape[i] for i in free_x2)

    data = [None] * _compute_size(out_shape)

    for idx1 in _ndindex(out_shape_x1):
        for idx2 in _ndindex(out_shape_x2):
            s = cast_scalar(0, out_dtype)
            for cidx in _ndindex(contract_shape):
                # Build full index for x1
                full_x1 = [0] * x1.ndim
                fi = 0
                ci = 0
                for d in range(x1.ndim):
                    if d in axes_x1:
                        full_x1[d] = cidx[axes_x1.index(d)]
                    else:
                        full_x1[d] = idx1[fi]
                        fi += 1

                # Build full index for x2
                full_x2 = [0] * x2.ndim
                fi = 0
                for d in range(x2.ndim):
                    if d in axes_x2:
                        full_x2[d] = cidx[axes_x2.index(d)]
                    else:
                        full_x2[d] = idx2[fi]
                        fi += 1

                v1 = cast_scalar(x1._data[_ravel_index(tuple(full_x1), x1.shape)], out_dtype)
                v2 = cast_scalar(x2._data[_ravel_index(tuple(full_x2), x2.shape)], out_dtype)
                s = cast_scalar(s + v1 * v2, out_dtype)

            out_idx = idx1 + idx2
            fi_out = _ravel_index(out_idx, out_shape)
            data[fi_out] = s

    return Array(data, out_shape, out_dtype)


def vecdot(x1: Array, x2: Array, /, *, axis: int = -1) -> Array:
    """Vector dot product along an axis."""
    out_dtype = result_type(x1.dtype, x2.dtype)

    if axis < 0:
        axis1 = axis + x1.ndim
        axis2 = axis + x2.ndim
    else:
        axis1 = axis
        axis2 = axis

    if x1.shape[axis1] != x2.shape[axis2]:
        raise ValueError(f"Vector lengths don't match: {x1.shape[axis1]} vs {x2.shape[axis2]}")

    # Broadcast non-contracted dimensions
    shape1 = list(x1.shape)
    shape2 = list(x2.shape)
    k = shape1.pop(axis1)
    shape2.pop(axis2)

    out_shape = broadcast_shapes(tuple(shape1), tuple(shape2))

    data = []
    for idx in _ndindex(out_shape):
        s = cast_scalar(0, out_dtype)
        idx1 = list(idx[:len(shape1)] if len(shape1) <= len(idx) else (1,) * (len(shape1) - len(idx)) + list(idx))
        idx2 = list(idx[:len(shape2)] if len(shape2) <= len(idx) else (1,) * (len(shape2) - len(idx)) + list(idx))

        # Determine broadcast indices
        from ._array import _broadcast_index
        bi1 = _broadcast_index(idx, tuple(shape1), out_shape)
        bi2 = _broadcast_index(idx, tuple(shape2), out_shape)

        for i in range(k):
            # Insert the contracted dimension back
            full_idx1 = list(bi1)
            full_idx1.insert(axis1 if axis1 >= 0 else axis1 + x1.ndim, i)
            full_idx2 = list(bi2)
            full_idx2.insert(axis2 if axis2 >= 0 else axis2 + x2.ndim, i)

            v1 = cast_scalar(x1._data[_ravel_index(tuple(full_idx1), x1.shape)], out_dtype)
            v2 = cast_scalar(x2._data[_ravel_index(tuple(full_idx2), x2.shape)], out_dtype)

            # For complex, vecdot conjugates x1
            if isinstance(v1, (complex, mpmath.mpc)):
                v1 = v1.conjugate() if isinstance(v1, complex) else mpmath.conj(v1)
            s = cast_scalar(s + v1 * v2, out_dtype)

        data.append(s)

    return Array(data, out_shape, out_dtype)
