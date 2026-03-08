"""Set functions for multi_prec_array."""
from __future__ import annotations

from collections import namedtuple
from typing import Optional
import builtins

from ._dtypes import DType, int64, bool as _bool_dt, cast_scalar
from ._array import Array, _ndindex, _ravel_index

UniqueAllResult = namedtuple("UniqueAllResult", ["values", "indices", "inverse_indices", "counts"])
UniqueCountsResult = namedtuple("UniqueCountsResult", ["values", "counts"])
UniqueInverseResult = namedtuple("UniqueInverseResult", ["values", "inverse_indices"])


def unique_all(x: Array, /) -> tuple:
    """Unique elements, indices, inverse indices, and counts."""
    flat = list(x._data)
    seen = []
    seen_set = []
    indices = []
    inverse = [0] * len(flat)
    counts_dict = {}

    for i, v in enumerate(flat):
        found = False
        for j, s in enumerate(seen):
            if _eq(v, s):
                inverse[i] = j
                counts_dict[j] += 1
                found = True
                break
        if not found:
            idx = len(seen)
            seen.append(v)
            indices.append(i)
            inverse[i] = idx
            counts_dict[idx] = 1

    values = Array(seen, (len(seen),), x.dtype)
    indices_arr = Array(indices, (len(indices),), int64)
    inverse_arr = Array(inverse, x.shape, int64)
    counts = Array([counts_dict[i] for i in range(len(seen))], (len(seen),), int64)

    return UniqueAllResult(values, indices_arr, inverse_arr, counts)


def unique_counts(x: Array, /) -> UniqueCountsResult:
    """Unique elements and their counts."""
    r = unique_all(x)
    return UniqueCountsResult(r.values, r.counts)


def unique_inverse(x: Array, /) -> UniqueInverseResult:
    """Unique elements and inverse indices."""
    r = unique_all(x)
    return UniqueInverseResult(r.values, r.inverse_indices)


def unique_values(x: Array, /) -> Array:
    """Unique elements only."""
    values, _, _, _ = unique_all(x)
    return values


def isin(x, test_elements, /, *, invert: builtins.bool = False) -> Array:
    """Test membership."""
    # Handle scalar inputs
    if not isinstance(x, Array):
        x = Array([x], (), _bool_dt if isinstance(x, builtins.bool) else int64)
    if not isinstance(test_elements, Array):
        test_elements = Array([test_elements], (1,), x.dtype)
    test_flat = list(test_elements._data)
    data = []
    for v in x._data:
        found = any(_eq(v, t) for t in test_flat)
        if invert:
            found = not found
        data.append(found)
    return Array(data, x.shape, _bool_dt)


def _eq(a, b) -> builtins.bool:
    """Equality check that handles NaN."""
    try:
        return a == b
    except (TypeError, ValueError):
        return False
