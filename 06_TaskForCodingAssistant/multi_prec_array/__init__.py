"""multi_prec_array – Array API 2025.12 conformant pure-Python implementation.

Provides 16 data types: the 14 standard dtypes plus mpfloat and mpcomplex
backed by mpmath.mpf / mpmath.mpc for arbitrary-precision arithmetic.
"""
from __future__ import annotations

__array_api_version__ = "2025.12"

# ---- Data types ----
from ._dtypes import (
    DType,
    bool,
    int8, int16, int32, int64,
    uint8, uint16, uint32, uint64,
    float32, float64,
    complex64, complex128,
    mpfloat, mpcomplex,
)

# ---- Array class ----
from ._array import Array

# ---- Constants ----
from ._constants import e, inf, nan, newaxis, pi

# ---- Creation functions ----
from ._creation import (
    asarray, arange, empty, empty_like, eye,
    from_dlpack,
    full, full_like,
    linspace, meshgrid,
    ones, ones_like,
    tril, triu,
    zeros, zeros_like,
)

# ---- Elementwise functions ----
from ._elementwise import (
    abs, acos, acosh, add, asin, asinh, atan, atan2, atanh,
    bitwise_and, bitwise_left_shift, bitwise_invert, bitwise_or,
    bitwise_right_shift, bitwise_xor,
    ceil, clip, conj, copysign, cos, cosh,
    divide, equal, exp, expm1,
    floor, floor_divide,
    greater, greater_equal, hypot,
    imag, isfinite, isinf, isnan,
    less, less_equal,
    log, log1p, log2, log10, logaddexp,
    logical_and, logical_not, logical_or, logical_xor,
    maximum, minimum, multiply,
    negative, nextafter, not_equal,
    positive, pow,
    real, reciprocal, remainder, round,
    sign, signbit, sin, sinh, square, sqrt, subtract,
    tan, tanh, trunc,
)

# ---- Data type functions ----
from ._data_type_funcs import (
    astype, finfo, iinfo, isdtype, result_type, can_cast,
)

# ---- Manipulation functions ----
from ._manipulation import (
    broadcast_arrays, broadcast_shapes, broadcast_to,
    concat, expand_dims, flip,
    moveaxis, permute_dims,
    repeat, reshape, roll,
    squeeze, stack, tile, unstack,
)

# ---- Searching functions ----
from ._searching import (
    argmax, argmin,
    count_nonzero, nonzero,
    searchsorted, where,
)

# ---- Sorting functions ----
from ._sorting import sort, argsort

# ---- Set functions ----
from ._set_functions import (
    unique_all, unique_counts, unique_inverse, unique_values,
    isin,
)

# ---- Statistical functions ----
from ._statistical import (
    cumulative_sum, cumulative_prod,
    max, mean, min,
    prod, std, sum, var,
)

# ---- Utility functions ----
from ._utility import all, any, diff

# ---- Indexing functions ----
from ._indexing import take, take_along_axis

# ---- Linear algebra functions ----
from ._linalg import matmul, matrix_transpose, tensordot, vecdot

# ---- Linear algebra extension submodule ----
from . import linalg

# ---- Inspection API ----
from ._inspection import __array_namespace_info__
