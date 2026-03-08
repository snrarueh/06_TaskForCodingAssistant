"""Data type functions for multi_prec_array."""
from __future__ import annotations

import math
from typing import Optional, Union
import builtins

from ._dtypes import (
    DType, bool as _bool_dt, int8, int16, int32, int64,
    uint8, uint16, uint32, uint64, float32, float64,
    complex64, complex128, mpfloat, mpcomplex,
    cast_scalar, result_type, can_cast,
    _is_integer_dtype, _is_float_dtype, _is_complex_dtype,
    _is_boolean_dtype, _dtype_ranges,
    _all_dtypes, _int_dtypes, _uint_dtypes,
    _real_float_dtypes, _complex_dtypes, _numeric_dtypes,
)
from ._array import Array


def astype(x: Array, dtype: DType, /, *, copy: builtins.bool = True, device=None) -> Array:
    """Cast array to a specified dtype."""
    if not copy and x.dtype == dtype:
        return x
    data = [cast_scalar(v, dtype) for v in x._data]
    return Array(data, x.shape, dtype)


class finfo_result:
    """Machine limits for floating-point types."""
    def __init__(self, dtype: DType):
        # For complex types, report about the component float type
        if dtype == complex64:
            dtype = float32
        elif dtype == complex128:
            dtype = float64
        elif dtype == mpcomplex:
            dtype = mpfloat

        self.dtype = dtype
        if dtype == float32:
            self.bits = 32
            self.eps = 1.1920928955078125e-07
            self.max = 3.4028234663852886e+38
            self.min = -3.4028234663852886e+38
            self.smallest_normal = 1.1754943508222875e-38
        elif dtype == float64:
            self.bits = 64
            self.eps = 2.220446049250313e-16
            self.max = 1.7976931348623157e+308
            self.min = -1.7976931348623157e+308
            self.smallest_normal = 2.2250738585072014e-308
        elif dtype == mpfloat:
            import mpmath
            self.bits = mpmath.mp.prec
            self.eps = float(mpmath.power(2, -(mpmath.mp.prec - 1)))
            self.max = float('inf')
            self.min = float('-inf')
            self.smallest_normal = float(mpmath.power(2, -(2**(mpmath.mp.prec - 2))))
        else:
            raise TypeError(f"finfo not supported for {dtype}")

    def __repr__(self):
        return f"finfo(dtype={self.dtype}, bits={self.bits}, eps={self.eps})"


def finfo(type: Union[DType, Array], /) -> finfo_result:
    """Machine limits for floating-point types."""
    if isinstance(type, Array):
        type = type.dtype
    return finfo_result(type)


class iinfo_result:
    """Machine limits for integer types."""
    def __init__(self, dtype: DType):
        self.dtype = dtype
        if dtype in _dtype_ranges:
            lo, hi = _dtype_ranges[dtype]
            self.min = lo
            self.max = hi
            self.bits = dtype.nbits
        else:
            raise TypeError(f"iinfo not supported for {dtype}")

    def __repr__(self):
        return f"iinfo(dtype={self.dtype}, min={self.min}, max={self.max})"


def iinfo(type: Union[DType, Array], /) -> iinfo_result:
    """Machine limits for integer types."""
    if isinstance(type, Array):
        type = type.dtype
    return iinfo_result(type)


def isdtype(dtype: DType, kind: Union[DType, str, tuple]) -> builtins.bool:
    """Test dtype against a kind/category."""
    if isinstance(kind, DType):
        return dtype == kind

    if isinstance(kind, str):
        kind = (kind,)

    for k in kind:
        if isinstance(k, DType):
            if dtype == k:
                return True
        elif k == "bool":
            if dtype == _bool_dt:
                return True
        elif k == "signed integer":
            if dtype in _int_dtypes:
                return True
        elif k == "unsigned integer":
            if dtype in _uint_dtypes:
                return True
        elif k == "integral":
            if dtype in _int_dtypes or dtype in _uint_dtypes:
                return True
        elif k == "real floating":
            if dtype in _real_float_dtypes:
                return True
        elif k == "complex floating":
            if dtype in _complex_dtypes:
                return True
        elif k == "numeric":
            if dtype in _numeric_dtypes:
                return True
        else:
            raise ValueError(f"Unknown kind {k!r}")

    return False


# re-export result_type and can_cast
result_type = result_type
can_cast = can_cast
