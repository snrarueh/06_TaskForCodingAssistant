"""Data type definitions for multi_prec_array."""
from __future__ import annotations

import math
import struct
from typing import Any, Optional

import mpmath


# ---------------------------------------------------------------------------
# DType class
# ---------------------------------------------------------------------------
class DType:
    """Represents an array data type."""

    __slots__ = ("_name", "_kind", "_nbits", "_py_type", "_is_mp")

    def __init__(self, name: str, kind: str, nbits: int, py_type: type, is_mp: bool = False):
        self._name = name
        self._kind = kind
        self._nbits = nbits
        self._py_type = py_type
        self._is_mp = is_mp

    # --- public attributes ---------------------------------------------------
    @property
    def name(self) -> str:
        return self._name

    @property
    def kind(self) -> str:
        return self._kind

    @property
    def nbits(self) -> int:
        return self._nbits

    @property
    def py_type(self) -> type:
        return self._py_type

    @property
    def is_mp(self) -> bool:
        return self._is_mp

    # --- dunder methods required by the spec ---------------------------------
    def __eq__(self, other):
        if isinstance(other, DType):
            return self._name == other._name
        return NotImplemented

    def __ne__(self, other):
        if isinstance(other, DType):
            return self._name != other._name
        return NotImplemented

    def __hash__(self):
        return hash(self._name)

    def __repr__(self):
        return f"multi_prec_array.{self._name}"

    def __str__(self):
        return self._name


# ---------------------------------------------------------------------------
# All 16 data type singletons
# ---------------------------------------------------------------------------
bool = DType("bool", "bool", 8, builtins_bool := __builtins__["bool"] if isinstance(__builtins__, dict) else getattr(__builtins__, "bool"))
# Fix: use a reliable reference to builtin bool
import builtins as _builtins

bool = DType("bool", "bool", 8, _builtins.bool)

int8 = DType("int8", "signed integer", 8, int)
int16 = DType("int16", "signed integer", 16, int)
int32 = DType("int32", "signed integer", 32, int)
int64 = DType("int64", "signed integer", 64, int)

uint8 = DType("uint8", "unsigned integer", 8, int)
uint16 = DType("uint16", "unsigned integer", 16, int)
uint32 = DType("uint32", "unsigned integer", 32, int)
uint64 = DType("uint64", "unsigned integer", 64, int)

float32 = DType("float32", "real floating", 32, float)
float64 = DType("float64", "real floating", 64, float)

complex64 = DType("complex64", "complex floating", 64, complex)
complex128 = DType("complex128", "complex floating", 128, complex)

mpfloat = DType("mpfloat", "real floating", 256, mpmath.mpf, is_mp=True)
mpcomplex = DType("mpcomplex", "complex floating", 512, mpmath.mpc, is_mp=True)


# ---------------------------------------------------------------------------
# Dtype helpers
# ---------------------------------------------------------------------------
_all_dtypes = (
    bool, int8, int16, int32, int64, uint8, uint16, uint32, uint64,
    float32, float64, complex64, complex128, mpfloat, mpcomplex,
)

_name_to_dtype = {d.name: d for d in _all_dtypes}

_int_dtypes = (int8, int16, int32, int64)
_uint_dtypes = (uint8, uint16, uint32, uint64)
_all_int_dtypes = _int_dtypes + _uint_dtypes
_real_float_dtypes = (float32, float64, mpfloat)
_complex_dtypes = (complex64, complex128, mpcomplex)
_float_dtypes = _real_float_dtypes + _complex_dtypes
_numeric_dtypes = _all_int_dtypes + _float_dtypes

_signed_integer_dtypes = _int_dtypes
_unsigned_integer_dtypes = _uint_dtypes
_integral_dtypes = _all_int_dtypes
_boolean_dtypes = (bool,)

# Ranges for integer types
_dtype_ranges = {
    int8: (-128, 127),
    int16: (-32768, 32767),
    int32: (-2147483648, 2147483647),
    int64: (-9223372036854775808, 9223372036854775807),
    uint8: (0, 255),
    uint16: (0, 65535),
    uint32: (0, 4294967295),
    uint64: (0, 18446744073709551615),
}


# ---------------------------------------------------------------------------
# Type promotion table
# ---------------------------------------------------------------------------
_promotion_table = {
    # bool
    (bool, bool): bool,
    # bool + numeric → numeric
    (bool, int8): int8,
    (bool, int16): int16,
    (bool, int32): int32,
    (bool, int64): int64,
    (bool, uint8): uint8,
    (bool, uint16): uint16,
    (bool, uint32): uint32,
    (bool, uint64): uint64,
    (bool, float32): float32,
    (bool, float64): float64,
    (bool, complex64): complex64,
    (bool, complex128): complex128,
    (bool, mpfloat): mpfloat,
    (bool, mpcomplex): mpcomplex,
    # signed integers
    (int8, int8): int8,
    (int8, int16): int16,
    (int8, int32): int32,
    (int8, int64): int64,
    (int16, int16): int16,
    (int16, int32): int32,
    (int16, int64): int64,
    (int32, int32): int32,
    (int32, int64): int64,
    (int64, int64): int64,
    # unsigned integers
    (uint8, uint8): uint8,
    (uint8, uint16): uint16,
    (uint8, uint32): uint32,
    (uint8, uint64): uint64,
    (uint16, uint16): uint16,
    (uint16, uint32): uint32,
    (uint16, uint64): uint64,
    (uint32, uint32): uint32,
    (uint32, uint64): uint64,
    (uint64, uint64): uint64,
    # mixed signed/unsigned
    (int8, uint8): int16,
    (int8, uint16): int32,
    (int8, uint32): int64,
    (int16, uint8): int16,
    (int16, uint16): int32,
    (int16, uint32): int64,
    (int32, uint8): int32,
    (int32, uint16): int32,
    (int32, uint32): int64,
    (int64, uint8): int64,
    (int64, uint16): int64,
    (int64, uint32): int64,
    # floats
    (float32, float32): float32,
    (float32, float64): float64,
    (float64, float64): float64,
    # complex
    (complex64, complex64): complex64,
    (complex64, complex128): complex128,
    (complex128, complex128): complex128,
    # mixed float/complex
    (float32, complex64): complex64,
    (float32, complex128): complex128,
    (float64, complex64): complex128,
    (float64, complex128): complex128,
    # mpfloat promotions: mpfloat above float64
    (mpfloat, mpfloat): mpfloat,
    (float32, mpfloat): mpfloat,
    (float64, mpfloat): mpfloat,
    # mpcomplex promotions: mpcomplex above complex128
    (mpcomplex, mpcomplex): mpcomplex,
    (complex64, mpcomplex): mpcomplex,
    (complex128, mpcomplex): mpcomplex,
    # mpfloat + any_complex -> mpcomplex
    (mpfloat, complex64): mpcomplex,
    (mpfloat, complex128): mpcomplex,
    (mpfloat, mpcomplex): mpcomplex,
    # int + float -> float (optional but useful)
    # These are implementation-defined per spec
}

# Make the table symmetric
_symmetric = {}
for (d1, d2), res in _promotion_table.items():
    _symmetric[(d2, d1)] = res
_promotion_table.update(_symmetric)


def _result_type_two(d1: DType, d2: DType) -> DType:
    key = (d1, d2)
    if key in _promotion_table:
        return _promotion_table[key]
    # Try reverse
    rkey = (d2, d1)
    if rkey in _promotion_table:
        return _promotion_table[rkey]
    raise TypeError(f"No type promotion defined for {d1} and {d2}")


def result_type(*dtypes_or_arrays) -> DType:
    """Determine the result dtype from inputs.

    Supports DType objects, Array objects, and Python scalar types
    (bool, int, float, complex). Scalar types use weak-type promotion:
    they only upgrade the kind, not the width.
    """
    from ._array import Array
    import mpmath as _mpmath

    # Kind hierarchy: bool=0, integer=1, real_float=2, complex_float=3
    _kind_rank = {
        "bool": 0,
        "signed integer": 1,
        "unsigned integer": 1,
        "real floating": 2,
        "complex floating": 3,
    }
    _scalar_kind = {
        _builtins.bool: 0,
        int: 1,
        float: 2,
        complex: 3,
    }
    # Default dtypes when a scalar "kind" forces an upgrade
    _kind_default = {
        0: bool,   # bool kind
        1: int64,  # integer kind
        2: float64,  # float kind
        3: complex128,  # complex kind
    }

    dtypes = []
    scalar_kinds = []

    for x in dtypes_or_arrays:
        if isinstance(x, DType):
            dtypes.append(x)
        elif isinstance(x, Array):
            dtypes.append(x.dtype)
        elif isinstance(x, type) and x in _scalar_kind:
            scalar_kinds.append(_scalar_kind[x])
        elif isinstance(x, (_builtins.bool, int, float, complex)):
            # Actual scalar value — use its type
            for t in (_builtins.bool, int, float, complex):
                if isinstance(x, t):
                    scalar_kinds.append(_scalar_kind[t])
                    break
        elif isinstance(x, _mpmath.mpf):
            scalar_kinds.append(2)  # real floating kind
        elif isinstance(x, _mpmath.mpc):
            scalar_kinds.append(3)  # complex floating kind
        elif isinstance(x, type) and x is _mpmath.mpf:
            scalar_kinds.append(2)
        elif isinstance(x, type) and x is _mpmath.mpc:
            scalar_kinds.append(3)
        else:
            raise TypeError(f"Expected DType or Array, got {type(x)}")

    if not dtypes and not scalar_kinds:
        raise TypeError("At least one dtype or array is required")

    # If only scalar types (no dtypes/arrays), convert to default dtypes
    if not dtypes:
        max_kind = max(scalar_kinds)
        return _kind_default[max_kind]

    # Promote all concrete dtypes together
    dt = dtypes[0]
    for d in dtypes[1:]:
        dt = _result_type_two(dt, d)

    # Apply scalar kind constraint: if a scalar kind is higher than
    # the dtype kind, upgrade to the default dtype for that kind,
    # then promote with the existing result.
    if scalar_kinds:
        max_scalar_kind = max(scalar_kinds)
        dt_kind_rank = _kind_rank.get(dt.kind, 1)
        if max_scalar_kind > dt_kind_rank:
            # Scalar kind is higher — promote dt to the target kind
            if max_scalar_kind == 2:  # float
                # Promote the existing dtype to a float
                if dt_kind_rank <= 1:
                    dt = float64
            elif max_scalar_kind == 3:  # complex
                if dt_kind_rank == 2:
                    # float → complex (same width)
                    if dt == float32:
                        dt = complex64
                    elif dt == float64:
                        dt = complex128
                    elif dt == mpfloat:
                        dt = mpcomplex
                    else:
                        dt = complex128
                elif dt_kind_rank <= 1:
                    dt = complex128

    return dt


# ---------------------------------------------------------------------------
# Casting / conversion helpers
# ---------------------------------------------------------------------------
def _clamp_int(value: int, dtype: DType) -> int:
    lo, hi = _dtype_ranges[dtype]
    nbits = dtype.nbits
    if dtype.kind == "unsigned integer":
        return value & ((1 << nbits) - 1)
    else:
        # signed: two's complement wrap
        mask = (1 << nbits) - 1
        val = value & mask
        if val >= (1 << (nbits - 1)):
            val -= (1 << nbits)
        return val


def _to_float32(value: float) -> float:
    """Clamp a float to float32 precision."""
    if math.isnan(value) or math.isinf(value):
        return value
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except (OverflowError, struct.error):
        return math.copysign(math.inf, value)


def _to_complex64(value: complex) -> complex:
    return complex(_to_float32(value.real), _to_float32(value.imag))


def cast_scalar(value, target_dtype: DType):
    """Cast a Python scalar to match the target dtype's storage semantics."""
    if target_dtype == bool:
        return _builtins.bool(value)
    elif target_dtype.kind in ("signed integer", "unsigned integer"):
        v = value.real if isinstance(value, (complex, mpmath.mpc)) else value
        return _clamp_int(int(v), target_dtype)
    elif target_dtype == float32:
        v = value.real if isinstance(value, (complex, mpmath.mpc)) else value
        return _to_float32(float(v))
    elif target_dtype == float64:
        v = value.real if isinstance(value, (complex, mpmath.mpc)) else value
        return float(v)
    elif target_dtype == complex64:
        c = complex(value)
        return _to_complex64(c)
    elif target_dtype == complex128:
        return complex(value)
    elif target_dtype == mpfloat:
        if isinstance(value, mpmath.mpf):
            return value
        if isinstance(value, mpmath.mpc):
            return mpmath.mpf(value.real)
        if isinstance(value, complex):
            return mpmath.mpf(value.real)
        return mpmath.mpf(value)
    elif target_dtype == mpcomplex:
        if isinstance(value, mpmath.mpc):
            return value
        if isinstance(value, complex):
            return mpmath.mpc(value.real, value.imag)
        return mpmath.mpc(value)
    else:
        raise TypeError(f"Unknown dtype {target_dtype}")


def _scalar_to_dtype(value) -> DType:
    """Infer the default dtype for a Python scalar."""
    if isinstance(value, _builtins.bool):
        return bool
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
    else:
        raise TypeError(f"Cannot infer dtype for {type(value)}")


def can_cast(from_, to, /) -> _builtins.bool:
    """Check if one dtype can be cast to another following type promotion rules."""
    if isinstance(from_, DType):
        from_dt = from_
    else:
        from ._array import Array
        if isinstance(from_, Array):
            from_dt = from_.dtype
        else:
            raise TypeError(f"Expected DType or Array, got {type(from_)}")
    if not isinstance(to, DType):
        raise TypeError(f"Expected DType, got {type(to)}")

    if from_dt == to:
        return True

    try:
        result = _result_type_two(from_dt, to)
        return result == to
    except TypeError:
        return False


def _is_integer_dtype(dt: DType) -> _builtins.bool:
    return dt.kind in ("signed integer", "unsigned integer")


def _is_float_dtype(dt: DType) -> _builtins.bool:
    return dt.kind == "real floating"


def _is_complex_dtype(dt: DType) -> _builtins.bool:
    return dt.kind == "complex floating"


def _is_numeric_dtype(dt: DType) -> _builtins.bool:
    return dt in _numeric_dtypes


def _is_boolean_dtype(dt: DType) -> _builtins.bool:
    return dt == bool
