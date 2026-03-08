"""Elementwise functions for multi_prec_array."""
from __future__ import annotations

import math
import cmath
from typing import Optional, Union
import builtins

import mpmath

from ._dtypes import (
    DType, bool as _bool_dt, int8, int16, int32, int64,
    uint8, uint16, uint32, uint64, float32, float64,
    complex64, complex128, mpfloat, mpcomplex,
    cast_scalar, result_type, _scalar_to_dtype,
    _is_integer_dtype, _is_float_dtype, _is_complex_dtype,
    _is_boolean_dtype, _is_numeric_dtype,
)
from ._array import (
    Array, _compute_size, _ndindex, _broadcast_shapes,
    _broadcast_index, _ravel_index, _ensure_array,
    _binary_op, _comparison_op, _scalar_type_to_dtype,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_binary_inputs(x1, x2):
    """Convert Python scalars to 0-d Arrays for binary elementwise functions."""
    if not isinstance(x1, Array) and not isinstance(x2, Array):
        raise TypeError("At least one operand must be an Array")
    if isinstance(x1, Array) and not isinstance(x2, Array):
        dt = _scalar_type_to_dtype(x2, x1.dtype)
        x2 = Array([cast_scalar(x2, dt)], (), dt)
    elif isinstance(x2, Array) and not isinstance(x1, Array):
        dt = _scalar_type_to_dtype(x1, x2.dtype)
        x1 = Array([cast_scalar(x1, dt)], (), dt)
    return x1, x2


def _apply_unary(x: Array, func, out_dtype=None) -> Array:
    """Apply a function element-wise to an array."""
    if out_dtype is None:
        out_dtype = x.dtype
    data = [cast_scalar(func(v), out_dtype) for v in x._data]
    return Array(data, x.shape, out_dtype)


def _apply_binary(x1: Array, x2: Array, func, out_dtype=None) -> Array:
    """Apply a function element-wise to two arrays with broadcasting."""
    if out_dtype is None:
        out_dtype = result_type(x1.dtype, x2.dtype)
    out_shape = _broadcast_shapes(x1.shape, x2.shape)
    data = []
    for idx in _ndindex(out_shape):
        i1 = _broadcast_index(idx, x1.shape, out_shape)
        i2 = _broadcast_index(idx, x2.shape, out_shape)
        v1 = x1._data[_ravel_index(i1, x1.shape)]
        v2 = x2._data[_ravel_index(i2, x2.shape)]
        data.append(cast_scalar(func(v1, v2), out_dtype))
    return Array(data, out_shape, out_dtype)


def _math_func(val, func_real, func_complex=None, func_mp=None):
    """Apply the appropriate math function based on value type."""
    if isinstance(val, (mpmath.mpf, mpmath.mpc)):
        if func_mp:
            return func_mp(val)
        return getattr(mpmath, func_real.__name__ if hasattr(func_real, '__name__') else 'mpf')(val)
    if isinstance(val, complex):
        if func_complex:
            return func_complex(val)
        return getattr(cmath, func_real.__name__)(val)
    return func_real(val)


def _is_nan(v):
    """Check if a scalar is NaN."""
    try:
        if isinstance(v, (mpmath.mpf, mpmath.mpc)):
            return mpmath.isnan(v) if isinstance(v, mpmath.mpf) else (mpmath.isnan(v.real) or mpmath.isnan(v.imag))
        if isinstance(v, complex):
            return math.isnan(v.real) or math.isnan(v.imag)
        return math.isnan(v)
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Trigonometric functions
# ---------------------------------------------------------------------------
def _mp_or_py(val, py_real, py_complex, mp_func_name):
    """Dispatch to Python math/cmath or mpmath based on type."""
    if isinstance(val, mpmath.mpc):
        return getattr(mpmath, mp_func_name)(val)
    if isinstance(val, mpmath.mpf):
        try:
            result = getattr(mpmath, mp_func_name)(val)
            # If real input produced a complex result, it's out of domain
            if isinstance(result, mpmath.mpc):
                if result.imag == 0:
                    return result.real
                return mpmath.mpf('nan')
            return result
        except (ValueError, ZeroDivisionError):
            return mpmath.mpf('nan')
    if isinstance(val, complex):
        try:
            return py_complex(val)
        except (ValueError, ZeroDivisionError):
            return complex(float('nan'), float('nan'))
        except OverflowError:
            return complex(float('inf'), float('inf'))
    try:
        return py_real(val)
    except (ValueError, ZeroDivisionError):
        return float('nan')
    except OverflowError:
        return float('inf')


def abs(x: Array, /) -> Array:
    """Element-wise absolute value."""
    if _is_complex_dtype(x.dtype):
        if x.dtype == complex64:
            od = float32
        elif x.dtype == complex128:
            od = float64
        else:
            od = mpfloat
        return _apply_unary(x, lambda v: builtins.abs(v), od)
    return _apply_unary(x, builtins.abs)


def acos(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: _mp_or_py(v, math.acos, cmath.acos, 'acos'))


def acosh(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: _mp_or_py(v, math.acosh, cmath.acosh, 'acosh'))


def add(x1: Array, x2: Array, /) -> Array:
    return _binary_op(x1, x2, lambda a, b: a + b)


def asin(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: _mp_or_py(v, math.asin, cmath.asin, 'asin'))


def asinh(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: _mp_or_py(v, math.asinh, cmath.asinh, 'asinh'))


def atan(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: _mp_or_py(v, math.atan, cmath.atan, 'atan'))


def atan2(x1: Array, x2: Array, /) -> Array:
    """Two-argument inverse tangent."""
    x1, x2 = _normalize_binary_inputs(x1, x2)
    out_dtype = result_type(x1.dtype, x2.dtype)
    def _atan2(a, b):
        if isinstance(a, (mpmath.mpf, mpmath.mpc)):
            return mpmath.atan2(a, b)
        return math.atan2(a, b)
    return _apply_binary(x1, x2, _atan2, out_dtype)


def atanh(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: _mp_or_py(v, math.atanh, cmath.atanh, 'atanh'))


def bitwise_and(x1: Array, x2: Array, /) -> Array:
    x1, x2 = _normalize_binary_inputs(x1, x2)
    dt = result_type(x1.dtype, x2.dtype)
    if dt == _bool_dt:
        return _apply_binary(x1, x2, lambda a, b: a and b, _bool_dt)
    return _apply_binary(x1, x2, lambda a, b: a & b, dt)


def bitwise_left_shift(x1: Array, x2: Array, /) -> Array:
    x1, x2 = _normalize_binary_inputs(x1, x2)
    dt = result_type(x1.dtype, x2.dtype)
    return _apply_binary(x1, x2, lambda a, b: cast_scalar(a << b, dt), dt)


def bitwise_invert(x: Array, /) -> Array:
    if x.dtype == _bool_dt:
        return _apply_unary(x, lambda v: not v)
    return _apply_unary(x, lambda v: cast_scalar(~v, x.dtype))


def bitwise_or(x1: Array, x2: Array, /) -> Array:
    x1, x2 = _normalize_binary_inputs(x1, x2)
    dt = result_type(x1.dtype, x2.dtype)
    if dt == _bool_dt:
        return _apply_binary(x1, x2, lambda a, b: a or b, _bool_dt)
    return _apply_binary(x1, x2, lambda a, b: a | b, dt)


def bitwise_right_shift(x1: Array, x2: Array, /) -> Array:
    x1, x2 = _normalize_binary_inputs(x1, x2)
    dt = result_type(x1.dtype, x2.dtype)
    return _apply_binary(x1, x2, lambda a, b: cast_scalar(a >> b, dt), dt)


def bitwise_xor(x1: Array, x2: Array, /) -> Array:
    x1, x2 = _normalize_binary_inputs(x1, x2)
    dt = result_type(x1.dtype, x2.dtype)
    if dt == _bool_dt:
        return _apply_binary(x1, x2, lambda a, b: builtins.bool(a) ^ builtins.bool(b), _bool_dt)
    return _apply_binary(x1, x2, lambda a, b: a ^ b, dt)


def ceil(x: Array, /) -> Array:
    if _is_integer_dtype(x.dtype):
        return _apply_unary(x, lambda v: v)
    def _ceil(v):
        if isinstance(v, (mpmath.mpf, mpmath.mpc)):
            return mpmath.ceil(v)
        if isinstance(v, complex):
            return complex(math.ceil(v.real), math.ceil(v.imag))
        return math.ceil(v)
    return _apply_unary(x, _ceil)


def clip(x: Array, /, min=None, max=None) -> Array:
    """Clamp values to a range."""
    # Convert scalar min/max to 0-d arrays
    if min is not None and not isinstance(min, Array):
        min = Array([cast_scalar(min, x.dtype)], (), x.dtype)
    if max is not None and not isinstance(max, Array):
        max = Array([cast_scalar(max, x.dtype)], (), x.dtype)

    # Compute broadcast shape
    shapes = [x.shape]
    if min is not None:
        shapes.append(min.shape)
    if max is not None:
        shapes.append(max.shape)
    out_shape = _broadcast_shapes(*shapes)
    out_dtype = x.dtype

    data = []
    for idx in _ndindex(out_shape):
        xi = _broadcast_index(idx, x.shape, out_shape)
        v = x._data[_ravel_index(xi, x.shape)]
        if min is not None:
            mini = _broadcast_index(idx, min.shape, out_shape)
            min_v = min._data[_ravel_index(mini, min.shape)]
            if _is_nan(min_v):
                v = float('nan')
            elif v < min_v:
                v = min_v
        if max is not None:
            maxi = _broadcast_index(idx, max.shape, out_shape)
            max_v = max._data[_ravel_index(maxi, max.shape)]
            if _is_nan(max_v):
                v = float('nan')
            elif not _is_nan(v) and v > max_v:
                v = max_v
        data.append(cast_scalar(v, out_dtype))
    return Array(data, out_shape, out_dtype)


def conj(x: Array, /) -> Array:
    """Complex conjugate."""
    def _conj(v):
        if isinstance(v, mpmath.mpc):
            return mpmath.conj(v)
        if isinstance(v, complex):
            return v.conjugate()
        return v
    return _apply_unary(x, _conj)


def copysign(x1: Array, x2: Array, /) -> Array:
    x1, x2 = _normalize_binary_inputs(x1, x2)
    dt = result_type(x1.dtype, x2.dtype)
    def _copysign(a, b):
        if isinstance(a, (mpmath.mpf, mpmath.mpc)):
            return mpmath.mpf(builtins.abs(float(a))) * (1 if float(b) >= 0 else -1)
        return math.copysign(a, b)
    return _apply_binary(x1, x2, _copysign, dt)


def cos(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: _mp_or_py(v, math.cos, cmath.cos, 'cos'))


def cosh(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: _mp_or_py(v, math.cosh, cmath.cosh, 'cosh'))


def divide(x1: Array, x2: Array, /) -> Array:
    from ._array import _safe_truediv
    return _binary_op(x1, x2, _safe_truediv)


def equal(x1: Array, x2: Array, /) -> Array:
    return _comparison_op(x1, x2, lambda a, b: a == b)


def exp(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: _mp_or_py(v, math.exp, cmath.exp, 'exp'))


def expm1(x: Array, /) -> Array:
    def _expm1(v):
        if isinstance(v, (mpmath.mpf, mpmath.mpc)):
            return mpmath.expm1(v)
        if isinstance(v, complex):
            try:
                return cmath.exp(v) - 1
            except OverflowError:
                return complex(float('inf'), float('inf'))
        try:
            return math.expm1(v)
        except OverflowError:
            return float('inf')
    return _apply_unary(x, _expm1)


def floor(x: Array, /) -> Array:
    if _is_integer_dtype(x.dtype):
        return _apply_unary(x, lambda v: v)
    def _floor(v):
        if isinstance(v, (mpmath.mpf, mpmath.mpc)):
            return mpmath.floor(v)
        if isinstance(v, complex):
            return complex(math.floor(v.real), math.floor(v.imag))
        return math.floor(v)
    return _apply_unary(x, _floor)


def floor_divide(x1: Array, x2: Array, /) -> Array:
    from ._array import _safe_floordiv
    return _binary_op(x1, x2, _safe_floordiv)


def greater(x1: Array, x2: Array, /) -> Array:
    return _comparison_op(x1, x2, lambda a, b: a > b)


def greater_equal(x1: Array, x2: Array, /) -> Array:
    return _comparison_op(x1, x2, lambda a, b: a >= b)


def hypot(x1: Array, x2: Array, /) -> Array:
    x1, x2 = _normalize_binary_inputs(x1, x2)
    dt = result_type(x1.dtype, x2.dtype)
    def _hypot(a, b):
        if isinstance(a, (mpmath.mpf, mpmath.mpc)):
            return mpmath.hypot(a, b)
        return math.hypot(a, b)
    return _apply_binary(x1, x2, _hypot, dt)


def imag(x: Array, /) -> Array:
    """Imaginary component."""
    if x.dtype == complex64:
        od = float32
    elif x.dtype == complex128:
        od = float64
    elif x.dtype == mpcomplex:
        od = mpfloat
    elif _is_float_dtype(x.dtype):
        od = x.dtype
    else:
        od = float64

    def _imag(v):
        if isinstance(v, mpmath.mpc):
            return v.imag
        if isinstance(v, complex):
            return v.imag
        return 0.0
    return _apply_unary(x, _imag, od)


def isfinite(x: Array, /) -> Array:
    def _isfinite(v):
        if isinstance(v, (mpmath.mpf, mpmath.mpc)):
            return mpmath.isfinite(v)
        if isinstance(v, complex):
            return math.isfinite(v.real) and math.isfinite(v.imag)
        if isinstance(v, float):
            return math.isfinite(v)
        return True
    return _apply_unary(x, _isfinite, _bool_dt)


def isinf(x: Array, /) -> Array:
    def _isinf(v):
        if isinstance(v, (mpmath.mpf, mpmath.mpc)):
            return mpmath.isinf(v)
        if isinstance(v, complex):
            return math.isinf(v.real) or math.isinf(v.imag)
        if isinstance(v, float):
            return math.isinf(v)
        return False
    return _apply_unary(x, _isinf, _bool_dt)


def isnan(x: Array, /) -> Array:
    def _isnan(v):
        if isinstance(v, (mpmath.mpf, mpmath.mpc)):
            return mpmath.isnan(v)
        if isinstance(v, complex):
            return math.isnan(v.real) or math.isnan(v.imag)
        if isinstance(v, float):
            return math.isnan(v)
        return False
    return _apply_unary(x, _isnan, _bool_dt)


def less(x1: Array, x2: Array, /) -> Array:
    return _comparison_op(x1, x2, lambda a, b: a < b)


def less_equal(x1: Array, x2: Array, /) -> Array:
    return _comparison_op(x1, x2, lambda a, b: a <= b)


def log(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: _mp_or_py(v, math.log, cmath.log, 'log'))


def log1p(x: Array, /) -> Array:
    def _log1p(v):
        if isinstance(v, (mpmath.mpf, mpmath.mpc)):
            return mpmath.log1p(v)
        if isinstance(v, complex):
            try:
                return cmath.log(1 + v)
            except (ValueError, ZeroDivisionError):
                return complex(float('nan'), float('nan'))
        try:
            return math.log1p(v)
        except ValueError:
            return float('nan')
    return _apply_unary(x, _log1p)


def log2(x: Array, /) -> Array:
    def _log2(v):
        if isinstance(v, (mpmath.mpf, mpmath.mpc)):
            return mpmath.log(v) / mpmath.log(2)
        if isinstance(v, complex):
            try:
                return cmath.log(v) / cmath.log(2)
            except (ValueError, ZeroDivisionError):
                return complex(float('nan'), float('nan'))
        try:
            return math.log2(v)
        except ValueError:
            if v == 0:
                return float('-inf')
            return float('nan')
    return _apply_unary(x, _log2)


def log10(x: Array, /) -> Array:
    def _log10(v):
        if isinstance(v, (mpmath.mpf, mpmath.mpc)):
            return mpmath.log10(v)
        if isinstance(v, complex):
            try:
                return cmath.log10(v)
            except (ValueError, ZeroDivisionError):
                return complex(float('nan'), float('nan'))
        try:
            return math.log10(v)
        except ValueError:
            if v == 0:
                return float('-inf')
            return float('nan')
    return _apply_unary(x, _log10)


def logaddexp(x1: Array, x2: Array, /) -> Array:
    x1, x2 = _normalize_binary_inputs(x1, x2)
    dt = result_type(x1.dtype, x2.dtype)
    def _logaddexp(a, b):
        if isinstance(a, (mpmath.mpf, mpmath.mpc)):
            return mpmath.log(mpmath.exp(a) + mpmath.exp(b))
        if isinstance(a, complex):
            return cmath.log(cmath.exp(a) + cmath.exp(b))
        # Numerically stable version
        if a == b == float('-inf'):
            return float('-inf')
        m = builtins.max(a, b)
        if math.isinf(m):
            return m
        return m + math.log(math.exp(a - m) + math.exp(b - m))
    return _apply_binary(x1, x2, _logaddexp, dt)


def logical_and(x1: Array, x2: Array, /) -> Array:
    x1, x2 = _normalize_binary_inputs(x1, x2)
    return _apply_binary(x1, x2, lambda a, b: builtins.bool(a) and builtins.bool(b), _bool_dt)


def logical_not(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: not builtins.bool(v), _bool_dt)


def logical_or(x1: Array, x2: Array, /) -> Array:
    x1, x2 = _normalize_binary_inputs(x1, x2)
    return _apply_binary(x1, x2, lambda a, b: builtins.bool(a) or builtins.bool(b), _bool_dt)


def logical_xor(x1: Array, x2: Array, /) -> Array:
    x1, x2 = _normalize_binary_inputs(x1, x2)
    return _apply_binary(x1, x2, lambda a, b: builtins.bool(a) ^ builtins.bool(b), _bool_dt)


def maximum(x1: Array, x2: Array, /) -> Array:
    x1, x2 = _normalize_binary_inputs(x1, x2)
    dt = result_type(x1.dtype, x2.dtype)
    def _max(a, b):
        if isinstance(a, float) and math.isnan(a):
            return a
        if isinstance(b, float) and math.isnan(b):
            return b
        return a if a >= b else b
    return _apply_binary(x1, x2, _max, dt)


def minimum(x1: Array, x2: Array, /) -> Array:
    x1, x2 = _normalize_binary_inputs(x1, x2)
    dt = result_type(x1.dtype, x2.dtype)
    def _min(a, b):
        if isinstance(a, float) and math.isnan(a):
            return a
        if isinstance(b, float) and math.isnan(b):
            return b
        return a if a <= b else b
    return _apply_binary(x1, x2, _min, dt)


def multiply(x1: Array, x2: Array, /) -> Array:
    return _binary_op(x1, x2, lambda a, b: a * b)


def negative(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: -v)


def nextafter(x1: Array, x2: Array, /) -> Array:
    x1, x2 = _normalize_binary_inputs(x1, x2)
    dt = result_type(x1.dtype, x2.dtype)
    def _nextafter(a, b):
        return math.nextafter(float(a), float(b))
    return _apply_binary(x1, x2, _nextafter, dt)


def not_equal(x1: Array, x2: Array, /) -> Array:
    return _comparison_op(x1, x2, lambda a, b: a != b)


def positive(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: +v)


def pow(x1: Array, x2: Array, /) -> Array:
    from ._array import _safe_pow
    return _binary_op(x1, x2, _safe_pow)


def real(x: Array, /) -> Array:
    """Real component."""
    if x.dtype == complex64:
        od = float32
    elif x.dtype == complex128:
        od = float64
    elif x.dtype == mpcomplex:
        od = mpfloat
    elif _is_float_dtype(x.dtype):
        od = x.dtype
    else:
        od = float64

    def _real(v):
        if isinstance(v, mpmath.mpc):
            return v.real
        if isinstance(v, complex):
            return v.real
        return v
    return _apply_unary(x, _real, od)


def reciprocal(x: Array, /) -> Array:
    from ._array import _safe_truediv
    def _recip(v):
        return _safe_truediv(cast_scalar(1, x.dtype), v)
    return _apply_unary(x, _recip)


def remainder(x1: Array, x2: Array, /) -> Array:
    from ._array import _safe_mod
    return _binary_op(x1, x2, _safe_mod)


def round(x: Array, /) -> Array:
    if _is_integer_dtype(x.dtype):
        return _apply_unary(x, lambda v: v)
    def _round(v):
        if isinstance(v, (mpmath.mpf, mpmath.mpc)):
            return mpmath.nint(v)
        if isinstance(v, complex):
            return complex(builtins.round(v.real), builtins.round(v.imag))
        return builtins.round(v)
    return _apply_unary(x, _round)


def sign(x: Array, /) -> Array:
    def _sign(v):
        if isinstance(v, mpmath.mpc):
            if v == 0:
                return mpmath.mpc(0)
            return v / builtins.abs(v)
        if isinstance(v, mpmath.mpf):
            if v > 0:
                return mpmath.mpf(1)
            elif v < 0:
                return mpmath.mpf(-1)
            return mpmath.mpf(0)
        if isinstance(v, complex):
            if v == 0:
                return complex(0)
            return v / builtins.abs(v)
        if isinstance(v, float):
            if math.isnan(v):
                return float('nan')
            if v > 0:
                return 1.0
            elif v < 0:
                return -1.0
            return 0.0
        if isinstance(v, builtins.bool):
            return 1 if v else 0
        if isinstance(v, int):
            if v > 0:
                return 1
            elif v < 0:
                return -1
            return 0
        return v
    return _apply_unary(x, _sign)


def signbit(x: Array, /) -> Array:
    def _signbit(v):
        if isinstance(v, (mpmath.mpf,)):
            return float(v) < 0 or (float(v) == 0 and math.copysign(1, float(v)) < 0)
        if isinstance(v, float):
            return math.copysign(1, v) < 0
        if isinstance(v, int):
            return v < 0
        return False
    return _apply_unary(x, _signbit, _bool_dt)


def sin(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: _mp_or_py(v, math.sin, cmath.sin, 'sin'))


def sinh(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: _mp_or_py(v, math.sinh, cmath.sinh, 'sinh'))


def square(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: v * v)


def sqrt(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: _mp_or_py(v, math.sqrt, cmath.sqrt, 'sqrt'))


def subtract(x1: Array, x2: Array, /) -> Array:
    return _binary_op(x1, x2, lambda a, b: a - b)


def tan(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: _mp_or_py(v, math.tan, cmath.tan, 'tan'))


def tanh(x: Array, /) -> Array:
    return _apply_unary(x, lambda v: _mp_or_py(v, math.tanh, cmath.tanh, 'tanh'))


def trunc(x: Array, /) -> Array:
    if _is_integer_dtype(x.dtype):
        return _apply_unary(x, lambda v: v)
    def _trunc(v):
        if isinstance(v, (mpmath.mpf, mpmath.mpc)):
            return mpmath.mpf(int(v))
        if isinstance(v, complex):
            return complex(math.trunc(v.real), math.trunc(v.imag))
        return math.trunc(v)
    return _apply_unary(x, _trunc)
