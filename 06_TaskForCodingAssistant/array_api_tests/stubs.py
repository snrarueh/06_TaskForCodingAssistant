"""
Replacement for the original stubs.py that depended on array-api-stubs.

Introspects the actual multi_prec_array module directly and provides
hardcoded function category mappings.
"""
import inspect
from types import FunctionType
from typing import Dict, List

from . import api_version, xp

__all__ = [
    "name_to_func",
    "array_methods",
    "array_attributes",
    "category_to_funcs",
    "EXTENSIONS",
    "extension_to_funcs",
]

# ---------------------------------------------------------------------------
# Category -> list of function *names* (from the Array API 2025.12 spec)
# ---------------------------------------------------------------------------
_category_names: Dict[str, List[str]] = {
    "creation": [
        "arange", "asarray", "empty", "empty_like", "eye",
        "from_dlpack", "full", "full_like",
        "linspace", "meshgrid",
        "ones", "ones_like",
        "tril", "triu",
        "zeros", "zeros_like",
    ],
    "data_type": [
        "astype", "can_cast", "finfo", "iinfo", "isdtype", "result_type",
    ],
    "elementwise": [
        "abs", "acos", "acosh", "add", "asin", "asinh", "atan", "atan2", "atanh",
        "bitwise_and", "bitwise_left_shift", "bitwise_invert", "bitwise_or",
        "bitwise_right_shift", "bitwise_xor",
        "ceil", "clip", "conj", "copysign", "cos", "cosh",
        "divide", "equal", "exp", "expm1",
        "floor", "floor_divide",
        "greater", "greater_equal", "hypot",
        "imag", "isfinite", "isinf", "isnan",
        "less", "less_equal",
        "log", "log1p", "log2", "log10", "logaddexp",
        "logical_and", "logical_not", "logical_or", "logical_xor",
        "maximum", "minimum", "multiply",
        "negative", "nextafter", "not_equal",
        "positive", "pow",
        "real", "reciprocal", "remainder", "round",
        "sign", "signbit", "sin", "sinh", "square", "sqrt", "subtract",
        "tan", "tanh", "trunc",
    ],
    "indexing": [
        "take", "take_along_axis",
    ],
    "manipulation": [
        "broadcast_arrays", "broadcast_shapes", "broadcast_to",
        "concat", "expand_dims", "flip",
        "moveaxis", "permute_dims",
        "repeat", "reshape", "roll",
        "squeeze", "stack", "tile", "unstack",
    ],
    "searching": [
        "argmax", "argmin",
        "count_nonzero", "nonzero",
        "searchsorted", "where",
    ],
    "set": [
        "unique_all", "unique_counts", "unique_inverse", "unique_values",
        "isin",
    ],
    "sorting": [
        "argsort", "sort",
    ],
    "statistical": [
        "cumulative_sum", "cumulative_prod",
        "max", "mean", "min",
        "prod", "std", "sum", "var",
    ],
    "utility": [
        "all", "any", "diff",
    ],
    "linear_algebra": [
        "matmul", "matrix_transpose", "tensordot", "vecdot",
    ],
}

# ---------------------------------------------------------------------------
# Build the public dicts from the actual module
# ---------------------------------------------------------------------------

name_to_func: Dict[str, FunctionType] = {}
category_to_funcs: Dict[str, List[FunctionType]] = {}


def _make_stub(name):
    def _placeholder(*args, **kwargs):  # noqa: E501
        raise NotImplementedError(name)
    _placeholder.__name__ = name
    _placeholder.__qualname__ = name
    _placeholder.__doc__ = ""
    return _placeholder


for category, names in _category_names.items():
    funcs: List[FunctionType] = []
    for fname in names:
        real = getattr(xp, fname, None)
        if real is not None and callable(real):
            name_to_func[fname] = real
            funcs.append(real)
        else:
            stub = _make_stub(fname)
            name_to_func[fname] = stub
            funcs.append(stub)
    category_to_funcs[category] = funcs

# Array methods & attributes --------------------------------------------------

_array_method_names = [
    "__abs__", "__add__", "__and__", "__array_namespace__",
    "__bool__", "__complex__", "__dlpack__", "__dlpack_device__",
    "__eq__", "__float__", "__floordiv__", "__ge__", "__getitem__",
    "__gt__", "__index__", "__int__", "__invert__",
    "__le__", "__lshift__", "__lt__", "__matmul__",
    "__mod__", "__mul__", "__ne__", "__neg__", "__or__",
    "__pos__", "__pow__", "__rshift__",
    "__setitem__", "__sub__", "__truediv__", "__xor__",
    "__iadd__", "__iand__", "__ifloordiv__", "__ilshift__",
    "__imod__", "__imul__", "__ior__", "__ipow__",
    "__irshift__", "__isub__", "__itruediv__", "__ixor__",
    "to_device",
]

_array_attribute_names = [
    "dtype", "device", "ndim", "shape", "size", "T",
]

_array_cls = getattr(xp, "Array", None)

array_methods: List[FunctionType] = []
for mname in _array_method_names:
    if _array_cls is not None:
        m = getattr(_array_cls, mname, None)
        if m is not None and callable(m):
            array_methods.append(m)
            name_to_func[mname] = m
            continue
    stub = _make_stub(mname)
    array_methods.append(stub)
    name_to_func[mname] = stub

array_attributes: list = list(_array_attribute_names)

# info funcs
info_funcs = []
if api_version >= "2023.12":
    info_func = getattr(xp, "__array_namespace_info__", None)
    if info_func is not None:
        info_obj = info_func()
        # Collect methods from the info object as "info funcs"
        for mname in ["capabilities", "default_device", "default_dtypes", "devices", "dtypes"]:
            m = getattr(info_obj, mname, None)
            if m is not None:
                info_funcs.append(m)
                name_to_func[mname] = m
        name_to_func["__array_namespace_info__"] = info_func
        category_to_funcs["info"] = [info_func]

# Extensions -------------------------------------------------------------------

EXTENSIONS: List[str] = ["linalg"]
if api_version >= "2022.12":
    EXTENSIONS.append("fft")

_linalg_names = [
    "matmul", "matrix_transpose", "tensordot", "vecdot",
]

extension_to_funcs: Dict[str, List[FunctionType]] = {}

linalg_funcs = []
for fname in _linalg_names:
    real = getattr(xp, fname, None)
    if real is not None and callable(real):
        linalg_funcs.append(real)
        if fname not in name_to_func:
            name_to_func[fname] = real
    else:
        stub = _make_stub(fname)
        linalg_funcs.append(stub)
        if fname not in name_to_func:
            name_to_func[fname] = stub
extension_to_funcs["linalg"] = linalg_funcs

# fft – not implemented
extension_to_funcs["fft"] = []
