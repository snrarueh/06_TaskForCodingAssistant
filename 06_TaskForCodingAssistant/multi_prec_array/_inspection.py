"""Inspection API for multi_prec_array."""
from __future__ import annotations

from ._dtypes import (
    bool as _bool,
    int8, int16, int32, int64,
    uint8, uint16, uint32, uint64,
    float32, float64, complex64, complex128,
    mpfloat, mpcomplex,
)


class _ArrayNamespaceInfo:
    """Object returned by __array_namespace_info__()."""

    def capabilities(self):
        return {
            "boolean indexing": True,
            "data-dependent shapes": True,
        }

    def default_device(self):
        return "cpu"

    def default_dtypes(self, *, device=None):
        return {
            "real floating": float64,
            "complex floating": complex128,
            "integral": int64,
            "indexing": int64,
        }

    def devices(self):
        return ["cpu"]

    def dtypes(self, *, device=None, kind=None):
        _all = {
            "bool": _bool,
            "int8": int8,
            "int16": int16,
            "int32": int32,
            "int64": int64,
            "uint8": uint8,
            "uint16": uint16,
            "uint32": uint32,
            "uint64": uint64,
            "float32": float32,
            "float64": float64,
            "complex64": complex64,
            "complex128": complex128,
            "mpfloat": mpfloat,
            "mpcomplex": mpcomplex,
        }
        if kind is None:
            return dict(_all)
        if isinstance(kind, str):
            kind = (kind,)
        if isinstance(kind, tuple):
            out = {}
            for k in kind:
                if k == "bool":
                    out["bool"] = _bool
                elif k == "signed integer":
                    for n in ("int8", "int16", "int32", "int64"):
                        out[n] = _all[n]
                elif k == "unsigned integer":
                    for n in ("uint8", "uint16", "uint32", "uint64"):
                        out[n] = _all[n]
                elif k == "integral":
                    for n in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"):
                        out[n] = _all[n]
                elif k == "real floating":
                    out["float32"] = float32
                    out["float64"] = float64
                    out["mpfloat"] = mpfloat
                elif k == "complex floating":
                    out["complex64"] = complex64
                    out["complex128"] = complex128
                    out["mpcomplex"] = mpcomplex
                elif k == "numeric":
                    for n in _all:
                        if n != "bool":
                            out[n] = _all[n]
                else:
                    raise ValueError(f"Unknown kind {k!r}")
            return out
        raise TypeError(f"kind must be None, a string, or a tuple of strings, got {type(kind)}")


def __array_namespace_info__():
    return _ArrayNamespaceInfo()
