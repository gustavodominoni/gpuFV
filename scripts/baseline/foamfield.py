"""Minimal reader for OpenFOAM volume-field files (ascii or binary).

Reads the internalField of a scalar or vector field as a numpy array.
Used by the baseline/tolerance comparisons; no OpenFOAM installation needed.
"""

import re

import numpy as np

_NCOMP = {"scalar": 1, "vector": 3, "symmTensor": 6, "tensor": 9}


def _list_end(data, pos):
    """Index just past the ')' that closes the list opened before pos."""
    depth = 1
    while depth:
        o = data.find(b"(", pos)
        c = data.find(b")", pos)
        if o != -1 and o < c:
            depth += 1
            pos = o + 1
        else:
            depth -= 1
            pos = c + 1
    return pos


def read_internal(path):
    """Return the internalField of an OpenFOAM vol field file as a numpy array
    of shape (n,) for scalars or (n, ncomp) otherwise."""
    with open(path, "rb") as f:
        data = f.read()
    head_end = data.index(b"}")
    fmt = re.search(rb"format\s+(\w+)\s*;", data[:head_end]).group(1)
    m = re.compile(rb"internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(")\
        .search(data, head_end)
    if m is None:
        raise ValueError(f"{path}: no nonuniform internalField")
    ncomp = _NCOMP[m.group(1).decode()]
    n = int(m.group(2))
    if fmt == b"binary":
        arr = np.frombuffer(data, dtype="<f8", count=n*ncomp, offset=m.end())
        arr = arr.copy()
    else:
        body = data[m.end():_list_end(data, m.end()) - 1]
        arr = np.array(
            body.replace(b"(", b" ").replace(b")", b" ").split(), dtype=float)
    if arr.size != n*ncomp:
        raise ValueError(f"{path}: expected {n*ncomp} values, got {arr.size}")
    return arr if ncomp == 1 else arr.reshape(n, ncomp)
