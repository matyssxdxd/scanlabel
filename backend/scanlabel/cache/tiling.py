"""Adaptive octree leaves from a single sort.

Each point gets key = (index of its ~8 m cell) << 21 | morton code of its 1/128-cell position (7 bits per axis).
Sorted by key, every octree node is a contiguous range, so leaves are found with searchsorted on the sorted
keys: a node is split while it holds more than `max_pts` points and is not yet at the finest depth.
"""
from __future__ import annotations

import numpy as np

DEPTH = 7                      # morton levels inside a cell: finest node = cell / 128
MBITS = 3 * DEPTH


def _spread_table():
    t = np.zeros(1 << DEPTH, np.int64)
    for v in range(1 << DEPTH):
        m = 0
        for i in range(DEPTH):
            m |= ((v >> i) & 1) << (3 * i)
        t[v] = m
    return t


SPREAD = _spread_table()


def grid(scale: np.ndarray, cell_m: float = 8.0):
    """Integer size of the finest node and of a cell, per axis."""
    sub = np.maximum(1, np.round(cell_m / (1 << DEPTH) / scale)).astype(np.int64)
    return sub, sub << DEPTH


def keys(X, Y, Z, lo, sub, cell, dims, out=None, chunk=4_000_000):
    """Fill `out` (int64) with the sort key of every point, chunk by chunk."""
    n = len(X)
    out = np.empty(n, np.int64) if out is None else out
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        lin = np.zeros(e - s, np.int64)
        m = np.zeros(e - s, np.int64)
        for ax, (V, mul) in enumerate(zip((X, Y, Z), (1, int(dims[0]), int(dims[0] * dims[1])))):
            r = V[s:e].astype(np.int64) - lo[ax]
            lin += (r // cell[ax]) * mul
            m |= SPREAD[(r % cell[ax]) // sub[ax]] << ax
        out[s:e] = (lin << MBITS) | m
    return out


def _decode(prefix: int, depth: int):
    """Node coordinates (in nodes of that depth) of a morton prefix."""
    xyz = [0, 0, 0]
    for i in range(depth):
        for ax in range(3):
            xyz[ax] |= ((prefix >> (3 * i + ax)) & 1) << i
    return xyz


def leaves(ks: np.ndarray, dims, lo, sub, max_pts: int):
    """Leaves of the sorted keys `ks`: list of (start, end, corner int64[3], size int64[3])."""
    cell_of = ks >> MBITS
    bounds = np.r_[0, np.flatnonzero(np.diff(cell_of)) + 1, len(ks)]
    out = []
    d0, d1 = int(dims[0]), int(dims[1])
    for s, e in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
        lin = int(cell_of[s])
        cxyz = np.array([lin % d0, (lin // d0) % d1, lin // (d0 * d1)], np.int64)
        base = lo + cxyz * (sub << DEPTH)
        stack = [(s, e, 0, 0)]                      # (start, end, depth, prefix)
        while stack:
            a, b, dep, pre = stack.pop()
            size = sub << (DEPTH - dep)
            if b - a <= max_pts or dep == DEPTH:
                corner = base + np.array(_decode(pre, dep), np.int64) * size
                out.append((a, b, corner, size))
                continue
            shift = 3 * (DEPTH - dep - 1)
            k0 = (lin << MBITS) | (pre << (shift + 3))
            edges = np.searchsorted(ks[a:b], k0 + (np.arange(9, dtype=np.int64) << shift)) + a
            for c in range(7, -1, -1):              # pushed in reverse so leaves come out in key order
                if edges[c + 1] > edges[c]:
                    stack.append((int(edges[c]), int(edges[c + 1]), dep + 1, (pre << 3) | c))
    out.sort(key=lambda t: t[0])
    return out
