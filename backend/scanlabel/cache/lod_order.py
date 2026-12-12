"""Level order inside each tile (numba).

Level l (spacing r_l) holds, for every r_l voxel of the tile that no earlier level already covers, one random
point; the last level holds the rest. Every prefix that ends on a level boundary is therefore an even
subsample with a known spacing, which is what the browser's LOD relies on.
"""
from __future__ import annotations

import numba as nb
import numpy as np

NLEV = 5          # voxel levels; level NLEV is "everything else"


@nb.njit(cache=True, inline="always")
def _xorshift(s):
    s ^= (s << np.uint64(13)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    s ^= s >> np.uint64(7)
    s ^= (s << np.uint64(17)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return s


@nb.njit(cache=True)
def _insert(table, key, mask):
    """Open-addressing set insert; True if the key was not present."""
    h = (key * 0x9E3779B97F4A7C15) & mask
    while True:
        v = table[h]
        if v == -1:
            table[h] = key
            return True
        if v == key:
            return False
        h = (h + 1) & mask


@nb.njit(cache=True, inline="always")
def _vkey(dx, dy, dz, rx, ry, rz):
    return ((np.int64(dx) // rx) << 24) | ((np.int64(dy) // ry) << 12) | (np.int64(dz) // rz)


@nb.njit(cache=True, parallel=True)
def level_order(order, X, Y, Z, starts, res, seed):
    """Permute order[starts[t]:starts[t+1]] in place into level order; returns level_end (T, NLEV+1)."""
    T = len(starts) - 1
    level_end = np.zeros((T, NLEV + 1), np.int64)
    for t in nb.prange(T):
        s, e = starts[t], starts[t + 1]
        n = e - s
        seg = order[s:e]
        rng = np.uint64(seed) ^ (np.uint64(t + 1) * np.uint64(0x9E3779B97F4A7C15))
        if rng == 0:
            rng = np.uint64(1)
        for j in range(n - 1, 0, -1):                 # Fisher-Yates
            rng = _xorshift(rng)
            k = np.int64(rng % np.uint64(j + 1))
            tmp = seg[j]
            seg[j] = seg[k]
            seg[k] = tmp
        level = np.full(n, NLEV, np.uint8)
        cap = 16
        while cap < 2 * n:
            cap *= 2
        table = np.empty(cap, np.int64)
        mask = cap - 1
        cx, cy, cz = X[seg[0]], Y[seg[0]], Z[seg[0]]        # voxels are relative to the tile's tight min
        for j in range(n):
            p = seg[j]
            cx = min(cx, X[p])
            cy = min(cy, Y[p])
            cz = min(cz, Z[p])
        for lev in range(NLEV):
            table[:] = -1
            rx, ry, rz = res[lev, 0], res[lev, 1], res[lev, 2]
            for j in range(n):
                if level[j] < lev:
                    p = seg[j]
                    key = _vkey(X[p] - cx, Y[p] - cy, Z[p] - cz, rx, ry, rz)
                    _insert(table, key, mask)
            for j in range(n):
                if level[j] == NLEV:
                    p = seg[j]
                    key = _vkey(X[p] - cx, Y[p] - cy, Z[p] - cz, rx, ry, rz)
                    if _insert(table, key, mask):
                        level[j] = lev
        counts = np.zeros(NLEV + 1, np.int64)
        for j in range(n):
            counts[level[j]] += 1
        pos = np.zeros(NLEV + 1, np.int64)
        acc = 0
        for lev in range(NLEV + 1):
            pos[lev] = acc
            acc += counts[lev]
            level_end[t, lev] = acc
        out = np.empty(n, order.dtype)
        for j in range(n):
            lv = level[j]
            out[pos[lv]] = seg[j]
            pos[lv] += 1
        seg[:] = out
    return level_end
