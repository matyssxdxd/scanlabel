"""Per-point noise features for the Clean panel.

For every non-deleted point, on a voxel grid of size `voxel`:
  density  — number of points in the 3x3x3 voxel block around the point's voxel (a radius-count stand-in)
  cluster  — number of points in the point's connected component (26-connected occupied voxels)

Both are stored log-encoded in one byte per point (cache index order), so the browser can threshold them
instantly with sliders:
  noise_density.bin: code = round(log2(1 + count) * DENSITY_SCALE)
  noise_cluster.bin: code = round(log2(size) * CLUSTER_SCALE)          (0 for deleted points)

Memory stays small: voxel keys are computed tile by tile, only the table of occupied voxels is global.
"""
from __future__ import annotations

from pathlib import Path

import numba
import numpy as np

from ..cache import layout

DENSITY_SCALE = 16   # codes per doubling: counts up to ~62k
CLUSTER_SCALE = 10   # sizes up to ~2^25.5


def _tile_keys(meta, pos, t, lo, voxel, dims):
    a, b = t["start"], t["start"] + t["count"]
    q = np.asarray(pos[a:b]).astype(np.float64)
    local = np.asarray(t["origin"]) + q * t["step"]
    v = np.floor((local - lo) / voxel).astype(np.int64) + 1
    return v[:, 0] + dims[0] * (v[:, 1] + dims[1] * v[:, 2])


@numba.njit(cache=True)
def _find(uk, k):
    lo, hi = 0, len(uk)
    while lo < hi:
        m = (lo + hi) >> 1
        if uk[m] < k:
            lo = m + 1
        else:
            hi = m
    return lo if lo < len(uk) and uk[lo] == k else -1


@numba.njit(cache=True)
def _density(uk, cnt, d0, d1):
    out = np.zeros(len(uk), np.int64)
    for j in range(len(uk)):
        k = uk[j]
        tot = 0
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    i = _find(uk, k + dx + d0 * (dy + d1 * dz))
                    if i >= 0:
                        tot += cnt[i]
        out[j] = tot
    return out


@numba.njit(cache=True)
def _root(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@numba.njit(cache=True)
def _clusters(uk, cnt, d0, d1):
    n = len(uk)
    parent = np.arange(n)
    for j in range(n):
        k = uk[j]
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    k2 = k + dx + d0 * (dy + d1 * dz)
                    if k2 <= k:
                        continue  # each pair once
                    i = _find(uk, k2)
                    if i >= 0:
                        a, b = _root(parent, j), _root(parent, i)
                        if a != b:
                            parent[max(a, b)] = min(a, b)
    size = np.zeros(n, np.int64)
    for j in range(n):
        size[_root(parent, j)] += cnt[j]
    out = np.empty(n, np.int64)
    for j in range(n):
        out[j] = size[_root(parent, j)]
    return out


def run(d: Path, voxel: float = 0.05, progress=lambda s, f: None) -> dict:
    meta = layout.load_meta(d)
    n = meta["points"]
    tiles = meta["tiles"]
    pos = np.memmap(d / "pos.bin", np.uint16, "r", shape=(n, 3))
    flags = np.memmap(d / "flags.bin", np.uint8, "r", shape=(n,))
    lo = np.asarray(meta["bbox_min"], np.float64) - voxel
    ext = np.asarray(meta["bbox_max"], np.float64) - lo
    dims = (np.floor(ext / voxel).astype(np.int64) + 3)

    # pass 1: occupied voxels with point counts, merged tile by tile
    parts_k, parts_c = [], []
    for i, t in enumerate(tiles):
        if not t["count"]:
            continue
        keys = _tile_keys(meta, pos, t, lo, voxel, dims)
        alive = (np.asarray(flags[t["start"]:t["start"] + t["count"]]) & layout.DELETED) == 0
        k, c = np.unique(keys[alive], return_counts=True)
        parts_k.append(k)
        parts_c.append(c)
        if i % 50 == 0:
            progress("Counting voxels", 0.4 * i / len(tiles))
    if parts_k:
        allk = np.concatenate(parts_k)
        allc = np.concatenate(parts_c)
        order = np.argsort(allk, kind="stable")
        allk, allc = allk[order], allc[order]
        first = np.r_[True, allk[1:] != allk[:-1]]
        uk = allk[first]
        cnt = np.add.reduceat(allc, np.nonzero(first)[0])
    else:
        uk = np.zeros(0, np.int64)
        cnt = np.zeros(0, np.int64)
    del parts_k, parts_c

    progress("Measuring density", 0.45)
    dens = _density(uk, cnt, dims[0], dims[1])
    progress("Finding clusters", 0.6)
    size = _clusters(uk, cnt, dims[0], dims[1])
    dens_code = np.minimum(255, np.round(np.log2(1 + dens) * DENSITY_SCALE)).astype(np.uint8)
    size_code = np.minimum(255, np.round(np.log2(np.maximum(size, 1)) * CLUSTER_SCALE)).astype(np.uint8)

    # pass 2: write per-point codes in cache order
    out_d = np.memmap(d / "noise_density.bin.tmp", np.uint8, "w+", shape=(max(n, 1),))
    out_c = np.memmap(d / "noise_cluster.bin.tmp", np.uint8, "w+", shape=(max(n, 1),))
    hist_d = np.zeros(256, np.int64)
    hist_c = np.zeros(256, np.int64)
    for i, t in enumerate(tiles):
        if not t["count"]:
            continue
        a, b = t["start"], t["start"] + t["count"]
        keys = _tile_keys(meta, pos, t, lo, voxel, dims)
        alive = (np.asarray(flags[a:b]) & layout.DELETED) == 0
        idx = np.searchsorted(uk, keys)
        idx = np.clip(idx, 0, max(len(uk) - 1, 0))
        dc = np.where(alive, dens_code[idx] if len(uk) else 0, 0).astype(np.uint8)
        cc = np.where(alive, size_code[idx] if len(uk) else 0, 0).astype(np.uint8)
        out_d[a:b] = dc
        out_c[a:b] = cc
        hist_d += np.bincount(dc[alive], minlength=256)
        hist_c += np.bincount(cc[alive], minlength=256)
        if i % 50 == 0:
            progress("Writing", 0.65 + 0.35 * i / len(tiles))
    out_d.flush()
    out_c.flush()
    del out_d, out_c
    for name in ("noise_density", "noise_cluster"):
        (d / f"{name}.bin.tmp").replace(d / f"{name}.bin")
    progress("Done", 1.0)
    return {
        "voxel": voxel, "points": n, "voxels": int(len(uk)), "revision": layout.revision(d),
        "density_scale": DENSITY_SCALE, "cluster_scale": CLUSTER_SCALE,
        "hist_density": hist_d.tolist(), "hist_cluster": hist_c.tolist(),
    }
