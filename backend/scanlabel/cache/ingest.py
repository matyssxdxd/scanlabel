"""Build a scene cache from a source file (docs/FORMAT.md).

Two sequential passes over the source keep memory near 36 bytes per point:
  pass 1  integer X/Y/Z only (12 B/pt) plus label histograms, an intensity sample and the colour range
  sort    one int64 key per point -> octree leaves -> level order within each leaf -> pos.bin and perm.bin
  pass 2  intensity, colour and labels are scattered straight into their final cache position (inverse perm)
"""
from __future__ import annotations

import math
import os
import shutil
import time
from pathlib import Path

import numpy as np

from ..config import DEFAULT_MAX_POINTS, FORMAT, LEVELS, OVERVIEW_MAX, TILE_MAX, scenes_root
from ..io import classes_json
from ..io.sources import chunk_size, open_source
from . import layout, tiling
from .lod_order import NLEV, level_order

INT32 = (np.iinfo(np.int32).min, np.iinfo(np.int32).max)


class _Label:
    """Running check that a field can serve as labels (integer values 0..255) plus its histogram."""

    def __init__(self, name):
        self.name, self.ok, self.hist = name, True, np.zeros(256, np.int64)

    def add(self, a):
        if not self.ok or len(a) == 0:
            return
        a = np.asarray(a)
        if a.dtype.kind == "f":
            if not np.all(np.isfinite(a)) or not np.all(a == np.round(a)):
                self.ok = False
                return
        if a.min() < 0 or a.max() > 255:
            self.ok = False
            return
        self.hist += np.bincount(a.astype(np.int64), minlength=256)


def choose_label_field(labels: dict[str, _Label], requested: str | None) -> str:
    usable = [n for n, l in labels.items() if l.ok]
    if requested:
        if requested not in labels:
            raise ValueError(f"no field named {requested!r}; choose from {', '.join(labels)}")
        if requested not in usable:
            raise ValueError(f"field {requested!r} does not hold integer labels in 0..255")
        return requested

    def many(n):
        return np.count_nonzero(labels[n].hist) > 1

    if "classification" in usable and many("classification"):
        return "classification"
    extra = [n for n in usable if n != "classification" and many(n) and "id" not in n.lower()]
    extra.sort(key=lambda n: not any(h in n.lower() for h in ("class", "label")))
    return extra[0] if extra else ("classification" if "classification" in usable else usable[0])


def build(path: str, label_field: str | None = None, max_points: int = DEFAULT_MAX_POINTS,
          progress=lambda stage, frac: None, root: Path | None = None, seed: int = 12345) -> tuple[str, dict]:
    path = os.path.abspath(path)
    sid = layout.scene_id(path, label_field, max_points)
    root = Path(root) if root else scenes_root()
    out = root / sid
    if layout.is_built(out):
        return sid, layout.load_meta(out)
    tmp = root / (sid + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    t0 = time.time()
    try:
        meta = _build(path, tmp, sid, label_field, max_points, progress, seed)
        meta["build_seconds"] = round(time.time() - t0, 2)
        layout.write_json(tmp / "meta.json", meta)
        shutil.rmtree(out, ignore_errors=True)
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    progress("Done", 1.0)
    return sid, meta


def _build(path, tmp: Path, sid, label_field, max_points, progress, seed) -> dict:
    src = open_source(path)
    n_src = src.point_count
    if n_src == 0:
        raise ValueError("the file has no points")
    decimation = max(1, math.ceil(n_src / max_points))
    cap = n_src // decimation + 1
    csize = chunk_size()
    scale = np.asarray(src.scale, np.float64)
    offset = np.asarray(src.offset, np.float64)

    # ---- pass 1: coordinates, label histograms, intensity sample, colour range
    X, Y, Z = (np.empty(cap, np.int32) for _ in range(3))
    identity = src.info["format"] in ("las", "laz") and decimation == 1
    sidx = None if identity else np.empty(cap, np.uint32 if n_src < 2 ** 32 else np.int64)
    labels = {name: _Label(name) for name in src.label_dims}
    isample, imax, rgb_max = [], 0.0, 0
    n = 0
    for ch in src.chunks(csize, decimation, labels=list(labels)):
        m = len(ch.idx)
        for V, D in ((ch.X, X), (ch.Y, Y), (ch.Z, Z)):
            if m and (V.min() < INT32[0] or V.max() > INT32[1]):
                raise ValueError("coordinates are too far from the origin for a 32-bit grid")
            D[n:n + m] = V
        if sidx is not None:
            sidx[n:n + m] = ch.idx
        for name, a in ch.labels.items():
            labels[name].add(a)
        if ch.intensity is not None and m:
            isample.append(np.asarray(ch.intensity[::97], np.float64))
            imax = max(imax, float(np.max(ch.intensity)))
        if ch.rgb is not None and m:
            rgb_max = max(rgb_max, int(ch.rgb.max()))
        n += m
        progress("Reading", 0.35 * (ch.start + ch.n) / n_src)
    if n == 0:
        raise ValueError("the file has no valid points")
    X, Y, Z = X[:n], Y[:n], Z[:n]
    if sidx is not None:
        sidx = sidx[:n]
    field = choose_label_field(labels, label_field)
    label_fields = [k for k, l in labels.items() if l.ok]
    has_rgb = bool(src.has_rgb and rgb_max > 0)
    has_int = bool(src.has_intensity and imax > 0)

    # ---- sort into octree leaves
    lo = np.array([X.min(), Y.min(), Z.min()], np.int64)
    hi = np.array([X.max(), Y.max(), Z.max()], np.int64)
    sub, cell = tiling.grid(scale)
    dims = (hi - lo) // cell + 1
    if int(np.prod(dims)) >= 1 << (63 - tiling.MBITS):
        raise ValueError("the cloud is too large in extent for the tile grid")
    progress("Sorting", 0.36)
    key = tiling.keys(X, Y, Z, lo, sub, cell, dims)
    order = np.argsort(key)
    ks = key[order]
    del key
    leaves = tiling.leaves(ks, dims, lo, sub, TILE_MAX)
    del ks
    T = len(leaves)
    starts = np.array([lf[0] for lf in leaves] + [n], np.int64)
    res = np.stack([np.maximum(1, np.round(r / scale)).astype(np.int64) for r in LEVELS])
    progress("Ordering", 0.48)
    level_end = level_order(order, X, Y, Z, starts, res, seed)

    # ---- positions and perm, tile by tile
    progress("Writing positions", 0.55)
    center_int = (lo + hi) // 2
    center = center_int * scale + offset
    equal = bool(np.all(scale == scale[0]))
    f_pos = np.memmap(tmp / "pos.bin", np.uint16, "w+", shape=(n, 3))
    f_perm = np.memmap(tmp / "perm.bin", np.uint32, "w+", shape=(n,))
    tiles = []
    t = 0
    while t < T:
        t1 = t + 1
        while t1 < T and starts[t1 + 1] - starts[t] <= 1_000_000:
            t1 += 1
        a, b = int(starts[t]), int(starts[t1])
        idx = order[a:b]
        G = np.stack([X[idx], Y[idx], Z[idx]], 1).astype(np.int64)
        rel = starts[t:t1] - a
        tmin = np.minimum.reduceat(G, rel, axis=0)
        tmax = np.maximum.reduceat(G, rel, axis=0)
        seg = np.repeat(np.arange(t1 - t), np.diff(starts[t:t1 + 1]))
        if equal:
            k = np.maximum(1, -(-(tmax - tmin + 1).max(1) // 65536))
            q = (G - tmin[seg]) // k[seg, None]
            step = k * scale[0]
        else:
            ext = ((tmax - tmin) * scale).max(1)
            step = np.maximum(scale.min(), ext / 65535.0)
            q = np.round((G - tmin[seg]) * scale / step[seg, None])
        f_pos[a:b] = np.clip(q, 0, 65535).astype(np.uint16)
        f_perm[a:b] = (sidx[idx] if sidx is not None else idx).astype(np.uint32)
        for j in range(t1 - t):
            ti = t + j
            tiles.append({
                "start": int(starts[ti]), "count": int(starts[ti + 1] - starts[ti]),
                "origin": ((tmin[j] - center_int) * scale).tolist(), "step": float(step[j]),
                "min": ((tmin[j] - center_int) * scale).tolist(), "max": ((tmax[j] - center_int) * scale).tolist(),
                "level_end": [int(v) for v in level_end[ti]],
            })
        t = t1
        progress("Writing positions", 0.55 + 0.1 * b / n)
    f_pos.flush()
    f_perm.flush()
    del f_pos, f_perm
    inv = np.empty(n, np.uint32)
    inv[order] = np.arange(n, dtype=np.uint32)
    del order, X, Y, Z, sidx

    # ---- pass 2: attributes into their final positions
    if has_int:
        s = np.concatenate(isample)
        p2, p98 = float(np.percentile(s, 2)), float(np.percentile(s, 98))
        if p98 <= p2:
            p98 = p2 + 1.0
    f_int = np.memmap(tmp / "intensity.bin", np.uint8, "w+", shape=(n,))
    f_cls = np.memmap(tmp / "class.bin", np.uint8, "w+", shape=(n,))
    f_rgb = np.memmap(tmp / "rgb.bin", np.uint8, "w+", shape=(n, 3)) if has_rgb else None
    f_sta = np.memmap(tmp / "station.bin", np.uint16, "w+", shape=(n,)) if src.info["format"] == "e57" else None
    if not has_int:
        f_int[:] = 128
    hist = np.zeros((T, 256), np.int64)
    s0 = 0
    for ch in src.chunks(csize, decimation, labels=[field], coords=False):
        m = len(ch.idx)
        if s0 + m > n:
            raise RuntimeError("the source returned more points on the second read")
        fin = inv[s0:s0 + m]
        if has_int:
            f_int[fin] = np.clip((np.asarray(ch.intensity, np.float64) - p2) * (255.0 / (p98 - p2)), 0, 255).astype(np.uint8)
        if f_rgb is not None:
            c = ch.rgb >> 8 if rgb_max > 255 else ch.rgb
            f_rgb[fin] = c.astype(np.uint8)
        cls = np.asarray(ch.labels[field]).astype(np.int64)
        f_cls[fin] = cls.astype(np.uint8)
        if f_sta is not None:
            f_sta[fin] = ch.station
        tile_of = np.searchsorted(starts, fin, side="right") - 1
        hist += np.bincount(tile_of * 256 + cls, minlength=T * 256).reshape(T, 256)
        s0 += m
        progress("Reading attributes", 0.65 + 0.3 * (ch.start + ch.n) / n_src)
    if s0 != n:
        raise RuntimeError("the source returned fewer points on the second read")
    del inv
    for f in (f_int, f_cls, f_rgb, f_sta):
        if f is not None:
            f.flush()
    shutil.copyfile(tmp / "class.bin", tmp / "class_orig.bin")
    np.zeros(n, np.uint8).tofile(tmp / "flags.bin")

    # ---- overview: the deepest level prefix of every tile with at most OVERVIEW_MAX points in total
    totals = level_end.sum(0)
    L = 0
    for lev in range(NLEV + 1):
        if totals[lev] <= OVERVIEW_MAX:
            L = lev
    progress("Overview", 0.96)
    _write_overview(tmp, tiles, L, has_rgb)

    for j, tl in enumerate(tiles):
        nz = np.flatnonzero(hist[j])
        tl["classes"] = [[int(c), int(hist[j, c])] for c in nz]
    total_hist = hist.sum(0)
    present = np.flatnonzero(total_hist)
    doc = classes_json.build(present, classes_json.find_sidecar(path), field)
    layout.write_json(tmp / "classes.json", doc)
    layout.write_json(tmp / "state.json", {"revision": 0})
    st = os.stat(path)
    pf = src.info.get("point_format")
    info = dict(src.info)
    info.pop("header_min", None)
    info.pop("header_max", None)
    info.update({"path": path, "size": st.st_size, "mtime": st.st_mtime,
                 "intensity_max": imax, "rgb_max": rgb_max})
    return {
        "format": FORMAT,
        "scene_id": sid,
        "source": info,
        "points": int(n),
        "decimation": int(decimation),
        "center": center.tolist(),
        "bbox_min": ((lo - center_int) * scale).tolist(),
        "bbox_max": ((hi - center_int) * scale).tolist(),
        "has_rgb": has_rgb,
        "has_intensity": has_int,
        "label_field": field,
        "label_fields": label_fields,
        "max_class_id": 255 if (pf is not None and pf >= 6) else 31,
        "levels": list(LEVELS),
        "overview_level": int(L),
        "overview_points": int(totals[L]),
        "tiles": tiles,
        "class_counts": [[int(c), int(total_hist[c])] for c in present],
    }


def _write_overview(d: Path, tiles, L: int, has_rgb: bool):
    n = sum(t["count"] for t in tiles)
    pos = np.memmap(d / "pos.bin", np.uint16, "r", shape=(n, 3))
    inten = np.memmap(d / "intensity.bin", np.uint8, "r", shape=(n,))
    rgb = np.memmap(d / "rgb.bin", np.uint8, "r", shape=(n, 3)) if has_rgb else None
    ranges = [(t["start"], t["start"] + t["level_end"][L]) for t in tiles]
    with open(d / "overview.bin", "wb") as f:
        for arr in (pos, inten) + ((rgb,) if rgb is not None else ()):
            for a, b in ranges:
                f.write(np.ascontiguousarray(arr[a:b]).tobytes())
