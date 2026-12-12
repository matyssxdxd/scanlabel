"""Floor / ceiling / wall detection on a voxel subsample of a scene.

1. Subsample: the level prefix of every tile is already one point per voxel (0.1 m by default).
2. Normals by PCA over 12 neighbours.
3. Walls: RANSAC on near-vertical points with one-point hypotheses (point + its horizontal normal), scored on a
   random subset, least-squares refit, then split into connected patches in the wall plane.
   (Replaces reflection_filter's two-point `ransac_walls`: with normals one point fixes a vertical plane, which
   needs far fewer hypotheses for the same result.)
4. Floors/ceilings: peaks of the height histogram of near-horizontal points, split into connected patches on a
   2D grid in which detected walls touching that height are cut out, so two rooms' coplanar ceilings become
   separate planes. Floor vs ceiling: walls rise above a floor's footprint and hang below a ceiling's.
Each plane comes with a 2D occupancy mask so the browser can select exactly that patch (docs/FORMAT.md).
"""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..cache import layout
from ..config import THREADS

MAX_SUB = 800_000
MIN_AREA = 0.5
MIN_WALL_AREA = 1.0


def subsample(d: Path, voxel: float = 0.08):
    """Local coordinates of a ~voxel-spaced subsample of the non-deleted points, plus the spacing used."""
    meta = layout.load_meta(d)
    n = meta["points"]
    levels = meta["levels"]
    L = max([i for i, r in enumerate(levels) if r >= voxel - 1e-9] or [0])
    while L > 0 and sum(t["level_end"][L] for t in meta["tiles"]) > MAX_SUB:
        L -= 1
    pos = np.memmap(d / "pos.bin", np.uint16, "r", shape=(n, 3))
    flags = np.memmap(d / "flags.bin", np.uint8, "r", shape=(n,))
    parts = []
    for t in meta["tiles"]:
        a, b = t["start"], t["start"] + t["level_end"][L]
        keep = (np.asarray(flags[a:b]) & layout.DELETED) == 0
        q = np.asarray(pos[a:b])[keep].astype(np.float64)
        parts.append(np.asarray(t["origin"]) + q * t["step"])
    P = np.concatenate(parts) if parts else np.zeros((0, 3))
    kept_total = n - int(np.count_nonzero(np.asarray(flags) & layout.DELETED))
    return P, float(levels[L]), kept_total


def normals(P: np.ndarray, k: int = 12, chunk: int = 200_000):
    tree = cKDTree(P)
    N = np.zeros_like(P)
    for s in range(0, len(P), chunk):
        _, nb = tree.query(P[s:s + chunk], k=min(k, len(P)), workers=THREADS)
        Q = P[nb]
        Q = Q - Q.mean(1, keepdims=True)
        C = np.einsum("nki,nkj->nij", Q, Q)
        _, V = np.linalg.eigh(C)
        N[s:s + chunk] = V[:, :, 0]
    return N


def _mask_doc(origin, u, v, cell, grid):
    h, w = grid.shape
    return {"origin": [float(x) for x in origin], "u": [float(x) for x in u], "v": [float(x) for x in v],
            "cell": float(cell), "w": int(w), "h": int(h),
            "bits": base64.b64encode(np.ascontiguousarray(grid, np.uint8).tobytes()).decode()}


def _components(occ: np.ndarray, cell: float, blocked: np.ndarray | None = None):
    """Connected patches of an occupancy grid (rows = v, cols = u): list of membership masks."""
    g = occ & ~blocked if blocked is not None else occ
    lab, k = ndimage.label(g, structure=np.ones((3, 3), bool))
    out = []
    if k == 0:
        return out
    sizes = np.bincount(lab.ravel())
    for c in range(1, k + 1):
        if sizes[c] * cell * cell < MIN_AREA:
            continue
        m = lab == c
        m = ndimage.binary_closing(m, iterations=1) | m
        grown = ndimage.binary_dilation(m, iterations=2)    # covers the strip cut out along walls
        out.append((m, grown & ~((lab > 0) & ~m)))
    return out


def _thickness(res: np.ndarray) -> float:
    if len(res) == 0:
        return 0.04
    mad = float(np.median(np.abs(res - np.median(res)))) * 1.4826
    return float(np.clip(2.5 * mad + 0.01, 0.03, 0.08))


def _walls(P, N, spacing, rng, thr=0.03, max_planes=60):
    vert = np.abs(N[:, 2]) < 0.25
    idx = np.flatnonzero(vert)
    min_pts = int(MIN_WALL_AREA / spacing ** 2)
    planes = []
    alive = np.ones(len(idx), bool)
    fails = 0
    while len(planes) < max_planes and fails < 3:
        live = np.flatnonzero(alive)
        if len(live) < min_pts:
            break
        S = P[idx[live]]
        SN = N[idx[live]]
        sub = rng.choice(len(live), min(40_000, len(live)), replace=False)
        hyp = rng.choice(len(live), min(256, len(live)), replace=False)
        hn = SN[hyp].copy()
        hn[:, 2] = 0
        nn = np.linalg.norm(hn, axis=1)
        ok = nn > 0.5
        hn, hp = hn[ok] / nn[ok, None], S[hyp][ok]
        if not len(hn):
            break
        hd = -np.einsum("ij,ij->i", hn, hp)
        Ssub, Nsub = S[sub], SN[sub]
        score = ((np.abs(Ssub @ hn.T + hd) < thr) & (np.abs(Nsub @ hn.T) > 0.8)).sum(0)
        b = int(score.argmax())
        n, dd = hn[b], hd[b]
        inl = (np.abs(S @ n + dd) < thr) & (np.abs(SN @ n) > 0.8)
        if inl.sum() < min_pts:
            fails += 1
            continue
        Q = S[inl]
        c = Q.mean(0)
        xy = Q[:, :2] - c[:2]
        _, _, vt = np.linalg.svd(xy[: min(len(xy), 50_000)], full_matrices=False)
        n = np.array([vt[1, 0], vt[1, 1], 0.0])
        dd = -float(n @ c)
        inl = (np.abs(S @ n + dd) < 2 * thr) & (np.abs(SN @ n) > 0.7)
        alive[live[inl]] = False
        Q = S[inl]
        if len(Q) >= min_pts:
            planes.append((n, dd, Q))
            fails = 0
        else:
            fails += 1
    out = []
    for n, dd, Q in planes:
        u = np.array([-n[1], n[0], 0.0])
        c = Q.mean(0)
        uu, zz = (Q - c) @ u, Q[:, 2]
        cell = 2 * spacing
        u0, z0 = uu.min(), zz.min()
        iu = ((uu - u0) / cell).astype(int)
        iz = ((zz - z0) / cell).astype(int)
        occ = np.zeros((iz.max() + 1, iu.max() + 1), bool)
        occ[iz, iu] = True
        res = Q @ n + dd
        for core, grown in _components(occ, cell):
            m = core[iz, iu]
            origin = c + u * u0 - np.array([0, 0, c[2]]) + np.array([0, 0, z0])
            origin = origin - n * (origin @ n + dd)
            js, is_ = np.nonzero(core)
            out.append({
                "kind": "wall", "normal": n.tolist(), "d": dd, "thickness": _thickness(res[m]),
                "area": float(core.sum() * cell * cell), "sub_count": int(m.sum()),
                "center": Q[m].mean(0).tolist(), "bbox_min": Q[m].min(0).tolist(), "bbox_max": Q[m].max(0).tolist(),
                "mask": _mask_doc(origin, u, [0, 0, 1], cell, grown),
                "_seg": (c + u * (u0 + is_.min() * cell), c + u * (u0 + (is_.max() + 1) * cell),
                         z0 + js.min() * cell, z0 + (js.max() + 1) * cell),
            })
    return out


def _horizontals(P, N, spacing, walls, binw=0.02):
    hor = np.abs(N[:, 2]) > 0.95
    H = P[hor]
    if len(H) == 0:
        return []
    vert = P[np.abs(N[:, 2]) < 0.3]
    zmin = H[:, 2].min()
    bins = ((H[:, 2] - zmin) / binw).astype(int)
    hist = np.bincount(bins).astype(float)
    sm = np.convolve(hist, [1, 1, 1], "same")            # points within ±3 cm of each bin
    min_pts = MIN_AREA / spacing ** 2
    peaks = []
    for i in np.argsort(-sm):
        if sm[i] < min_pts or len(peaks) > 40:
            break
        if any(abs(i - j) <= 5 for j in peaks):
            continue
        if (i == 0 or sm[i] >= sm[i - 1]) and (i == len(sm) - 1 or sm[i] >= sm[i + 1]):
            peaks.append(i)
    cell = 2 * spacing
    out = []
    for i in peaks:
        zc = zmin + (i + 0.5) * binw
        sel = np.abs(H[:, 2] - zc) < 0.06
        if sel.sum() < min_pts:
            continue
        z0 = float(np.median(H[sel, 2]))
        sel = np.abs(H[:, 2] - z0) < 0.05
        Q = H[sel]
        x0, y0 = Q[:, 0].min() - cell, Q[:, 1].min() - cell
        ix = ((Q[:, 0] - x0) / cell).astype(int)
        iy = ((Q[:, 1] - y0) / cell).astype(int)
        occ = np.zeros((iy.max() + 2, ix.max() + 2), bool)
        occ[iy, ix] = True
        blocked = np.zeros_like(occ)
        for w in walls:                                       # cut along walls that reach this height
            a, b, zlo, zhi = w["_seg"]
            if zhi < z0 - 0.3 or zlo > z0 + 0.3:
                continue
            L = np.linalg.norm(b[:2] - a[:2])
            nxy = np.asarray(w["normal"][:2]) * cell * 0.5
            t = np.linspace(0, 1, max(2, int(L / (cell / 4)) + 1))[:, None]
            q = a[:2] + (b[:2] - a[:2]) * t
            q = np.concatenate([q, q + nxy, q - nxy])
            cx, cy = ((q[:, 0] - x0) / cell).astype(int), ((q[:, 1] - y0) / cell).astype(int)
            ok = (cx >= 0) & (cy >= 0) & (cx < occ.shape[1]) & (cy < occ.shape[0])
            blocked[cy[ok], cx[ok]] = True
        res = Q[:, 2] - z0
        for core, grown in _components(occ, cell, blocked):
            m = core[iy, ix]
            if m.sum() < min_pts * 0.5:
                continue
            foot = ndimage.binary_dilation(grown, iterations=2)
            vx = ((vert[:, 0] - x0) / cell).astype(int)
            vy = ((vert[:, 1] - y0) / cell).astype(int)
            inside = (vx >= 0) & (vy >= 0) & (vx < foot.shape[1]) & (vy < foot.shape[0])
            inside[inside] = foot[vy[inside], vx[inside]]
            dz = vert[inside, 2] - z0
            above = int(((dz > 0.1) & (dz < 2.0)).sum())
            below = int(((dz < -0.1) & (dz > -2.0)).sum())
            if above > 2 * below and above > 0:
                kind, n, dd = "floor", [0.0, 0.0, 1.0], -z0
            elif below > 2 * above and below > 0:
                kind, n, dd = "ceiling", [0.0, 0.0, -1.0], z0
            else:
                kind, n, dd = "plane", [0.0, 0.0, 1.0], -z0
            out.append({
                "kind": kind, "normal": n, "d": float(dd), "thickness": _thickness(res[m]),
                "area": float(core.sum() * cell * cell), "sub_count": int(m.sum()),
                "center": Q[m].mean(0).tolist(), "bbox_min": Q[m].min(0).tolist(), "bbox_max": Q[m].max(0).tolist(),
                "mask": _mask_doc([x0, y0, z0], [1, 0, 0], [0, 1, 0], cell, grown),
            })
    return out


def detect(P: np.ndarray, spacing: float, total: int | None = None, seed: int = 0, progress=lambda s, f: None):
    rng = np.random.default_rng(seed)
    if len(P) < 100:
        return {"planes": []}
    progress("Normals", 0.1)
    N = normals(P)
    progress("Walls", 0.4)
    walls = _walls(P, N, spacing, rng)
    progress("Floors and ceilings", 0.8)
    hors = _horizontals(P, N, spacing, walls)
    order = {"floor": 0, "ceiling": 1, "wall": 2, "plane": 3}
    planes = sorted(hors + walls, key=lambda p: (order[p["kind"]], -p["area"]))
    ratio = (total / len(P)) if total else 1.0
    out = []
    for i, p in enumerate(planes[:200]):
        p.pop("_seg", None)
        p["id"] = i
        p["count"] = int(round(p.pop("sub_count") * ratio))
        out.append(p)
    progress("Done", 1.0)
    return {"planes": out, "spacing": spacing, "subsample_points": int(len(P))}


def run(d: Path, voxel: float = 0.08, progress=lambda s, f: None):
    progress("Subsampling", 0.02)
    P, spacing, total = subsample(d, voxel)
    return detect(P, spacing, total, progress=progress)
