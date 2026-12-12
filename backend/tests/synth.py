"""Synthetic indoor scenes and writers for LAS/E57/PLY test files.
The room geometry is adapted from room_points() in reflection_filter/tests/conftest.py."""
from __future__ import annotations

import laspy
import numpy as np

FLOOR, CEILING, WALL, OTHER = 2, 3, 4, 1
ROOM_A = (0.0, 5.0)
ROOM_B = (5.3, 10.3)
DEPTH_Y = 4.0
HEIGHT = 2.7
DOOR_Y = (1.5, 2.4)
DOOR_Z = 2.1


def _plane(axis_vals, fixed_axis, fixed, step):
    """Grid of points on an axis-aligned rectangle: axis_vals = {axis: (lo, hi)} for the two free axes."""
    (a0, (lo0, hi0)), (a1, (lo1, hi1)) = sorted(axis_vals.items())
    u, v = np.meshgrid(np.arange(lo0, hi0, step), np.arange(lo1, hi1, step))
    P = np.zeros((u.size, 3))
    P[:, a0], P[:, a1], P[:, fixed_axis] = u.ravel(), v.ravel(), fixed
    return P


def two_rooms(rng, step=0.04, noise=0.003, hotspot=20000):
    """Two rooms side by side (x) with coplanar floors and ceilings, a 0.3 m dividing wall with a door,
    a furniture box and a dense patch of floor. Returns points (N,3) and labels (N,) uint8."""
    parts = []

    def add(P, label):
        parts.append((P, np.full(len(P), label, np.uint8)))

    for x0, x1 in (ROOM_A, ROOM_B):
        add(_plane({0: (x0, x1), 1: (0, DEPTH_Y)}, 2, 0.0, step), FLOOR)
        add(_plane({0: (x0, x1), 1: (0, DEPTH_Y)}, 2, HEIGHT, step), CEILING)
        for y in (0.0, DEPTH_Y):
            add(_plane({0: (x0, x1), 2: (0, HEIGHT)}, 1, y, step), WALL)
    for x in (ROOM_A[0], ROOM_B[1]):
        add(_plane({1: (0, DEPTH_Y), 2: (0, HEIGHT)}, 0, x, step), WALL)
    for x in (ROOM_A[1], ROOM_B[0]):                                   # dividing wall faces, minus the door
        P = _plane({1: (0, DEPTH_Y), 2: (0, HEIGHT)}, 0, x, step)
        door = (P[:, 1] > DOOR_Y[0]) & (P[:, 1] < DOOR_Y[1]) & (P[:, 2] < DOOR_Z)
        add(P[~door], WALL)
    for y in DOOR_Y:                                                   # door reveals and lintel
        add(_plane({0: (ROOM_A[1], ROOM_B[0]), 2: (0, DOOR_Z)}, 1, y, step), WALL)
    add(_plane({0: (ROOM_A[1], ROOM_B[0]), 1: DOOR_Y}, 2, DOOR_Z, step), WALL)
    add(_plane({0: (ROOM_A[1], ROOM_B[0]), 1: DOOR_Y}, 2, 0.0, step), FLOOR)
    bx, by, bh = (1.0, 1.8), (1.0, 1.8), 0.9                            # furniture box
    for x in bx:
        add(_plane({1: by, 2: (0, bh)}, 0, x, step), OTHER)
    for y in by:
        add(_plane({0: bx, 2: (0, bh)}, 1, y, step), OTHER)
    add(_plane({0: bx, 1: by}, 2, bh, step), OTHER)
    if hotspot:                                                        # dense patch near a scanner position
        r = 0.5 * np.sqrt(rng.random(hotspot))
        a = rng.random(hotspot) * 2 * np.pi
        add(np.stack([3.0 + r * np.cos(a), 2.0 + r * np.sin(a), np.zeros(hotspot)], 1), FLOOR)
    P = np.concatenate([p for p, _ in parts])
    L = np.concatenate([l for _, l in parts])
    P = P + rng.normal(0, noise, P.shape)
    perm = rng.permutation(len(P))
    return P[perm], L[perm]


def write_las(path, P, labels, *, point_format=3, version="1.2", scale=0.001, offset=None, extra=None,
              intensity=None, rgb=None, synthetic_bits=None):
    h = laspy.LasHeader(point_format=point_format, version=version)
    h.scales = [scale] * 3
    h.offsets = np.floor(P.min(0)) if offset is None else offset
    for name, arr in (extra or {}).items():
        h.add_extra_dim(laspy.ExtraBytesParams(name=name, type=arr.dtype))
    las = laspy.LasData(h)
    las.x, las.y, las.z = P[:, 0], P[:, 1], P[:, 2]
    las.classification = labels
    n = len(P)
    las.intensity = (np.arange(n) % 4000).astype(np.uint16) if intensity is None else intensity
    if "red" in las.point_format.dimension_names:
        c = (np.arange(n)[:, None] * np.array([7, 13, 29]) % 65535).astype(np.uint16) if rgb is None else rgb
        las.red, las.green, las.blue = c[:, 0], c[:, 1], c[:, 2]
    if synthetic_bits is not None:
        las.synthetic = synthetic_bits
    las.point_source_id = (np.arange(n) % 3).astype(np.uint16)
    for name, arr in (extra or {}).items():
        las[name] = arr
    las.write(path)
    return path


def rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def write_e57(path, P, intensity, stations=3, rng=None):
    """Split P into `stations` scans, each stored in its own frame with a pose. Returns (station, poses)."""
    import pye57
    rng = rng or np.random.default_rng(0)
    st = rng.integers(0, stations, len(P))
    w = pye57.E57(str(path), mode="w")
    poses = []
    for i in range(stations):
        th = 0.3 + 0.7 * i
        R = rot_z(th)
        t = np.array([1.0 + i, 2.0 - i, 0.5 * i])
        q = np.array([np.cos(th / 2), 0, 0, np.sin(th / 2)])
        m = st == i
        L = (P[m] - t) @ R                       # world = L @ R.T + t
        w.write_scan_raw({"cartesianX": L[:, 0].copy(), "cartesianY": L[:, 1].copy(), "cartesianZ": L[:, 2].copy(),
                          "intensity": intensity[m].astype(np.float64)}, name=f"st{i}", rotation=q, translation=t)
        poses.append((R, t))
    w.close()
    return st, poses


def write_ply(path, P, labels, *, binary=True, big_endian=False, rgb=True):
    n = len(P)
    props = [("x", "f8", "double"), ("y", "f8", "double"), ("z", "f8", "double"), ("intensity", "f4", "float")]
    if rgb:
        props += [("red", "u1", "uchar"), ("green", "u1", "uchar"), ("blue", "u1", "uchar")]
    props.append(("label", "u1", "uchar"))
    end = ">" if big_endian else "<"
    rec = np.empty(n, [(k, end + t) for k, t, _ in props])
    rec["x"], rec["y"], rec["z"] = P[:, 0], P[:, 1], P[:, 2]
    rec["intensity"] = (np.arange(n) % 100).astype(np.float32)
    if rgb:
        rec["red"], rec["green"], rec["blue"] = 10, 20, 30
    rec["label"] = labels
    fmt = "ascii" if not binary else ("binary_big_endian" if big_endian else "binary_little_endian")
    head = f"ply\nformat {fmt} 1.0\ncomment synthetic\nelement vertex {n}\n"
    head += "".join(f"property {pt} {k}\n" for k, _, pt in props) + "end_header\n"
    with open(path, "wb") as f:
        f.write(head.encode())
        if binary:
            f.write(rec.tobytes())
        else:
            for r in rec:
                f.write((" ".join(repr(float(r[k])) if t.startswith("f") else str(int(r[k]))
                                  for k, t, _ in props) + "\n").encode())
    return path
