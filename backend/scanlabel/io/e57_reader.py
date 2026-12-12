"""Chunked multi-scan E57 reading. Each scan's points are moved into the common frame with the scan pose.
Global source index = running index over all scans in file order, counting invalid points too, so that export
can re-read the file and find every point again."""
from __future__ import annotations

import numpy as np

from .sources import FLOAT_GRID, Chunk, select


def quat_to_R(q):
    """Rotation matrix from a unit quaternion given as (w, x, y, z).
    Vendored from reflection_filter/e57_io.py."""
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class E57Source:
    def __init__(self, path: str):
        import pye57
        self.path = path
        e = pye57.E57(path)
        try:
            self.scans = []
            for i in range(e.scan_count):
                h = e.get_header(i)
                fields = set(h.point_fields)
                cart = {"cartesianX", "cartesianY", "cartesianZ"} <= fields
                sph = {"sphericalRange", "sphericalAzimuth", "sphericalElevation"} <= fields
                if not cart and not sph:
                    raise ValueError(f"scan {i} has no cartesian or spherical coordinates")
                try:
                    lim = (float(h.intensityMinimum), float(h.intensityMaximum))
                except Exception:
                    lim = None
                self.scans.append({
                    "count": int(h.point_count),
                    "R": quat_to_R(h.rotation) if h.has_pose() else np.eye(3),
                    "t": np.asarray(h.translation, np.float64) if h.has_pose() else np.zeros(3),
                    "cartesian": cart,
                    "intensity": "intensity" in fields,
                    "rgb": {"colorRed", "colorGreen", "colorBlue"} <= fields,
                    "invalid": ("cartesianInvalidState" if cart else "sphericalInvalidState") in fields,
                    "intensity_limits": lim,
                })
        finally:
            e.close()
        n = sum(s["count"] for s in self.scans)
        t = np.mean([s["t"] for s in self.scans], 0) if self.scans else np.zeros(3)
        self.offset = np.floor(t)
        self.scale = np.full(3, FLOAT_GRID)
        self.has_rgb = any(s["rgb"] for s in self.scans)
        self.has_intensity = any(s["intensity"] for s in self.scans)
        self.label_dims = ["classification"]          # E57 carries no labels: everything starts as class 0
        self.info = {
            "format": "e57", "point_count": n, "las_version": None, "point_format": None,
            "scale": self.scale.tolist(), "offset": self.offset.tolist(), "extra_dims": [],
            "scans": len(self.scans),
        }

    @property
    def point_count(self) -> int:
        return self.info["point_count"]

    def chunks(self, size: int, decimation: int = 1, labels=None, world: bool = False, coords: bool = True):
        import pye57
        e = pye57.E57(self.path)
        start = 0
        try:
            for si, s in enumerate(self.scans):
                fields = (["cartesianX", "cartesianY", "cartesianZ"] if s["cartesian"]
                          else ["sphericalRange", "sphericalAzimuth", "sphericalElevation"])
                inv_name = "cartesianInvalidState" if s["cartesian"] else "sphericalInvalidState"
                if s["invalid"]:
                    fields.append(inv_name)
                if s["intensity"]:
                    fields.append("intensity")
                if s["rgb"]:
                    fields += ["colorRed", "colorGreen", "colorBlue"]
                h = e.get_header(si)
                cap = max(1, min(size, s["count"]))
                data, bufs = e.make_buffers(fields, cap)
                reader = h.points.reader(bufs)
                try:
                    while True:
                        got = reader.read()
                        if got <= 0:
                            break
                        yield self._chunk(si, s, data, got, start, decimation, inv_name)
                        start += got
                finally:
                    reader.close()
        finally:
            e.close()

    def _chunk(self, si, s, data, got, start, decimation, inv_name):
        if s["cartesian"]:
            L = np.stack([data[k][:got] for k in ("cartesianX", "cartesianY", "cartesianZ")], 1).astype(np.float64)
        else:
            r, az, el = (data[k][:got].astype(np.float64) for k in
                         ("sphericalRange", "sphericalAzimuth", "sphericalElevation"))
            L = np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)], 1)
        valid = np.isfinite(L).all(1)
        if s["invalid"]:
            valid &= data[inv_name][:got] == 0
        sel = select(start, got, decimation, valid)
        W = L[sel] @ s["R"].T + s["t"]
        G = np.round((W - self.offset) / FLOAT_GRID).astype(np.int64)
        ch = Chunk(start=start, n=got, idx=sel.astype(np.int64) + start, X=G[:, 0], Y=G[:, 1], Z=G[:, 2], world=W)
        if s["intensity"]:
            ch.intensity = data["intensity"][:got][sel].astype(np.float64)
        elif self.has_intensity:
            ch.intensity = np.zeros(len(sel))
        if self.has_rgb:
            if s["rgb"]:
                ch.rgb = np.stack([data[k][:got][sel] for k in ("colorRed", "colorGreen", "colorBlue")], 1).astype(np.uint16)
            else:
                ch.rgb = np.full((len(sel), 3), 200, np.uint16)
        ch.labels["classification"] = np.zeros(len(sel), np.uint8)
        ch.station = np.full(len(sel), si, np.uint16)
        return ch
