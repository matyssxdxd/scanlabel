"""Chunked LAS/LAZ reading. Never loads the whole file: points come through laspy's chunk_iterator, and only
the integer X/Y/Z plus the requested attributes are kept from each chunk."""
from __future__ import annotations

import os

import laspy
import numpy as np

from .sources import Chunk, label_candidate, select

RGB_FORMATS = {2, 3, 5, 7, 8, 10}


class LasSource:
    def __init__(self, path: str):
        self.path = path
        with laspy.open(path) as r:
            h = r.header
            self.header = h
            pf = h.point_format
            extra = [d for d in pf.extra_dimensions if d.num_elements == 1]
            self.extra_dims = [d.name for d in pf.extra_dimensions]
            self.label_dims = ["classification"] + [d.name for d in extra if label_candidate(d.name, d.dtype)]
            self.info = {
                "format": "laz" if path.lower().endswith(".laz") else "las",
                "point_count": int(h.point_count),
                "las_version": f"{h.version.major}.{h.version.minor}",
                "point_format": int(pf.id),
                "scale": [float(s) for s in h.scales],
                "offset": [float(o) for o in h.offsets],
                "extra_dims": self.extra_dims,
                "scans": 1,
                "header_min": [float(v) for v in h.mins],
                "header_max": [float(v) for v in h.maxs],
            }
        self.has_rgb = self.info["point_format"] in RGB_FORMATS
        self.has_intensity = True
        self.scale = np.asarray(self.info["scale"], np.float64)
        self.offset = np.asarray(self.info["offset"], np.float64)

    @property
    def point_count(self) -> int:
        return self.info["point_count"]

    def chunks(self, size: int, decimation: int = 1, labels: list[str] | None = None, world: bool = False,
               coords: bool = True):
        labels = self.label_dims if labels is None else labels
        start = 0
        with open(self.path, "rb") as f, laspy.open(f, closefd=False) as r:
            for pts in r.chunk_iterator(size):
                n = len(pts)
                sel = select(start, n, decimation)
                full = len(sel) == n

                def take(name):
                    a = np.asarray(pts[name])
                    return a if full else a[sel]

                if coords or world:
                    X, Y, Z = (take(k).astype(np.int64) for k in ("X", "Y", "Z"))
                else:
                    X = Y = Z = None
                ch = Chunk(start=start, n=n, idx=sel.astype(np.int64) + start, X=X, Y=Y, Z=Z,
                           intensity=take("intensity"))
                if self.has_rgb:
                    ch.rgb = np.stack([take("red"), take("green"), take("blue")], 1).astype(np.uint16)
                for name in labels:
                    ch.labels[name] = take(name)
                if world:
                    ch.world = np.stack([X * self.scale[0] + self.offset[0], Y * self.scale[1] + self.offset[1],
                                         Z * self.scale[2] + self.offset[2]], 1)
                yield ch
                start += n
                try:   # the source is read once per pass; keep it from crowding out the page cache
                    os.posix_fadvise(f.fileno(), 0, f.tell(), os.POSIX_FADV_DONTNEED)
                except (AttributeError, OSError):
                    pass
