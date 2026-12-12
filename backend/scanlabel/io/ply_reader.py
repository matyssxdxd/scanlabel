"""Minimal PLY reader (binary little/big endian and ascii) for the vertex element: x/y/z plus optional
intensity, colour and label properties. Binary files are memory-mapped; ascii files are parsed in chunks."""
from __future__ import annotations

import itertools

import numpy as np

from .sources import FLOAT_GRID, Chunk, label_candidate, select

PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}
INTENSITY_NAMES = ("intensity", "scalar_intensity", "scalar_Intensity", "reflectance", "scalar_reflectance")
RGB_NAMES = (("red", "green", "blue"), ("r", "g", "b"), ("diffuse_red", "diffuse_green", "diffuse_blue"))


def read_header(path: str):
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError("not a PLY file")
        fmt, elements, cur = None, [], None
        while True:
            line = f.readline()
            if not line:
                raise ValueError("PLY header has no end_header")
            parts = line.decode("ascii", "replace").split()
            if not parts or parts[0] in ("comment", "obj_info"):
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                cur = {"name": parts[1], "count": int(parts[2]), "props": [], "has_list": False}
                elements.append(cur)
            elif parts[0] == "property":
                if parts[1] == "list":
                    cur["has_list"] = True
                    cur["props"].append((parts[4], None))
                else:
                    if parts[1] not in PLY_TYPES:
                        raise ValueError(f"unknown PLY type {parts[1]}")
                    cur["props"].append((parts[2], PLY_TYPES[parts[1]]))
            elif parts[0] == "end_header":
                return fmt, elements, f.tell()


class PlySource:
    def __init__(self, path: str):
        self.path = path
        fmt, elements, self.data_offset = read_header(path)
        if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
            raise ValueError(f"unsupported PLY format {fmt}")
        self.fmt = fmt
        if not elements or elements[0]["name"] != "vertex":
            raise ValueError("PLY files must start with the vertex element")
        v = elements[0]
        if v["has_list"]:
            raise ValueError("list properties in the PLY vertex element are not supported")
        names = [p[0] for p in v["props"]]
        for k in ("x", "y", "z"):
            if k not in names:
                raise ValueError(f"PLY vertex element has no '{k}' property")
        end = "<" if fmt != "binary_big_endian" else ">"
        self.dtype = np.dtype([(n, end + t) for n, t in v["props"]])
        self.count = v["count"]
        self.names = names
        self.intensity_name = next((n for n in INTENSITY_NAMES if n in names), None)
        self.rgb_names = next((t for t in RGB_NAMES if all(n in names for n in t)), None)
        self.label_dims = [n for n, t in v["props"] if n not in ("x", "y", "z") and n != self.intensity_name
                           and not (self.rgb_names and n in self.rgb_names) and label_candidate(n, t)
                           and any(h in n.lower() for h in ("class", "label", "seg", "pred"))]
        if "classification" not in self.label_dims:
            self.label_dims.insert(0, "classification")
        self.has_rgb = self.rgb_names is not None
        self.has_intensity = self.intensity_name is not None
        self.scale = np.full(3, FLOAT_GRID)
        self.offset = self._offset()
        self.info = {
            "format": "ply", "point_count": self.count, "las_version": None, "point_format": None,
            "scale": self.scale.tolist(), "offset": self.offset.tolist(),
            "extra_dims": [n for n in names if n not in ("x", "y", "z")], "scans": 1,
        }

    @property
    def point_count(self) -> int:
        return self.count

    def _memmap(self):
        return np.memmap(self.path, dtype=self.dtype, mode="r", offset=self.data_offset, shape=(self.count,))

    def _offset(self):
        if self.count == 0:
            return np.zeros(3)
        first = next(self._raw_chunks(min(self.count, 100_000)))
        return np.floor(np.array([float(np.nanmin(first[k])) for k in ("x", "y", "z")]))

    def _raw_chunks(self, size):
        if self.fmt == "ascii":
            with open(self.path, "rb") as f:
                f.seek(self.data_offset)
                left = self.count
                while left > 0:
                    n = min(size, left)
                    lines = list(itertools.islice(f, n))
                    if len(lines) < n:
                        raise ValueError("PLY file ends early")
                    a = np.loadtxt(lines, dtype=np.float64, ndmin=2)
                    if a.shape[1] < len(self.names):
                        raise ValueError("PLY ascii rows have too few values")
                    rec = np.empty(n, self.dtype)
                    for j, name in enumerate(self.names):
                        rec[name] = a[:, j]
                    yield rec
                    left -= n
        else:
            mm = self._memmap()
            for s in range(0, self.count, size):
                yield np.asarray(mm[s:s + size])

    def chunks(self, size: int, decimation: int = 1, labels: list[str] | None = None, world: bool = False,
               coords: bool = True):
        labels = self.label_dims if labels is None else labels
        start = 0
        for rec in self._raw_chunks(size):
            n = len(rec)
            W = np.stack([rec[k].astype(np.float64) for k in ("x", "y", "z")], 1)
            sel = select(start, n, decimation, np.isfinite(W).all(1))
            W = W[sel]
            G = np.round((W - self.offset) / FLOAT_GRID).astype(np.int64)
            ch = Chunk(start=start, n=n, idx=sel.astype(np.int64) + start, X=G[:, 0], Y=G[:, 1], Z=G[:, 2], world=W)
            if self.intensity_name:
                ch.intensity = rec[self.intensity_name][sel].astype(np.float64)
            if self.rgb_names:
                c = np.stack([rec[k][sel] for k in self.rgb_names], 1)
                if c.dtype.kind == "f":
                    c = np.clip(c * (255.0 if np.nanmax(c, initial=0) <= 1.0 else 1.0), 0, 65535)
                ch.rgb = c.astype(np.uint16)
            for name in labels:   # "classification" without such a property is a virtual all-zero field
                ch.labels[name] = rec[name][sel] if name in self.names else np.zeros(len(sel), np.uint8)
            yield ch
            start += n
