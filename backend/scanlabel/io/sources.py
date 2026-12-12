"""Uniform chunked access to LAS/LAZ, E57 and PLY sources.

Every reader yields `Chunk`s in source order. Coordinates come as int64 on an integer grid
(`world = X * scale + offset`): for LAS that is the file's own grid, for E57/PLY a 1 mm grid. `idx` holds the
global source index of every returned point (after dropping invalid points and decimation), which is what the
cache stores in perm.bin and what export uses to find a point again.
"""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np

from ..config import CHUNK, SOURCE_EXTS

LABEL_HINTS = ("class", "label", "pred", "seg", "semantic")
FLOAT_GRID = 0.001             # integer grid for E57/PLY sources


@dataclasses.dataclass
class Chunk:
    start: int                  # global source index of the first raw point of the chunk
    n: int                      # raw points in the chunk (before selection)
    idx: np.ndarray             # int64 global source index of each returned point
    X: np.ndarray               # int64 grid coordinates
    Y: np.ndarray
    Z: np.ndarray
    intensity: np.ndarray | None = None      # raw values (any numeric dtype)
    rgb: np.ndarray | None = None            # uint16 (n, 3)
    labels: dict = dataclasses.field(default_factory=dict)   # name -> integer-valued array
    station: np.ndarray | None = None        # uint16 scan index (E57)
    world: np.ndarray | None = None          # float64 (n, 3) exact coordinates (E57/PLY)


def source_format(path: str | os.PathLike) -> str:
    ext = Path(path).suffix.lower()
    if ext not in SOURCE_EXTS:
        raise ValueError(f"unsupported file type: {ext or '(none)'}")
    return SOURCE_EXTS[ext]


def open_source(path: str | os.PathLike):
    fmt = source_format(path)
    if fmt in ("las", "laz"):
        from .las_reader import LasSource
        return LasSource(str(path))
    if fmt == "e57":
        from .e57_reader import E57Source
        return E57Source(str(path))
    from .ply_reader import PlySource
    return PlySource(str(path))


def select(start: int, n: int, decimation: int, valid: np.ndarray | None = None) -> np.ndarray:
    """Positions inside a chunk to keep: every `decimation`-th global index, valid points only."""
    g = np.arange(start, start + n, dtype=np.int64)
    m = np.ones(n, bool) if decimation <= 1 else (g % decimation == 0)
    if valid is not None:
        m &= valid
    return np.nonzero(m)[0]


def label_candidate(name: str, dtype: np.dtype) -> bool:
    """Integer dims are always selectable as a label source; float dims only when named like labels."""
    kind = np.dtype(dtype).kind
    if kind in "ui":
        return True
    return kind == "f" and any(h in name.lower() for h in LABEL_HINTS)


def chunk_size() -> int:
    return int(os.environ.get("SCANLABEL_CHUNK", CHUNK))
