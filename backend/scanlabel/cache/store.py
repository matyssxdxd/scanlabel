"""Mutable scene state in the cache: class.bin and flags.bin, edited through binary edit frames."""
from __future__ import annotations

import struct
import threading
from pathlib import Path

import numpy as np

from . import layout

ATTRS = {0: "class.bin", 1: "flags.bin"}
_locks: dict[str, threading.Lock] = {}
_guard = threading.Lock()


def lock_for(d: Path) -> threading.Lock:
    with _guard:
        return _locks.setdefault(str(d), threading.Lock())


def parse_frames(body: bytes, n: int):
    """[(attr, start, bytes)] from an edit request; raises ValueError on malformed input."""
    out, o, L = [], 0, len(body)
    while o < L:
        if o + 12 > L:
            raise ValueError("truncated edit record header")
        attr, start, count = struct.unpack_from("<B3xII", body, o)
        o += 12
        if attr not in ATTRS:
            raise ValueError(f"unknown attribute {attr}")
        if start + count > n:
            raise ValueError(f"edit range {start}+{count} is outside 0..{n}")
        if o + count > L:
            raise ValueError("truncated edit record data")
        out.append((attr, start, body[o:o + count]))
        o += (count + 3) & ~3
    return out


def apply_edits(d: Path, body: bytes) -> int:
    meta = layout.load_meta(d)
    n = meta["points"]
    frames = parse_frames(body, n)
    with lock_for(d):
        maps = {}
        for attr, start, data in frames:
            if attr not in maps:
                maps[attr] = np.memmap(d / ATTRS[attr], np.uint8, "r+", shape=(n,))
            a = np.frombuffer(data, np.uint8)
            if attr == 1:
                a = a & layout.FLAG_MASK
            maps[attr][start:start + len(a)] = a
        for m in maps.values():
            m.flush()
        return layout.bump_revision(d)


def read(d: Path, name: str, n: int, shape=None, dtype=np.uint8):
    return np.memmap(d / name, dtype, "r", shape=shape or (n,))


def reset(d: Path, hidden: bool = True, deleted: bool = True, labels: bool = False) -> dict:
    """Return the scene towards the ingested state: show hidden points, restore deleted ones, and/or copy the
    original labels back. Returns how many points changed and the new revision."""
    n = layout.load_meta(d)["points"]
    out = {"shown": 0, "restored": 0, "relabeled": 0}
    with lock_for(d):
        flags = np.memmap(d / "flags.bin", np.uint8, "r+", shape=(n,))
        clear = (layout.HIDDEN if hidden else 0) | (layout.DELETED if deleted else 0)
        cls = np.memmap(d / "class.bin", np.uint8, "r+", shape=(n,)) if labels else None
        orig = np.memmap(d / "class_orig.bin", np.uint8, "r", shape=(n,)) if labels else None
        for s in range(0, n, 8_000_000):
            f = np.asarray(flags[s:s + 8_000_000])
            if hidden:
                out["shown"] += int(np.count_nonzero(f & layout.HIDDEN))
            if deleted:
                out["restored"] += int(np.count_nonzero(f & layout.DELETED))
            if clear:
                flags[s:s + 8_000_000] = f & ~np.uint8(clear)
            if labels:
                c, o = np.asarray(cls[s:s + 8_000_000]), np.asarray(orig[s:s + 8_000_000])
                out["relabeled"] += int(np.count_nonzero(c != o))
                cls[s:s + 8_000_000] = o
        flags.flush()
        if cls is not None:
            cls.flush()
        out["revision"] = layout.bump_revision(d)
    return out
