"""Cache directory layout, scene ids and meta.json/state.json helpers (see docs/FORMAT.md)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from ..config import FORMAT, scenes_root

DELETED, HIDDEN = 1, 2
FLAG_MASK = DELETED | HIDDEN
SERVED = ("pos.bin", "intensity.bin", "rgb.bin", "class.bin", "flags.bin", "overview.bin", "class_orig.bin",
          "noise_density.bin", "noise_cluster.bin")


def scene_id(path: str, label_field: str | None, max_points: int) -> str:
    p = os.path.abspath(path)
    st = os.stat(p)
    key = f"{p}|{st.st_size}|{int(st.st_mtime)}|{label_field or 'auto'}|{max_points}|{FORMAT}"
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def scene_dir(sid: str) -> Path:
    if not sid or not all(c in "0123456789abcdef" for c in sid):
        raise ValueError("bad scene id")
    return scenes_root() / sid


def is_built(d: Path) -> bool:
    return (d / "meta.json").is_file()


def read_json(path: Path):
    with open(path) as f:
        return json.load(f)


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def load_meta(d: Path) -> dict:
    return read_json(d / "meta.json")


def revision(d: Path) -> int:
    try:
        return int(read_json(d / "state.json").get("revision", 0))
    except FileNotFoundError:
        return 0


def bump_revision(d: Path) -> int:
    r = revision(d) + 1
    write_json(d / "state.json", {"revision": r})
    return r
