"""GET /api/fs: browse folders for openable point cloud files."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, HTTPException

from ..config import SOURCE_EXTS, fs_root

router = APIRouter()


@router.get("/fs")
def list_dir(dir: str | None = None):
    p = Path(dir).expanduser() if dir else fs_root()
    if not p.is_absolute():
        raise HTTPException(400, "dir must be an absolute path")
    if not p.is_dir():
        raise HTTPException(404, f"{p} is not a folder")
    dirs, files = [], []
    try:
        with os.scandir(p) as it:
            for e in it:
                if e.name.startswith("."):
                    continue
                try:
                    if e.is_dir():
                        dirs.append({"name": e.name, "path": str(p / e.name), "type": "dir", "size": None, "format": None})
                    elif e.is_file():
                        ext = Path(e.name).suffix.lower()
                        if ext in SOURCE_EXTS:
                            files.append({"name": e.name, "path": str(p / e.name), "type": "file",
                                          "size": e.stat().st_size, "format": SOURCE_EXTS[ext]})
                except OSError:
                    continue
    except PermissionError:
        raise HTTPException(403, f"no permission to read {p}")
    key = lambda e: e["name"].lower()  # noqa: E731
    parent = str(p.parent) if p.parent != p else None
    return {"dir": str(p), "parent": parent, "entries": sorted(dirs, key=key) + sorted(files, key=key)}
