"""Process-wide settings. Imported first by the package so the thread caps are in the environment before
numpy/numba load (they read these variables only once, at import)."""
from __future__ import annotations

import os
from pathlib import Path

THREADS = int(os.environ.get("SCANLABEL_THREADS", "4"))
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, str(THREADS))

VERSION = "0.1.0"
FORMAT = 1                      # cache format version (docs/FORMAT.md)
DEFAULT_PORT = 8765
DEFAULT_MAX_POINTS = 60_000_000
CHUNK = 1_000_000               # source points read at a time (bounds per-chunk working memory)
TILE_MAX = 100_000              # split octree leaves holding more points than this
LEVELS = (0.4, 0.2, 0.1, 0.05, 0.025)
OVERVIEW_MAX = 2_000_000
SOURCE_EXTS = {".las": "las", ".laz": "laz", ".e57": "e57", ".ply": "ply"}


def cache_root() -> Path:
    return Path(os.environ.get("SCANLABEL_CACHE", Path.home() / ".cache" / "scanlabel")).expanduser()


def scenes_root() -> Path:
    return cache_root() / "scenes"


def jobs_root() -> Path:
    return cache_root() / "jobs"


def fs_root() -> Path:
    return Path(os.environ.get("SCANLABEL_ROOT", Path.home())).expanduser()


def job_mode() -> str:
    """'process' (default: one niced worker process) or 'thread' (tests)."""
    return os.environ.get("SCANLABEL_JOBS", "process")


def frontend_dist() -> Path:
    env = os.environ.get("SCANLABEL_FRONTEND")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "frontend" / "dist"
