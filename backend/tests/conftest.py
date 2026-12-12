import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("SCANLABEL_JOBS", "thread")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import synth  # noqa: E402


@pytest.fixture(autouse=True)
def cache_dir(tmp_path, monkeypatch):
    c = tmp_path / "cache"
    monkeypatch.setenv("SCANLABEL_CACHE", str(c))
    monkeypatch.setenv("SCANLABEL_ROOT", str(tmp_path))
    return c


@pytest.fixture(scope="session")
def rooms():
    rng = np.random.default_rng(7)
    return synth.two_rooms(rng)


@pytest.fixture
def las_file(tmp_path, rooms):
    P, L = rooms
    return str(synth.write_las(tmp_path / "rooms.las", P + np.array([474980.0, 313667.0, 8.0]), L))
