import numpy as np

from helpers import set_class, set_flags
from scanlabel.cache import ingest, layout, store


def test_reset_restores_flags_and_labels(las_file):
    sid, meta = ingest.build(las_file)
    d = layout.scene_dir(sid)
    n = meta["points"]
    orig = np.fromfile(d / "class_orig.bin", np.uint8).copy()
    set_flags(d, meta, np.arange(0, n, 3), layout.HIDDEN)
    set_flags(d, meta, np.arange(1, n, 3), layout.DELETED)
    set_class(d, meta, np.arange(0, n, 5), 9)
    changed = int(np.count_nonzero(np.fromfile(d / "class.bin", np.uint8) != orig))

    r = store.reset(d, hidden=True, deleted=False, labels=False)
    f = np.fromfile(d / "flags.bin", np.uint8)
    assert r["shown"] == len(range(0, n, 3)) and r["restored"] == 0
    assert not np.any(f & layout.HIDDEN) and np.count_nonzero(f & layout.DELETED) == len(range(1, n, 3))

    r = store.reset(d, hidden=True, deleted=True, labels=True)
    assert r["restored"] == len(range(1, n, 3)) and r["relabeled"] == changed
    assert not np.any(np.fromfile(d / "flags.bin", np.uint8))
    assert np.array_equal(np.fromfile(d / "class.bin", np.uint8), orig)
    assert r["revision"] > 0
