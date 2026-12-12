import json

import laspy
import numpy as np
import pytest

import synth
from helpers import decode_world, perm
from scanlabel.cache import ingest, layout
from scanlabel.config import LEVELS, TILE_MAX


def build(path, **kw):
    sid, meta = ingest.build(path, **kw)
    return layout.scene_dir(sid), meta


def test_tiles_perm_positions(las_file, monkeypatch):
    monkeypatch.setenv("SCANLABEL_CHUNK", "7000")          # many chunk boundaries
    d, meta = build(las_file)
    src = laspy.read(las_file)
    n = len(src.points)
    assert meta["points"] == n and meta["decimation"] == 1
    p = perm(d, meta)
    assert np.array_equal(np.sort(p), np.arange(n))       # bijection
    # tiles cover [0, N) contiguously, and stay small
    starts = [t["start"] for t in meta["tiles"]]
    assert starts[0] == 0 and all(a["start"] + a["count"] == b["start"] for a, b in zip(meta["tiles"], meta["tiles"][1:]))
    assert sum(t["count"] for t in meta["tiles"]) == n
    assert max(t["count"] for t in meta["tiles"]) <= TILE_MAX
    # dequantized positions are the source coordinates (scale 0.001, step 0.001: exact up to float error)
    W = decode_world(d, meta)
    S = np.stack([src.x, src.y, src.z], 1)[p]
    assert np.abs(W - S).max() < 1e-6
    # labels follow the points
    cls = np.fromfile(d / "class.bin", np.uint8)
    assert np.array_equal(cls, np.asarray(src.classification)[p])
    assert np.array_equal(np.fromfile(d / "class_orig.bin", np.uint8), cls)
    assert not np.fromfile(d / "flags.bin", np.uint8).any()
    hist = {}
    for t in meta["tiles"]:
        for c, k in t["classes"]:
            hist[c] = hist.get(c, 0) + k
    assert hist == dict(meta["class_counts"]) == dict(zip(*np.unique(cls, return_counts=True)))
    assert meta["center"][0] > 474980 and abs(meta["bbox_min"][0]) < 10


def test_level_order(las_file):
    d, meta = build(las_file)
    W = decode_world(d, meta)
    for t in meta["tiles"]:
        a = t["start"]
        o = np.asarray(meta["center"]) + np.asarray(t["origin"])
        le = t["level_end"]
        assert le[-1] == t["count"] and all(x <= y for x, y in zip(le, le[1:]))
        for lev, r in enumerate(LEVELS):
            pre = W[a:a + le[lev]]
            vox = np.floor((pre - o) / r + 1e-9).astype(np.int64)
            # one point per voxel within the prefix ...
            assert len(np.unique(vox, axis=0)) == len(vox)
            # ... and every voxel of the tile is covered by the prefix
            allv = np.unique(np.floor((W[a:a + t["count"]] - o) / r + 1e-9).astype(np.int64), axis=0)
            assert len(allv) == len(vox)


def test_overview(las_file):
    d, meta = build(las_file)
    L = meta["overview_level"]
    M = sum(t["level_end"][L] for t in meta["tiles"])
    assert meta["overview_points"] == M
    raw = (d / "overview.bin").read_bytes()
    assert len(raw) == M * (6 + 1 + (3 if meta["has_rgb"] else 0))
    pos = np.fromfile(d / "pos.bin", np.uint16).reshape(-1, 3)
    ov = np.frombuffer(raw[: 6 * M], np.uint16).reshape(-1, 3)
    o = 0
    for t in meta["tiles"]:
        k = t["level_end"][L]
        assert np.array_equal(ov[o:o + k], pos[t["start"]:t["start"] + k])
        o += k


def test_fine_scale_and_pf2(tmp_path, rooms):
    P, L = rooms
    f = synth.write_las(tmp_path / "fine.las", P + 100, L, point_format=2, scale=0.0001)
    d, meta = build(str(f))
    src = laspy.read(f)
    W = decode_world(d, meta)
    S = np.stack([src.x, src.y, src.z], 1)[perm(d, meta)]
    steps = np.array([t["step"] for t in meta["tiles"]])
    assert np.abs(W - S).max() <= steps.max() + 1e-9
    assert meta["max_class_id"] == 31 and meta["source"]["point_format"] == 2


def test_extra_dim_label_source(tmp_path, rooms):
    P, L = rooms
    n = len(P)
    extra = {"pred_class": (L + 10).astype(np.uint8), "confidence": np.linspace(0, 1, n).astype(np.float32)}
    f = synth.write_las(tmp_path / "pred.las", P, np.zeros(n, np.uint8), extra=extra)
    d, meta = build(str(f))
    assert meta["label_field"] == "pred_class"
    assert "classification" in meta["label_fields"] and "confidence" not in meta["label_fields"]
    cls = np.fromfile(d / "class.bin", np.uint8)
    assert np.array_equal(cls, extra["pred_class"][perm(d, meta)])
    d2, meta2 = build(str(f), label_field="classification")
    assert meta2["label_field"] == "classification" and meta2["scene_id"] != meta["scene_id"]
    with pytest.raises(ValueError):
        build(str(f), label_field="confidence")
    with pytest.raises(ValueError):
        build(str(f), label_field="nope")


def test_decimation(las_file):
    n = laspy.open(las_file).header.point_count
    d, meta = build(las_file, max_points=n // 3)
    k = meta["decimation"]
    assert k == 4 if n % 3 else k == 3
    p = perm(d, meta)
    assert meta["points"] == len(range(0, n, k)) and np.all(p % k == 0)


def test_sidecar_classes(tmp_path, rooms):
    P, L = rooms
    f = synth.write_las(tmp_path / "s.las", P, L)
    side = {"version": 1, "model": "BIM", "field": "classification",
            "classes": [{"id": 2, "name": "floor", "color": "#e6194b"}, {"id": 3, "name": "ceiling", "color": "#46f0f0"}]}
    (tmp_path / "classes.json").write_text(json.dumps(side))
    d, meta = build(str(f))
    doc = layout.read_json(d / "classes.json")
    assert doc["model"] == "BIM"
    names = {c["id"]: c["name"] for c in doc["classes"]}
    assert names[2] == "floor" and names[3] == "ceiling" and names[1] == "Class 1" and names[4] == "Class 4"


def test_reuse_cache(las_file):
    d1, m1 = build(las_file)
    d2, m2 = build(las_file)
    assert d1 == d2 and m1["build_seconds"] == m2["build_seconds"]
