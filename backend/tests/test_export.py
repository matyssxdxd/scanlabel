import hashlib
import json
import os

import laspy
import numpy as np
import pytest

import synth
from helpers import DELETED, decode_world, perm, set_class, set_flags
from scanlabel.cache import ingest, layout
from scanlabel.io import las_export


def build(path, **kw):
    sid, meta = ingest.build(str(path), **kw)
    return layout.scene_dir(sid), meta


def point_bytes(path):
    with laspy.open(path) as r:
        h = r.header
        n, size, off = h.point_count, h.point_format.size, h.offset_to_point_data
    with open(path, "rb") as f:
        f.seek(off)
        return f.read(n * size)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def rich_las(tmp_path, rooms, name="rich.las", **kw):
    P, L = rooms
    n = len(P)
    extra = {"pred_class": (L % 7).astype(np.uint8), "confidence": np.linspace(0, 1, n).astype(np.float32)}
    syn = (np.arange(n) % 5 == 0)
    return synth.write_las(tmp_path / name, P + np.array([474980.0, 313667.0, 8.0]), L, extra=extra,
                           synthetic_bits=syn, **kw)


def test_noedit_export_is_identical(tmp_path, rooms, monkeypatch):
    monkeypatch.setenv("SCANLABEL_CHUNK", "9000")
    src = rich_las(tmp_path, rooms)
    before = sha(src)
    d, meta = build(src)
    out = tmp_path / "out.las"
    res = las_export.export(d, str(out))
    assert res["points"] == meta["points"]
    assert point_bytes(out) == point_bytes(src)
    a, b = laspy.open(src).header, laspy.open(out).header
    assert (a.version, a.point_format.id, a.point_count) == (b.version, b.point_format.id, b.point_count)
    assert np.array_equal(a.scales, b.scales) and np.array_equal(a.offsets, b.offsets)
    assert np.allclose(a.mins, b.mins) and np.allclose(a.maxs, b.maxs)
    assert [type(v).__name__ for v in a.vlrs] == [type(v).__name__ for v in b.vlrs]
    assert list(a.point_format.extra_dimension_names) == list(b.point_format.extra_dimension_names) == ["pred_class", "confidence"]
    assert sha(src) == before
    side = json.loads((tmp_path / "out.classes.json").read_text())
    assert side["field"] == "classification" and {c["id"] for c in side["classes"]} == {1, 2, 3, 4}


def test_edits_change_only_classification(tmp_path, rooms, monkeypatch):
    monkeypatch.setenv("SCANLABEL_CHUNK", "1000")
    src = rich_las(tmp_path, rooms)
    d, meta = build(src)
    n = meta["points"]
    p = perm(d, meta)
    rng = np.random.default_rng(3)
    deleted_src = np.zeros(n, bool)
    deleted_src[2000:3000] = True                     # one whole source chunk deleted
    deleted_src[rng.choice(n, 5000, replace=False)] = True
    inv = np.empty(n, np.int64)
    inv[p] = np.arange(n)
    set_flags(d, meta, inv[deleted_src], DELETED)
    relabel_src = rng.choice(n, 8000, replace=False)
    set_class(d, meta, inv[relabel_src], 9)
    out = tmp_path / "edited.las"
    res = las_export.export(d, str(out))
    s, o = laspy.read(src), laspy.read(out)
    keep = ~deleted_src
    assert res["points"] == len(o.points) == n - deleted_src.sum()
    want = np.asarray(s.classification).copy()
    want[relabel_src] = 9
    assert np.array_equal(np.asarray(o.classification), want[keep])
    for name in s.point_format.dimension_names:
        if name != "classification":
            assert np.array_equal(np.asarray(o[name]), np.asarray(s[name])[keep]), name
    assert np.array_equal(np.asarray(o.synthetic), np.asarray(s.synthetic)[keep])


def test_overflow_and_upgrade(tmp_path, rooms):
    src = rich_las(tmp_path, rooms, point_format=2)
    d, meta = build(src)
    assert meta["max_class_id"] == 31
    set_class(d, meta, np.arange(100), 32)
    pre = las_export.preflight(d)
    codes = {p["code"] for p in pre["problems"]}
    assert "class_overflow" in codes and pre["can_upgrade"]
    with pytest.raises(las_export.ExportError):
        las_export.export(d, str(tmp_path / "x.las"))
    assert not (tmp_path / "x.las").exists() and not (tmp_path / "x.las.part").exists()
    assert "class_overflow" not in {p["code"] for p in las_export.preflight(d, upgrade=True)["problems"]}
    out = tmp_path / "up.las"
    las_export.export(d, str(out), upgrade=True)
    s, o = laspy.read(src), laspy.read(out)
    assert o.header.version.minor == 4 and o.point_format.id == 7
    assert np.array_equal(o.X, s.X) and np.array_equal(o.Y, s.Y) and np.array_equal(o.Z, s.Z)
    assert np.array_equal(o.red, s.red) and np.array_equal(o.intensity, s.intensity)
    assert np.array_equal(o.pred_class, s.pred_class) and np.allclose(o.confidence, s.confidence)
    assert np.array_equal(np.asarray(o.synthetic), np.asarray(s.synthetic))
    p = perm(d, meta)
    want = np.asarray(s.classification).copy()
    want[p[:100]] = 32
    assert np.array_equal(np.asarray(o.classification), want)


def test_refusals(tmp_path, rooms):
    src = rich_las(tmp_path, rooms)
    d, meta = build(src)
    with pytest.raises(las_export.ExportError):
        las_export.export(d, str(src))
    with pytest.raises(las_export.ExportError):
        las_export.export(d, str(tmp_path / "sub" / ".." / "rich.las"))
    out = tmp_path / "o.las"
    las_export.export(d, str(out))
    with pytest.raises(las_export.ExportError):
        las_export.export(d, str(out))
    las_export.export(d, str(out), overwrite=True)
    with pytest.raises(las_export.ExportError):
        las_export.export(d, str(tmp_path / "o.txt"))
    os.utime(src, (1, 1))
    assert las_export.preflight(d)["source_changed"]
    with pytest.raises(las_export.ExportError):
        las_export.export(d, str(tmp_path / "o2.las"))


def test_all_deleted(tmp_path, rooms):
    src = rich_las(tmp_path, rooms)
    d, meta = build(src)
    set_flags(d, meta, slice(None), DELETED)
    assert "no_points" in {p["code"] for p in las_export.preflight(d)["problems"]}


def test_decimated_export(tmp_path, rooms):
    src = rich_las(tmp_path, rooms)
    n = laspy.open(src).header.point_count
    d, meta = build(src, max_points=n // 2)
    out = tmp_path / "dec.las"
    las_export.export(d, str(out))
    o, s = laspy.read(out), laspy.read(src)
    k = meta["decimation"]
    assert len(o.points) == meta["points"]
    assert np.array_equal(o.X, s.X[::k])


def test_e57_three_stations(tmp_path, rooms):
    P, L = rooms
    P = P + np.array([100.0, 200.0, 5.0])
    I = (np.arange(len(P)) % 200).astype(np.float64)
    f = tmp_path / "rooms.e57"
    st, poses = synth.write_e57(f, P, I, stations=3)
    d, meta = build(f)
    assert meta["source"]["format"] == "e57" and meta["source"]["scans"] == 3
    assert meta["points"] == len(P) and meta["max_class_id"] == 31
    # cache index -> source index -> world truth (the file stores scans in order, each in its own frame)
    order = np.concatenate([np.flatnonzero(st == i) for i in range(3)])
    truth = P[order]
    W = decode_world(d, meta)
    p = perm(d, meta)
    assert np.abs(W - truth[p]).max() < 1e-3
    station = np.fromfile(d / "station.bin", np.uint16)
    assert np.array_equal(station, st[order][p])
    set_class(d, meta, np.arange(meta["points"]), 4)
    set_flags(d, meta, np.arange(10), DELETED)
    out = tmp_path / "e57.las"
    las_export.export(d, str(out))
    o = laspy.read(out)
    assert len(o.points) == len(P) - 10 and o.point_format.id == 1
    keep = np.ones(len(P), bool)
    keep[p[:10]] = False
    X = np.stack([o.x, o.y, o.z], 1)
    assert np.abs(X - truth[keep]).max() < 1e-3
    assert np.array_equal(np.asarray(o.point_source_id), st[order][keep])
    assert np.all(np.asarray(o.classification) == 4)
    assert np.array_equal(np.asarray(o.intensity), np.clip(I[order][keep] * 257, 0, 65535).astype(np.uint16))


@pytest.mark.parametrize("binary,big", [(True, False), (True, True), (False, False)])
def test_ply(tmp_path, rooms, binary, big):
    P, L = rooms
    if not binary:
        P, L = P[:20000], L[:20000]
    f = synth.write_ply(tmp_path / "r.ply", P + 50, L, binary=binary, big_endian=big)
    d, meta = build(f)
    assert meta["label_field"] == "label" and meta["has_rgb"] and meta["points"] == len(P)
    W = decode_world(d, meta)
    p = perm(d, meta)
    assert np.abs(W - (P + 50)[p]).max() < 1e-3
    assert np.array_equal(np.fromfile(d / "class.bin", np.uint8), L[p])
    out = tmp_path / "ply.las"
    las_export.export(d, str(out))
    o = laspy.read(out)
    assert o.point_format.id == 3 and np.array_equal(np.asarray(o.classification), L)
    assert np.all(np.asarray(o.red) == 10 * 257)


def test_laz_roundtrip(tmp_path, rooms):
    P, L = rooms
    las = synth.write_las(tmp_path / "a.las", P, L)
    laz = tmp_path / "a.laz"
    laspy.read(las).write(laz)
    d, meta = build(laz)
    assert meta["source"]["format"] == "laz" and meta["points"] == len(P)
    set_class(d, meta, np.arange(50), 6)
    out = tmp_path / "out.laz"
    las_export.export(d, str(out))
    with laspy.open(out) as r:
        assert r.header.are_points_compressed
    o, s = laspy.read(out), laspy.read(las)
    want = np.asarray(s.classification).copy()
    want[perm(d, meta)[:50]] = 6
    assert np.array_equal(o.X, s.X) and np.array_equal(np.asarray(o.classification), want)
