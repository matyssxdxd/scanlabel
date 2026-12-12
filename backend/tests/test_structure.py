import base64

import numpy as np

import synth
from helpers import decode_world
from scanlabel.algo import structure
from scanlabel.cache import ingest, layout


def members(plane, X):
    """Membership rule of docs/FORMAT.md over local coordinates X."""
    n = np.asarray(plane["normal"])
    near = np.abs(X @ n + plane["d"]) <= plane["thickness"]
    m = plane["mask"]
    rel = X - np.asarray(m["origin"])
    i = np.floor(rel @ np.asarray(m["u"]) / m["cell"]).astype(int)
    j = np.floor(rel @ np.asarray(m["v"]) / m["cell"]).astype(int)
    bits = np.frombuffer(base64.b64decode(m["bits"]), np.uint8).reshape(m["h"], m["w"])
    inside = (i >= 0) & (j >= 0) & (i < m["w"]) & (j < m["h"])
    ok = np.zeros(len(X), bool)
    ok[inside] = bits[j[inside], i[inside]] > 0
    return near & ok


def test_two_rooms(tmp_path, rooms):
    P, L = rooms
    f = synth.write_las(tmp_path / "r.las", P + np.array([474980.0, 313667.0, 8.0]), L)
    sid, meta = ingest.build(str(f))
    d = layout.scene_dir(sid)
    res = structure.run(d)
    planes = res["planes"]
    kinds = [p["kind"] for p in planes]
    assert kinds.count("ceiling") == 2 and kinds.count("floor") >= 1 and kinds.count("wall") >= 6
    W = decode_world(d, meta)
    X = W - np.asarray(meta["center"])
    cls = np.fromfile(d / "class.bin", np.uint8)
    xw = W[:, 0] - 474980.0
    in_a, in_b = xw < synth.ROOM_A[1], xw > synth.ROOM_B[0]
    ceil_a = (cls == synth.CEILING) & in_a
    ceil_b = (cls == synth.CEILING) & in_b
    got = [members(p, X) for p in planes if p["kind"] == "ceiling"]
    # each detected ceiling covers one room's ceiling and nothing of the other room
    cover = sorted([(m[ceil_a].mean(), m[ceil_b].mean()) for m in got], reverse=True)
    assert cover[0][0] > 0.97 and cover[0][1] == 0
    assert cover[1][1] > 0.97 and cover[1][0] == 0
    zc = W[:, 2] - 8.0
    for m in got:   # only ceiling points, plus the top few cm of the walls meeting it
        other = m & (cls != synth.CEILING)
        assert np.all(cls[other] == synth.WALL) and np.all(np.abs(zc[other] - synth.HEIGHT) < 0.06)
    floors = np.zeros(len(X), bool)
    for p in planes:
        if p["kind"] == "floor":
            floors |= members(p, X)
    assert floors[cls == synth.FLOOR].mean() > 0.95
    assert (cls[floors] == synth.FLOOR).mean() > 0.97
    assert all(p["area"] >= 0.5 and p["count"] > 0 for p in planes)
