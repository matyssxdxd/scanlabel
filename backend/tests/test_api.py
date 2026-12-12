import time

import laspy
import numpy as np
import pytest
from fastapi.testclient import TestClient

from helpers import frames
from scanlabel.app import create_app
from scanlabel.jobs import JobManager


@pytest.fixture
def client():
    with TestClient(create_app(JobManager("thread"))) as c:
        yield c


def wait(c, job_id, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        j = c.get(f"/api/jobs/{job_id}").json()
        if j["state"] in ("done", "error"):
            return j
        time.sleep(0.05)
    raise TimeoutError(job_id)


def open_scene(c, path, **kw):
    r = c.post("/api/scenes", json={"path": path, **kw})
    assert r.status_code == 200, r.text
    body = r.json()
    if not body["ready"]:
        j = wait(c, body["job_id"])
        assert j["state"] == "done", j
        assert j["result"]["scene_id"] == body["scene_id"]
    return body["scene_id"]


def test_flow(client, las_file, tmp_path):
    c = client
    assert c.get("/api/health").json()["ok"]
    r = c.get("/api/health")
    assert r.headers["cross-origin-opener-policy"] == "same-origin"
    assert r.headers["cross-origin-embedder-policy"] == "require-corp"
    fs = c.get("/api/fs", params={"dir": str(tmp_path)}).json()
    assert any(e["name"] == "rooms.las" and e["format"] == "las" for e in fs["entries"])
    sid = open_scene(c, las_file)
    again = c.post("/api/scenes", json={"path": las_file}).json()
    assert again == {"scene_id": sid, "job_id": None, "ready": True}
    assert [s["scene_id"] for s in c.get("/api/scenes").json()] == [sid]
    meta = c.get(f"/api/scenes/{sid}/meta").json()
    n = meta["points"]
    assert meta["revision"] == 0
    # data with and without Range
    full = c.get(f"/api/scenes/{sid}/data/class.bin")
    assert full.status_code == 200 and len(full.content) == n and full.headers["cache-control"] == "no-store"
    part = c.get(f"/api/scenes/{sid}/data/pos.bin", headers={"Range": "bytes=6-17"})
    assert part.status_code == 206 and len(part.content) == 12
    assert part.headers["cross-origin-resource-policy"] == "same-origin"
    assert c.get(f"/api/scenes/{sid}/data/perm.bin").status_code == 404
    assert c.get(f"/api/scenes/{sid}/data/rgb.bin").status_code == 200
    # edits: relabel the first 10 points, delete the next 5 (flag bits beyond 0x03 are dropped)
    body = frames((0, 0, [7] * 10), (1, 10, [0xFD] * 5))
    r = c.post(f"/api/scenes/{sid}/edits", content=body, headers={"Content-Type": "application/octet-stream"})
    assert r.json() == {"revision": 1}
    cls = np.frombuffer(c.get(f"/api/scenes/{sid}/data/class.bin").content, np.uint8)
    fl = np.frombuffer(c.get(f"/api/scenes/{sid}/data/flags.bin").content, np.uint8)
    assert np.all(cls[:10] == 7) and np.all(fl[10:15] == 1) and fl.sum() == 5
    assert c.post(f"/api/scenes/{sid}/edits", content=frames((0, n - 2, [1, 1, 1]))).status_code == 400
    assert c.post(f"/api/scenes/{sid}/edits", content=b"\x00\x00").status_code == 400
    # classes
    doc = c.get(f"/api/scenes/{sid}/classes").json()
    doc["classes"].append({"id": 7, "name": "human", "color": "#ff0000"})
    assert c.put(f"/api/scenes/{sid}/classes", json=doc).status_code == 200
    bad = {"classes": [{"id": 40, "name": "x", "color": "#000000"}]}
    assert c.put(f"/api/scenes/{sid}/classes", json=bad).status_code == 400
    assert c.put(f"/api/scenes/{sid}/classes", json={"classes": [{"id": 1, "color": "red"}]}).status_code == 400
    # export
    pre = c.get(f"/api/scenes/{sid}/export/preflight").json()
    assert pre["points_deleted"] == 5 and pre["points_kept"] == n - 5 and not pre["problems"]
    out = str(tmp_path / "api_out.las")
    r = c.post(f"/api/scenes/{sid}/export", json={"path": out})
    j = wait(c, r.json()["job_id"])
    assert j["state"] == "done", j
    assert laspy.open(out).header.point_count == n - 5
    assert c.post(f"/api/scenes/{sid}/export", json={"path": out}).status_code == 400
    assert c.post(f"/api/scenes/{sid}/export", json={"path": las_file}).status_code == 400
    # structure
    r = c.post(f"/api/scenes/{sid}/algo/structure", json={})
    j = wait(c, r.json()["job_id"])
    assert j["state"] == "done" and len(j["result"]["planes"]) > 4
    assert c.get(f"/api/scenes/{sid}/algo/structure").json()["planes"] == j["result"]["planes"]
    # delete
    assert c.delete(f"/api/scenes/{sid}").json() == {"ok": True}
    assert c.get(f"/api/scenes/{sid}/meta").status_code == 404


def test_errors(client, tmp_path):
    c = client
    assert c.post("/api/scenes", json={"path": str(tmp_path / "missing.las")}).status_code == 404
    (tmp_path / "a.txt").write_text("x")
    assert c.post("/api/scenes", json={"path": str(tmp_path / "a.txt")}).status_code == 400
    bad = tmp_path / "bad.las"
    bad.write_bytes(b"not a las file at all")
    sid = c.post("/api/scenes", json={"path": str(bad)}).json()
    j = wait(c, sid["job_id"])
    assert j["state"] == "error" and j["error"]
    assert c.get("/api/scenes/zzz/meta").status_code == 404
    assert c.get("/api/jobs/nope").status_code == 404


def test_process_worker(las_file):
    """The real (spawned, niced) worker process can run an ingest job."""
    with TestClient(create_app(JobManager("process"))) as c:
        sid = open_scene(c, las_file)
        assert c.get(f"/api/scenes/{sid}/meta").json()["points"] > 0


def test_serves_frontend(tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app</html>")
    (dist / "assets" / "a.js").write_text("console.log(1)")
    monkeypatch.setenv("SCANLABEL_FRONTEND", str(dist))
    with TestClient(create_app(JobManager("thread"))) as c:
        r = c.get("/")
        assert r.text == "<html>app</html>" and r.headers["cross-origin-embedder-policy"] == "require-corp"
        assert c.get("/assets/a.js").text == "console.log(1)"
        assert c.get("/scene/123").text == "<html>app</html>"          # SPA fallback
        assert c.get("/api/nope").status_code == 404
        assert c.get("/../../etc/passwd").text == "<html>app</html>"
        assert c.get("/api/health").json()["ok"]
