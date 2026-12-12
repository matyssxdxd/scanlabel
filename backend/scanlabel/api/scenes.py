"""Scenes: open (ingest), metadata, class lists, binary data, edits, delete."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..cache import layout, store
from ..config import DEFAULT_MAX_POINTS, scenes_root
from ..io import classes_json
from ..io.sources import source_format

router = APIRouter()


class OpenScene(BaseModel):
    path: str
    label_field: str | None = None
    max_points: int = DEFAULT_MAX_POINTS


def scene_path(sid: str) -> Path:
    try:
        d = layout.scene_dir(sid)
    except ValueError:
        raise HTTPException(404, "no such scene")
    if not layout.is_built(d):
        raise HTTPException(404, "no such scene")
    return d


@router.get("/scenes")
def list_scenes():
    out = []
    root = scenes_root()
    if root.is_dir():
        for d in root.iterdir():
            if d.is_dir() and layout.is_built(d):
                try:
                    m = layout.load_meta(d)
                except (OSError, ValueError):
                    continue
                out.append({"scene_id": m["scene_id"], "path": m["source"]["path"], "points": m["points"],
                            "format": m["source"]["format"], "mtime": os.path.getmtime(d / "state.json")
                            if (d / "state.json").exists() else m["source"]["mtime"],
                            "label_field": m["label_field"]})
    out.sort(key=lambda s: -s["mtime"])
    return out


@router.post("/scenes")
def open_scene(req: OpenScene, request: Request):
    p = Path(req.path).expanduser()
    if not p.is_absolute():
        raise HTTPException(400, "path must be absolute")
    if not p.is_file():
        raise HTTPException(404, f"{p} does not exist")
    try:
        source_format(p)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if req.max_points < 1:
        raise HTTPException(400, "max_points must be positive")
    sid = layout.scene_id(str(p), req.label_field, req.max_points)
    if layout.is_built(layout.scene_dir(sid)):
        return {"scene_id": sid, "job_id": None, "ready": True}
    job = request.app.state.jobs.submit("ingest", {"path": str(p.absolute()), "label_field": req.label_field,
                                                    "max_points": req.max_points}, key=sid)
    return {"scene_id": sid, "job_id": job.id, "ready": False}


@router.get("/scenes/{sid}/meta")
def get_meta(sid: str):
    d = scene_path(sid)
    m = layout.load_meta(d)
    m["revision"] = layout.revision(d)
    return m


@router.get("/scenes/{sid}/classes")
def get_classes(sid: str):
    return layout.read_json(scene_path(sid) / "classes.json")


@router.put("/scenes/{sid}/classes")
async def put_classes(sid: str, request: Request):
    d = scene_path(sid)
    try:
        doc = await request.json()
    except ValueError:
        raise HTTPException(400, "body must be JSON")
    meta = layout.load_meta(d)
    current = layout.read_json(d / "classes.json")
    # ids above the point format's limit are refused unless they were already there (e.g. from a sidecar)
    allowed = {c["id"] for c in current.get("classes", [])}
    try:
        classes_json.validate(doc, 255)
        bad = [c["id"] for c in doc["classes"] if c["id"] > meta["max_class_id"] and c["id"] not in allowed]
        if bad:
            raise ValueError(f"class ids {bad} exceed {meta['max_class_id']}, the maximum for this file")
    except ValueError as e:
        raise HTTPException(400, str(e))
    with store.lock_for(d):
        layout.write_json(d / "classes.json", doc)
    return doc


@router.get("/scenes/{sid}/data/{name}")
def get_data(sid: str, name: str):
    if name not in layout.SERVED:
        raise HTTPException(404, "unknown data file")
    f = scene_path(sid) / name
    if not f.is_file():
        raise HTTPException(404, f"{name} is not part of this scene")
    return FileResponse(f, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


@router.post("/scenes/{sid}/edits")
async def post_edits(sid: str, request: Request):
    d = scene_path(sid)
    body = await request.body()
    try:
        rev = store.apply_edits(d, body)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"revision": rev}


class ResetReq(BaseModel):
    hidden: bool = True
    deleted: bool = True
    labels: bool = False


@router.post("/scenes/{sid}/reset")
def reset_scene(sid: str, req: ResetReq):
    """Undo cached edits wholesale: show hidden points, restore deleted points, revert labels to the file's."""
    return store.reset(scene_path(sid), req.hidden, req.deleted, req.labels)


@router.delete("/scenes/{sid}")
def delete_scene(sid: str, request: Request):
    d = scene_path(sid)
    if request.app.state.jobs.active_for(sid):
        raise HTTPException(409, "a job is running on this scene")
    shutil.rmtree(d)
    return {"ok": True}
