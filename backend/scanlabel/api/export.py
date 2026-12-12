"""Export preflight and export job."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ..cache import layout
from ..io import las_export
from .scenes import scene_path

router = APIRouter()


class ExportReq(BaseModel):
    path: str
    overwrite: bool = False
    upgrade: bool = False
    write_classes: bool = True


@router.get("/scenes/{sid}/export/preflight")
def preflight(sid: str, upgrade: bool = False):
    return las_export.preflight(scene_path(sid), upgrade)


@router.post("/scenes/{sid}/export")
def export(sid: str, req: ExportReq, request: Request):
    d = scene_path(sid)
    meta = layout.load_meta(d)
    try:
        las_export._check_dst(meta, req.path, req.overwrite)
    except las_export.ExportError as e:
        raise HTTPException(400, str(e))
    pre = las_export.preflight(d, req.upgrade)
    errors = [p for p in pre["problems"] if p["severity"] == "error"]
    if errors:
        raise HTTPException(409, "; ".join(p["message"] for p in errors))
    job = request.app.state.jobs.submit("export", {"scene_id": sid, **req.model_dump()}, key=sid)
    return {"job_id": job.id}
