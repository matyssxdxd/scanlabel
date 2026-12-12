"""POST /api/scenes/{id}/algo/structure: floor/ceiling/wall detection job."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ..cache import layout
from .scenes import scene_path

router = APIRouter()


class StructureReq(BaseModel):
    voxel: float = 0.08


@router.post("/scenes/{sid}/algo/structure")
def structure(sid: str, req: StructureReq, request: Request):
    scene_path(sid)
    if not 0.01 <= req.voxel <= 1.0:
        raise HTTPException(400, "voxel must be between 0.01 and 1 m")
    job = request.app.state.jobs.submit("structure", {"scene_id": sid, "voxel": req.voxel})
    return {"job_id": job.id}


@router.get("/scenes/{sid}/algo/structure")
def last_structure(sid: str):
    f = scene_path(sid) / "structure.json"
    if not f.is_file():
        raise HTTPException(404, "structure detection has not been run")
    return layout.read_json(f)


class NoiseReq(BaseModel):
    voxel: float = 0.05


@router.post("/scenes/{sid}/algo/noise")
def noise(sid: str, req: NoiseReq, request: Request):
    """Per-point density and cluster-size features for the Clean panel (docs/FORMAT.md)."""
    scene_path(sid)
    if not 0.005 <= req.voxel <= 1.0:
        raise HTTPException(400, "voxel must be between 0.005 and 1 m")
    job = request.app.state.jobs.submit("noise", {"scene_id": sid, "voxel": req.voxel})
    return {"job_id": job.id}


@router.get("/scenes/{sid}/algo/noise")
def last_noise(sid: str):
    f = scene_path(sid) / "noise.json"
    if not f.is_file():
        raise HTTPException(404, "noise analysis has not been run")
    return layout.read_json(f)
