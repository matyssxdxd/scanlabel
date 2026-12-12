"""Background jobs: one at a time, in a single niced worker process (or a thread, for tests).

Workers report progress by writing a small JSON file that GET /api/jobs/{id} reads, so no shared-memory
manager process is needed."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import threading
import time
import traceback
import uuid
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from . import config


def _init_worker():
    try:
        os.nice(10)
    except OSError:
        pass


class _Progress:
    def __init__(self, path: str):
        self.path, self.last = path, 0.0

    def __call__(self, stage: str, frac: float):
        now = time.time()
        if stage != "Done" and now - self.last < 0.25:
            return
        self.last = now
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"stage": stage, "progress": round(float(frac), 4)}, f)
        os.replace(tmp, self.path)


def run_job(kind: str, kwargs: dict, progress_path: str):
    """Entry point inside the worker (module-level so it pickles)."""
    progress = _Progress(progress_path)
    if kind == "ingest":
        from .cache import ingest
        sid, meta = ingest.build(kwargs["path"], kwargs.get("label_field"), kwargs["max_points"], progress)
        return {"scene_id": sid, "points": meta["points"]}
    if kind == "structure":
        from .algo import structure
        from .cache import layout
        d = layout.scene_dir(kwargs["scene_id"])
        res = structure.run(d, kwargs.get("voxel", 0.08), progress)
        layout.write_json(d / "structure.json", res)
        return res
    if kind == "noise":
        from .algo import noise
        from .cache import layout
        d = layout.scene_dir(kwargs["scene_id"])
        res = noise.run(d, kwargs.get("voxel", 0.05), progress)
        layout.write_json(d / "noise.json", res)
        return res
    if kind == "export":
        from .cache import layout
        from .io import las_export
        d = layout.scene_dir(kwargs["scene_id"])
        return las_export.export(d, kwargs["path"], kwargs.get("overwrite", False), kwargs.get("upgrade", False),
                                 kwargs.get("write_classes", True), progress)
    raise ValueError(f"unknown job kind {kind}")


class Job:
    def __init__(self, kind: str, key: str | None, future: Future, progress_path: Path):
        self.id = uuid.uuid4().hex[:12]
        self.kind, self.key, self.future, self.progress_path = kind, key, future, progress_path

    def status(self) -> dict:
        f = self.future
        st = {"stage": "Queued", "progress": 0.0}
        try:
            st = json.loads(self.progress_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        out = {"id": self.id, "kind": self.kind, "state": "queued", "stage": st["stage"], "progress": st["progress"],
               "error": None, "result": None}
        if f.done():
            exc = f.exception()
            if exc is not None:
                out.update(state="error", error=str(exc) or type(exc).__name__)
            else:
                out.update(state="done", stage="Done", progress=1.0, result=f.result())
        elif f.running() or st["progress"] > 0:
            out["state"] = "running"
        return out

    @property
    def active(self) -> bool:
        return not self.future.done()


class JobManager:
    def __init__(self, mode: str | None = None):
        mode = mode or config.job_mode()
        if mode == "thread":
            self.pool = ThreadPoolExecutor(max_workers=1)
        else:
            self.pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"),
                                            initializer=_init_worker)
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.dir = config.jobs_root()
        self.dir.mkdir(parents=True, exist_ok=True)

    def submit(self, kind: str, kwargs: dict, key: str | None = None) -> Job:
        with self.lock:
            if key:
                for j in self.jobs.values():
                    if j.key == key and j.kind == kind and j.active:
                        return j
            ppath = self.dir / f"{uuid.uuid4().hex}.json"
            fut = self.pool.submit(_safe, kind, kwargs, str(ppath))
            job = Job(kind, key, fut, ppath)
            self.jobs[job.id] = job
            return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def active_for(self, key: str) -> bool:
        return any(j.key == key and j.active for j in self.jobs.values())

    def shutdown(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def _safe(kind, kwargs, progress_path):
    try:
        return run_job(kind, kwargs, progress_path)
    except Exception as e:  # keep the message, drop unpicklable exception types
        msg = str(e) or type(e).__name__
        if not isinstance(e, (ValueError, FileNotFoundError, PermissionError)):
            traceback.print_exc()
        raise RuntimeError(msg) from None
