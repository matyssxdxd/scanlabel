"""FastAPI application (docs/FORMAT.md, HTTP API)."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

from . import config
from .api import algo, export, files, scenes
from .jobs import JobManager

ISOLATION = [
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-embedder-policy", b"require-corp"),
    (b"cross-origin-resource-policy", b"same-origin"),
]


class IsolationHeaders:
    """Pure ASGI middleware: cross-origin isolation headers on every response, without re-streaming bodies."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_with_headers(msg):
            if msg["type"] == "http.response.start":
                msg = {**msg, "headers": list(msg.get("headers", [])) + ISOLATION}
            await send(msg)

        await self.app(scope, receive, send_with_headers)


def create_app(jobs: JobManager | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        yield
        app.state.jobs.shutdown()

    app = FastAPI(title="scanlabel", version=config.VERSION, lifespan=lifespan)
    app.state.jobs = jobs or JobManager()
    config.scenes_root().mkdir(parents=True, exist_ok=True)

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": config.VERSION}

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        j = app.state.jobs.get(job_id)
        if j is None:
            return JSONResponse({"detail": "no such job"}, status_code=404)
        return j.status()

    for r in (files.router, scenes.router, algo.router, export.router):
        app.include_router(r, prefix="/api")

    dist = config.frontend_dist()
    if dist.is_dir():
        index = dist / "index.html"

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                return JSONResponse({"detail": "not found"}, status_code=404)
            f = (dist / path).resolve()
            if path and f.is_file() and dist.resolve() in f.parents:
                return FileResponse(f)
            return FileResponse(index, headers={"Cache-Control": "no-cache"})

    app.add_middleware(IsolationHeaders)
    return app


def frontend_built() -> bool:
    return (Path(config.frontend_dist()) / "index.html").is_file()
