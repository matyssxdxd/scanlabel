"""Command line: scanlabel serve | ingest | export."""
from __future__ import annotations

import argparse
import sys

from . import config


def _progress(stage, frac):
    print(f"\r{stage:<22} {frac * 100:5.1f}%", end="", file=sys.stderr, flush=True)
    if stage == "Done":
        print(file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="scanlabel", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="run the web app")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=config.DEFAULT_PORT)
    i = sub.add_parser("ingest", help="build the cache for a file")
    i.add_argument("path")
    i.add_argument("--label-field", default=None)
    i.add_argument("--max-points", type=int, default=config.DEFAULT_MAX_POINTS)
    e = sub.add_parser("export", help="write a scene to LAS")
    e.add_argument("scene_id")
    e.add_argument("out")
    e.add_argument("--overwrite", action="store_true")
    e.add_argument("--upgrade", action="store_true", help="write LAS 1.4 (class ids up to 255)")
    a = ap.parse_args(argv)

    if a.cmd == "serve":
        import uvicorn
        from .app import create_app, frontend_built
        if a.host not in ("127.0.0.1", "localhost", "::1"):
            print("warning: serving beyond localhost; SharedArrayBuffer needs localhost or HTTPS", file=sys.stderr)
        print(f"scanlabel {config.VERSION}: http://{a.host}:{a.port}/" +
              ("" if frontend_built() else "  (frontend not built: use the Vite dev server)"), file=sys.stderr)
        uvicorn.run(create_app(), host=a.host, port=a.port, log_level="warning")
    elif a.cmd == "ingest":
        from .cache import ingest
        sid, meta = ingest.build(a.path, a.label_field, a.max_points, _progress)
        print(f"scene {sid}: {meta['points']:,} points, {len(meta['tiles'])} tiles, label field "
              f"'{meta['label_field']}', built in {meta.get('build_seconds', 0)} s")
    elif a.cmd == "export":
        from .cache import layout
        from .io import las_export
        res = las_export.export(layout.scene_dir(a.scene_id), a.out, a.overwrite, a.upgrade, True, _progress)
        print(f"wrote {res['points']:,} points to {res['path']}")


if __name__ == "__main__":
    main()
