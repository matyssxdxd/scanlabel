# scanlabel

Local web tool for labeling and cleaning indoor laser-scan point clouds. Open `.las/.laz/.e57/.ply`, paint or
select points, assign classes, hide or delete points, and export a `.las` with the `classification` field set.

## Run

```bash
cd ~/Work/scanlabel
uv sync                                   # once
(cd frontend && pnpm install && pnpm build)  # once, and after frontend changes
uv run scanlabel serve                    # http://127.0.0.1:8765
```

Open **http://127.0.0.1:8765** in Chrome (it must be `127.0.0.1`/`localhost`: the page needs cross-origin
isolation for SharedArrayBuffer). Hardware acceleration must be on.

Development with hot reload: run `uv run scanlabel serve` and, in `frontend/`, `pnpm dev` → http://127.0.0.1:5180
(5173 is taken by the robotdog frontend).

Other commands: `uv run scanlabel ingest FILE [--label-field F]`, `uv run scanlabel export SCENE_ID OUT.las`.

## How it works

- **Opening** a file builds a cache in `~/.cache/scanlabel/scenes/<id>/` (tiled, level-ordered, 16-bit positions).
  Labels and flags are loaded first, then a coarse overview, then full detail. The source file is never modified.
- **Edits autosave** to the cache (class + deleted/hidden flags). Reloading resumes where you left off; undo history
  lives in the tab only.
- **Export** rewrites the source LAS chunk by chunk, keeping header, VLRs, scale/offset, point format and extra
  dimensions, replacing `classification` and dropping deleted points, plus `<name>.classes.json`. E57/PLY sources
  become a new LAS. Class ids above 31 need LAS 1.4 (offered in the export dialog).
- **Classes** come from `<stem>.classes.json` / `classes.json` next to the source (same schema as
  `bim_bench/bim_truth/classes.json`), or are generated from the ids present.
- Files above 60M points open as a 1/k subsample (shown in the top bar); export then contains only those points.

## Tools

| Key | Tool |
|---|---|
| V | Navigate — left-drag orbit, Shift/middle-drag pan (grabbed point follows the cursor), wheel zoom to cursor (never slows below ~17 cm/notch), double-click pivot, arrow keys fly (Shift = faster) |
| B | Brush — paint the active class, select, unselect, hide or delete; `[` `]` radius; "only over class" |
| L / P / R | Lasso / polygon / rectangle select (optionally visible surface only) |
| G | Plane pick — fit a plane at the click and select its connected patch (or all coplanar) |
| C | Cluster pick — select everything connected within a gap (hide/lock the floor first) |

Right-drag orbits and Shift+right-drag pans in every tool. Shift adds to the selection, Ctrl removes.
Selection actions: `1…9,0` class hotkeys (assign selection, or pick the brush class), `A` assign active class,
`H` hide, `Shift+H` show hidden, `Del` delete, `I` isolate, `Ctrl+I` invert, `Ctrl+A` all, `Esc` clear,
`Ctrl+Z`/`Ctrl+Shift+Z` undo/redo. View: `F` frame, `E` eye-dome lighting, `M` colour mode, `X` clip box,
`PgUp/PgDn` move clip box. Press `?` in the app for the full list.

**Structure (RANSAC)** in the side panel detects floors, ceilings and walls as separate connected patches;
"Hide ceilings" removes them in one click so you can look into rooms. Each patch can be selected, labeled or hidden.

**Clean** in the side panel finds noise candidates; every filter *selects* (Shift adds, Ctrl removes) so you
review before pressing Del or assigning a noise class:
- *Analyse* (server job, ~5 s for 40M points) measures per-point density and connected-cluster size on a voxel
  grid (2.5 / 5 / 10 cm). Then: **Sparse ≤ N neighbours** (isolated specks, thin veils) and **Pieces < N points**
  (floating debris, ghost fragments), with live counts.
- **Intensity range** (e.g. zero-intensity mixed returns), **outside the clip box** (crop to the room), and
  **out** on a detected plane: points above a ceiling, below a floor or behind a wall, within its footprint.

Locked classes are never changed or selected by any tool. Hidden classes are not drawn and not editable.

## Performance

Measured on the Radeon 780M with the 8.3M-point scan: 75 fps while orbiting (frame p99 14.9 ms), GPU 6–7 ms per
frame zoomed in, ~1 ms CPU per frame. While moving, a point budget is tuned from GPU timer queries; when the view
stops, full detail is drawn over a few frames. Run `await scanlabel.bench()` in the browser console to measure.

## Tests

```bash
uv run pytest                  # backend: ingest, export round-trips, E57/PLY, structure, API
cd frontend && pnpm test       # kernels (brush, lasso, plane patch, cluster), undo/redo, autosave, LOD
```

`docs/FORMAT.md` is the contract between backend and frontend (cache layout + HTTP API).
