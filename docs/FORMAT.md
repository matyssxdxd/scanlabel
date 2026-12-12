# scanlabel — cache format and HTTP API (contract between backend and frontend)

All binary data is little-endian. A **scene** is one ingested source file. Every per-point file is
indexed by the **cache index** `i ∈ [0, N)`, which is the shared index space of server and browser.

## Cache directory

`$SCANLABEL_CACHE` (default `~/.cache/scanlabel`) `/scenes/<scene_id>/`

`scene_id` = first 16 hex chars of `sha1(f"{abspath}|{size}|{int(mtime)}|{label_field}|{max_points}|{FORMAT}")`.

| File | Type | Mutable | Notes |
|---|---|---|---|
| `pos.bin` | `uint16[N][3]` | no | quantized position inside its tile |
| `intensity.bin` | `uint8[N]` | no | intensity scaled by 2nd–98th percentile to 0..255 (128 if absent) |
| `rgb.bin` | `uint8[N][3]` | no | only if `has_rgb` (16-bit sources shifted >> 8 when max > 255) |
| `class.bin` | `uint8[N]` | **yes** | current labels |
| `class_orig.bin` | `uint8[N]` | no | labels as ingested |
| `flags.bin` | `uint8[N]` | **yes** | bit0 `DELETED`, bit1 `HIDDEN`. Bits 2–7 are client-only and must be written as 0. |
| `perm.bin` | `uint32[N]` | no | source point index of cache point i (server only, never served) |
| `overview.bin` | see below | no | coarse prefix of every tile, for a first image |
| `meta.json` | JSON | no | below |
| `classes.json` | JSON | **yes** | class list document (below) |
| `state.json` | JSON | yes | `{"revision": int}` bumped on every edit |

### Tiles

Points are grouped into tiles (adaptive octree leaves, ≤ ~100k points, edge ≤ 8 m). Tile `t` owns the
contiguous range `[start, start + count)`. Within a tile, points are in **level order**: level 0 has one
point per 0.4 m voxel (relative to the tile origin), level 1 one more per 0.2 m voxel, then 0.1, 0.05,
0.025, and the last level holds all remaining points; within a level the order is random.
`level_end[k]` is the cumulative count (relative to `start`) at the end of level k, so `level_end[-1] == count`.

Position decode (local metres, relative to `meta.center`):

```
local = tile.origin + pos * tile.step        # pos is uint16[3]; step is one scalar for all axes
world = meta.center + local
```

### overview.bin

`overview_level = L` (in meta). For each tile in order, its first `n_t = level_end[L]` points (a prefix of the
tile). File layout, with `M = Σ n_t`:

```
[ pos uint16[M][3] ][ intensity uint8[M] ][ rgb uint8[M][3]  — only if has_rgb ]
```

Overview point j of tile t is the same point as cache index `t.start + j`, so class/flags come from
`class.bin`/`flags.bin`. Overview offset of tile t = Σ n over earlier tiles. `L` is the deepest level with M ≤ 2,000,000.

### meta.json

```jsonc
{
  "format": 1,
  "scene_id": "…",
  "source": {
    "path": "/abs/path.las", "format": "las|laz|e57|ply", "size": 123, "mtime": 1730000000.0,
    "point_count": 985258,            // points in the source file
    "las_version": "1.2", "point_format": 2,   // null for non-LAS
    "scale": [0.001,0.001,0.001], "offset": [x,y,z],  // integer grid used (E57/PLY: 0.001, offset = floor(min))
    "extra_dims": ["pred_class", …], "scans": 1      // E57 scan count
  },
  "points": 985258,                   // N in the cache
  "decimation": 1,                    // every k-th source point was kept (1 = all)
  "center": [x,y,z],                  // world coordinates (float64)
  "bbox_min": [x,y,z], "bbox_max": [x,y,z],   // local
  "has_rgb": false,
  "has_intensity": true,
  "label_field": "classification",
  "label_fields": ["classification", "pred_class"],   // selectable integer fields
  "max_class_id": 31,                 // 31 for LAS point formats < 6 (and new LAS from E57/PLY), else 255
  "levels": [0.4, 0.2, 0.1, 0.05, 0.025],
  "overview_level": 2, "overview_points": 812345,
  "tiles": [
    {"start": 0, "count": 81234, "origin": [x,y,z], "step": 0.001,
     "min": [x,y,z], "max": [x,y,z],          // tight local bbox
     "level_end": [12, 60, 240, 1100, 4000, 81234],
     "classes": [[id, count], …]}              // histogram at ingest
  ],
  "class_counts": [[id, count], …],
  "build_seconds": 3.2
}
```

### classes.json (also the export sidecar `<stem>.classes.json`)

Same schema as `~/Work/bim_bench/bim_truth/classes.json`; unknown top-level keys are preserved.

```json
{"version": 1, "field": "classification",
 "classes": [{"id": 0, "name": "ignored", "color": "#808080"}, …]}
```

Optional per-class `"hotkey"` (string) may be added by the UI. Ids are unique, `0 ≤ id ≤ max_class_id`.
Without a sidecar next to the source, the server generates one entry per id present (`"Class <id>"`, palette colour).
Sidecar lookup order: `<stem>.classes.json`, `<stem>_classes.json`, then `classes.json` in the same directory.

## HTTP API (FastAPI, `127.0.0.1:8765`; Vite dev server proxies `/api`)

Every response carries `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`,
`Cross-Origin-Resource-Policy: same-origin`. In production the server also serves `frontend/dist` at `/`.

| Method & path | Body / query | Response |
|---|---|---|
| `GET /api/health` | | `{"ok": true, "version": "0.1.0"}` |
| `GET /api/fs` | `?dir=/abs/dir` (default: `$SCANLABEL_ROOT` or home) | `{"dir", "parent", "entries": [{"name","path","type":"dir"\|"file","size","format"}]}` — files filtered to .las/.laz/.e57/.ply, dirs first, hidden dirs skipped |
| `GET /api/scenes` | | `[{"scene_id","path","points","format","mtime"}]` (cached scenes) |
| `POST /api/scenes` | `{"path", "label_field": null, "max_points": 60000000}` | `{"scene_id", "job_id": str\|null, "ready": bool}` — reuses the cache if built |
| `GET /api/jobs/{job_id}` | | `{"id","kind","state":"queued"\|"running"\|"done"\|"error","stage","progress":0..1,"error":str\|null,"result":any}` |
| `GET /api/scenes/{id}/meta` | | meta.json + `"revision"` |
| `GET /api/scenes/{id}/classes` | | classes.json |
| `PUT /api/scenes/{id}/classes` | classes.json | the stored document (400 on invalid ids/colours) |
| `GET /api/scenes/{id}/data/{name}` | name ∈ pos.bin, intensity.bin, rgb.bin, class.bin, flags.bin, overview.bin, class_orig.bin; `Range` supported | `application/octet-stream`, `Cache-Control: no-store` |
| `POST /api/scenes/{id}/edits` | binary, see below | `{"revision": int}` |
| `POST /api/scenes/{id}/algo/structure` | `{"voxel": 0.08}` | `{"job_id"}` → result below |
| `GET /api/scenes/{id}/export/preflight` | `?upgrade=false` | `{"points_total","points_kept","points_deleted","class_counts":[[id,n]],"max_class_id","problems":[{"code","message","ids"}],"default_path","can_upgrade","source_changed": bool}` |
| `POST /api/scenes/{id}/export` | `{"path", "overwrite": false, "upgrade": false, "write_classes": true}` | `{"job_id"}` → result `{"path","points","classes_path"}`; 409 if problems |
| `POST /api/scenes/{id}/algo/noise` | `{"voxel": 0.05}` | `{"job_id"}` → result: `voxel, points, voxels, revision, density_scale, cluster_scale, hist_density[256], hist_cluster[256]`; writes `noise_density.bin` / `noise_cluster.bin` (uint8 per point, served via `/data`) |
| `GET /api/scenes/{id}/algo/noise`, `GET …/algo/structure` | | last result (404 if never run) |
| `DELETE /api/scenes/{id}` | | `{"ok": true}` |

Errors: JSON `{"detail": "message"}` with 4xx/5xx.

### Edit frames (`POST /edits`, `Content-Type: application/octet-stream`)

Concatenation of records: `u8 attr` (0 = class, 1 = flags), `u8[3] pad`, `u32 start`, `u32 count`,
then `count` bytes, padded with zeros to a multiple of 4. Each record overwrites
`attr_file[start:start+count]`. Server masks flags with `0x03`. Revision is incremented once per request.

### Structure result

```jsonc
{"planes": [{
  "id": 0, "kind": "floor|ceiling|wall|plane",
  "normal": [nx,ny,nz], "d": -1.23,          // n·p + d = 0 in local coords; for floors n_z>0, ceilings n_z<0
  "thickness": 0.04,                          // members: |n·p + d| <= thickness
  "area": 23.4, "count": 120000,              // estimated over the full cloud
  "center": [x,y,z], "bbox_min": [..], "bbox_max": [..],
  "mask": {"origin": [x,y,z], "u": [..], "v": [..], "cell": 0.1, "w": 120, "h": 80,
           "bits": "<base64 of uint8[h*w], row-major, 1 = inside>"}
}]}
```

A point p is a member of plane P when `|n·p + d| ≤ thickness` and its mask cell
`(floor(u·(p−origin)/cell), floor(v·(p−origin)/cell))` is inside `[0,w)×[0,h)` and set.

### Noise features

`noise_density.bin[i] = round(log2(1 + c) * density_scale)` where c = alive points in the 3×3×3 voxel block around
point i's voxel; `noise_cluster.bin[i] = round(log2(s) * cluster_scale)` where s = points in i's 26-connected
component of occupied voxels. Both are 0 for points deleted when the analysis ran.
