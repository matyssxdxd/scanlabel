// Typed client for the backend HTTP API (see docs/FORMAT.md).

export interface TileMeta {
  start: number;
  count: number;
  origin: [number, number, number];
  step: number;
  min: [number, number, number];
  max: [number, number, number];
  level_end: number[];
  classes: [number, number][];
}

export interface SceneMeta {
  format: number;
  scene_id: string;
  source: {
    path: string; format: string; size: number; mtime: number; point_count: number;
    las_version: string | null; point_format: number | null;
    scale: number[]; offset: number[]; extra_dims: string[]; scans: number;
  };
  points: number;
  decimation: number;
  center: [number, number, number];
  bbox_min: [number, number, number];
  bbox_max: [number, number, number];
  has_rgb: boolean;
  has_intensity: boolean;
  label_field: string;
  label_fields: string[];
  max_class_id: number;
  levels: number[];
  overview_level: number;
  overview_points: number;
  tiles: TileMeta[];
  class_counts: [number, number][];
  revision: number;
}

export interface ClassDef { id: number; name: string; color: string; hotkey?: string }
export interface ClassesDoc { version?: number; field?: string; classes: ClassDef[]; [k: string]: unknown }

export interface Job<R = unknown> {
  id: string; kind: string; state: 'queued' | 'running' | 'done' | 'error';
  stage: string; progress: number; error: string | null; result: R | null;
}

export interface FsEntry { name: string; path: string; type: 'dir' | 'file'; size: number; format: string | null }
export interface FsListing { dir: string; parent: string | null; entries: FsEntry[] }

export interface PlaneMask { origin: number[]; u: number[]; v: number[]; cell: number; w: number; h: number; bits: string }
export interface DetectedPlane {
  id: number; kind: 'floor' | 'ceiling' | 'wall' | 'plane';
  normal: [number, number, number]; d: number; thickness: number;
  area: number; count: number; center: number[]; bbox_min: number[]; bbox_max: number[];
  mask: PlaneMask;
}

export interface NoiseResult {
  voxel: number; points: number; voxels: number; revision: number;
  density_scale: number; cluster_scale: number; hist_density: number[]; hist_cluster: number[];
}

export interface Preflight {
  points_total: number; points_kept: number; points_deleted: number;
  class_counts: [number, number][]; max_class_id: number;
  problems: { code: string; message: string; ids?: number[]; severity?: 'error' | 'warning' }[];
  default_path: string; can_upgrade: boolean; source_changed: boolean;
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try { const j = await res.json(); if (j?.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch { /* ignore */ }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

const post = (url: string, body: unknown) =>
  fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

export const api = {
  health: () => fetch('/api/health').then((r) => json<{ ok: boolean; version: string }>(r)),
  fs: (dir?: string) => fetch('/api/fs' + (dir ? `?dir=${encodeURIComponent(dir)}` : '')).then((r) => json<FsListing>(r)),
  scenes: () => fetch('/api/scenes').then((r) => json<{ scene_id: string; path: string; points: number; format: string; mtime: number }[]>(r)),
  openScene: (path: string, label_field: string | null = null, max_points?: number) =>
    post('/api/scenes', { path, label_field, ...(max_points ? { max_points } : {}) })
      .then((r) => json<{ scene_id: string; job_id: string | null; ready: boolean }>(r)),
  job: <R = unknown>(id: string) => fetch(`/api/jobs/${id}`).then((r) => json<Job<R>>(r)),
  meta: (id: string) => fetch(`/api/scenes/${id}/meta`).then((r) => json<SceneMeta>(r)),
  classes: (id: string) => fetch(`/api/scenes/${id}/classes`).then((r) => json<ClassesDoc>(r)),
  putClasses: (id: string, doc: ClassesDoc) =>
    fetch(`/api/scenes/${id}/classes`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(doc) })
      .then((r) => json<ClassesDoc>(r)),
  dataUrl: (id: string, name: string) => `/api/scenes/${id}/data/${name}`,
  edits: (id: string, body: ArrayBuffer) =>
    fetch(`/api/scenes/${id}/edits`, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body })
      .then((r) => json<{ revision: number }>(r)),
  structure: (id: string, voxel = 0.08) => post(`/api/scenes/${id}/algo/structure`, { voxel }).then((r) => json<{ job_id: string }>(r)),
  lastStructure: (id: string) => fetch(`/api/scenes/${id}/algo/structure`).then((r) => (r.ok ? r.json() as Promise<{ planes: DetectedPlane[] }> : null)),
  noise: (id: string, voxel = 0.05) => post(`/api/scenes/${id}/algo/noise`, { voxel }).then((r) => json<{ job_id: string }>(r)),
  lastNoise: (id: string) => fetch(`/api/scenes/${id}/algo/noise`).then((r) => (r.ok ? r.json() as Promise<NoiseResult> : null)),
  preflight: (id: string, upgrade = false) =>
    fetch(`/api/scenes/${id}/export/preflight?upgrade=${upgrade}`).then((r) => json<Preflight>(r)),
  exportScene: (id: string, body: { path: string; overwrite: boolean; upgrade: boolean; write_classes: boolean }) =>
    post(`/api/scenes/${id}/export`, body).then((r) => json<{ job_id: string }>(r)),
  reset: (id: string, body: { hidden: boolean; deleted: boolean; labels: boolean }) =>
    post(`/api/scenes/${id}/reset`, body).then((r) => json<{ shown: number; restored: number; relabeled: number; revision: number }>(r)),
  deleteScene: (id: string) => fetch(`/api/scenes/${id}`, { method: 'DELETE' }).then((r) => json<{ ok: boolean }>(r)),
};

/** Poll a job until it finishes; calls onProgress on every update. */
export async function waitJob<R>(id: string, onProgress?: (j: Job<R>) => void, intervalMs = 300): Promise<R> {
  for (;;) {
    const j = await api.job<R>(id);
    onProgress?.(j);
    if (j.state === 'done') return j.result as R;
    if (j.state === 'error') throw new Error(j.error || 'job failed');
    await new Promise((r) => setTimeout(r, intervalMs));
  }
}

/** Fetch a byte range of a data file into `dst` (a view, possibly over a SharedArrayBuffer). */
export async function fetchInto(url: string, dst: Uint8Array, byteStart: number, onBytes?: (n: number) => void, signal?: AbortSignal) {
  const len = dst.byteLength;
  if (len === 0) return;
  const res = await fetch(url, { headers: { Range: `bytes=${byteStart}-${byteStart + len - 1}` }, signal });
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  if (res.status === 200 && byteStart !== 0) throw new Error(`${url}: server ignored Range`);
  const reader = res.body!.getReader();
  let o = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    const n = Math.min(value.byteLength, len - o);
    dst.set(n === value.byteLength ? value : value.subarray(0, n), o);
    o += n;
    onBytes?.(n);
    if (o >= len) { reader.cancel().catch(() => {}); break; }
  }
  if (o < len) throw new Error(`${url}: short read ${o}/${len}`);
}
