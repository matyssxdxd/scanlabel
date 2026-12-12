// Loads a scene: meta, labels and flags, the overview (for a first image), then the full pages.

import { api, fetchInto, type SceneMeta } from '../../api/client';
import { allocCloud, computeTileStats, LEVELS, type CloudShared } from './cloud';
import type { Renderer } from '../gl/renderer';

export interface LoadCallbacks {
  onMeta?: (meta: SceneMeta, cloud: CloudShared) => void;
  onOverview?: () => void;
  onPage?: (page: number, loaded: number, total: number) => void;
  onProgress?: (stage: string, frac: number) => void;
  pageOrder?: (pages: number[]) => number[];
}

export async function loadScene(sceneId: string, r: Renderer, cb: LoadCallbacks, signal: AbortSignal) {
  cb.onProgress?.('Reading scene', 0);
  const meta = await api.meta(sceneId);
  const cloud = allocCloud(meta);
  const n = meta.points;
  const url = (name: string) => api.dataUrl(sceneId, name);

  // labels and flags first: small, and needed for every draw
  let bytes = 0;
  const totalBytes = n * (2 + 6 + 1 + (meta.has_rgb ? 3 : 0));
  const prog = (stage: string) => (k: number) => { bytes += k; cb.onProgress?.(stage, Math.min(1, bytes / totalBytes)); };
  await Promise.all([
    fetchInto(url('class.bin'), cloud.cls, 0, prog('Loading labels'), signal),
    fetchInto(url('flags.bin'), cloud.flags, 0, prog('Loading labels'), signal),
  ]);
  for (let t = 0; t < cloud.tiles.nTiles; t++) computeTileStats(cloud, t);
  r.setup(cloud, meta.has_rgb);
  cb.onMeta?.(meta, cloud);

  // overview: prefix of every tile, one request
  const M = meta.overview_points;
  if (M > 0) {
    const ovBytes = M * (6 + 1 + (meta.has_rgb ? 3 : 0));
    const buf = new Uint8Array(ovBytes);
    await fetchInto(url('overview.bin'), buf, 0, undefined, signal);
    const counts = new Uint32Array(cloud.tiles.nTiles);
    const L = Math.min(meta.overview_level, LEVELS - 1);
    for (let t = 0; t < cloud.tiles.nTiles; t++) counts[t] = cloud.tiles.levelEnd[t * LEVELS + L];
    const pos = new Uint16Array(buf.buffer, 0, M * 3);
    const int = new Uint8Array(buf.buffer, M * 6, M);
    const rgb = meta.has_rgb ? new Uint8Array(buf.buffer, M * 7, M * 3) : null;
    r.setOverview(cloud, counts, pos, int, rgb);
    cb.onOverview?.();
  }

  // full pages, two at a time, in the requested order (nearest first)
  let order = r.pages.map((_, i) => i);
  if (cb.pageOrder) order = cb.pageOrder(order);
  let loaded = 0;
  const queue = [...order];
  const worker = async () => {
    while (queue.length) {
      if (signal.aborted) return;
      const p = queue.shift()!;
      const page = r.pages[p];
      const posView = new Uint8Array(cloud.pos.buffer, page.start * 6, page.count * 6);
      const int = new Uint8Array(page.count);
      const rgb = meta.has_rgb ? new Uint8Array(page.count * 3) : null;
      await Promise.all([
        fetchInto(url('pos.bin'), posView, page.start * 6, prog('Loading points'), signal),
        fetchInto(url('intensity.bin'), int, page.start, prog('Loading points'), signal),
        rgb ? fetchInto(url('rgb.bin'), rgb, page.start * 3, prog('Loading points'), signal) : Promise.resolve(),
      ]);
      if (signal.aborted) return;
      r.uploadPage(p, new Uint16Array(cloud.pos.buffer, page.start * 6, page.count * 3), int, rgb, cloud);
      loaded++;
      cb.onPage?.(p, loaded, r.pages.length);
    }
  };
  await Promise.all([worker(), worker()]);
  if (!signal.aborted) {
    r.dropOverview();
    cb.onProgress?.('Ready', 1);
  }
  return { meta, cloud };
}
