/// <reference lib="webworker" />
// Kernel worker: holds views over the shared point arrays and runs kernels on request.

import type { CloudShared } from '../scene/cloud';
import { applyTiles, type UndoMap } from './kernels/apply';
import { fitPlane, gatherNear, planePatch } from './kernels/plane';
import { clusterSelect } from './kernels/cluster';

let cloud: CloudShared | null = null;

self.onmessage = (ev: MessageEvent) => {
  const m = ev.data;
  try {
    if (m.kind === 'init') { cloud = m.cloud; (self as any).postMessage({ id: m.id, ok: true }); return; }
    if (!cloud) throw new Error('worker not initialised');
    if (m.kind === 'feature') {
      cloud.feat = { ...(cloud.feat ?? {}), [m.name]: m.arr };
      (self as any).postMessage({ id: m.id, ok: true });
      return;
    }
    const c = cloud;
    switch (m.kind) {
      case 'apply': {
        const undo: UndoMap | undefined = m.undo ? new Map() : undefined;
        const r = applyTiles(c, m.tiles, m.pred, m.act, m.elig, undo);
        const entries = undo ? [...undo.values()] : [];
        const transfer: Transferable[] = [];
        for (const e of entries) { if (e.cls) transfer.push(e.cls.buffer); if (e.flags) transfer.push(e.flags.buffer); }
        (self as any).postMessage({ id: m.id, ok: true, result: { ...r, undo: entries } }, transfer);
        return;
      }
      case 'planeFit': {
        const pts = gatherNear(c, m.p, m.r, m.elig);
        const plane = fitPlane(pts, m.thr);
        (self as any).postMessage({ id: m.id, ok: true, result: { plane, sample: pts.length / 3 } });
        return;
      }
      case 'planePatch': {
        const r = planePatch(c, m.plane, m.thr, m.seed, m.elig, m.connected, m.cell);
        (self as any).postMessage({ id: m.id, ok: true, result: r }, r ? [r.mask.bits.buffer] : []);
        return;
      }
      case 'cluster': {
        const r = clusterSelect(c, m.seed, m.voxel, m.elig, m.origin, m.maxVoxels, m.mode);
        (self as any).postMessage({ id: m.id, ok: true, result: r });
        return;
      }
      default:
        throw new Error('unknown kind ' + m.kind);
    }
  } catch (err) {
    (self as any).postMessage({ id: m.id, ok: false, error: String((err as Error)?.stack || err) });
  }
};
