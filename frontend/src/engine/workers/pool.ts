// A small pool of kernel workers sharing the cloud's SharedArrayBuffers.

import type { CloudShared } from '../scene/cloud';
import type { Action, ApplyResult, Eligibility, Pred, UndoEntry } from './kernels/apply';

interface Pending { resolve: (v: any) => void; reject: (e: Error) => void }

export class WorkerPool {
  readonly size: number;
  private workers: Worker[] = [];
  private pending = new Map<number, Pending>();
  private nextId = 1;
  private rr = 0;

  constructor(size = Math.max(1, Math.min(6, (navigator.hardwareConcurrency || 4) - 2))) {
    this.size = size;
    for (let i = 0; i < size; i++) {
      const w = new Worker(new URL('./edit.worker.ts', import.meta.url), { type: 'module' });
      w.onmessage = (ev) => {
        const p = this.pending.get(ev.data.id);
        if (!p) return;
        this.pending.delete(ev.data.id);
        if (ev.data.ok) p.resolve(ev.data.result); else p.reject(new Error(ev.data.error));
      };
      w.onerror = (ev) => console.error('worker error', ev.message);
      this.workers.push(w);
    }
  }

  call<T = any>(worker: number, msg: Record<string, unknown>, transfer: Transferable[] = []): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.workers[worker % this.size].postMessage({ ...msg, id }, transfer);
    });
  }

  /** Run on the next worker in round-robin order. */
  any<T = any>(msg: Record<string, unknown>, transfer: Transferable[] = []): Promise<T> {
    return this.call<T>(this.rr++ % this.size, msg, transfer);
  }

  async init(cloud: CloudShared) {
    await Promise.all(this.workers.map((_, i) => this.call(i, { kind: 'init', cloud })));
  }

  /** Share a per-point feature array (over a SharedArrayBuffer) with every worker. */
  async setFeature(name: string, arr: Uint8Array) {
    await Promise.all(this.workers.map((_, i) => this.call(i, { kind: 'feature', name, arr })));
  }

  /** Split tiles over the workers (balanced by point count) and apply in parallel. */
  async apply(cloud: CloudShared, tiles: number[], pred: Pred, act: Action, elig: Eligibility, undo: boolean):
    Promise<ApplyResult & { undo: UndoEntry[] }> {
    const parts: number[][] = Array.from({ length: this.size }, () => []);
    const load = new Float64Array(this.size);
    const sorted = [...tiles].sort((a, b) => cloud.tiles.count[b] - cloud.tiles.count[a]);
    for (const t of sorted) {
      let k = 0;
      for (let j = 1; j < this.size; j++) if (load[j] < load[k]) k = j;
      parts[k].push(t);
      load[k] += cloud.tiles.count[t];
    }
    const results = await Promise.all(parts.map((p, i) => p.length
      ? this.call<ApplyResult & { undo: UndoEntry[] }>(i, { kind: 'apply', tiles: Int32Array.from(p), pred, act, elig, undo })
      : Promise.resolve({ matched: 0, changed: 0, changedTiles: [], undo: [] })));
    return {
      matched: results.reduce((s, r) => s + r.matched, 0),
      changed: results.reduce((s, r) => s + r.changed, 0),
      changedTiles: results.flatMap((r) => r.changedTiles),
      undo: results.flatMap((r) => r.undo),
    };
  }

  dispose() {
    for (const w of this.workers) w.terminate();
    this.workers = [];
    for (const p of this.pending.values()) p.reject(new Error('pool disposed'));
    this.pending.clear();
  }
}
