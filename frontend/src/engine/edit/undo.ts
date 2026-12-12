// Undo/redo as per-tile byte snapshots. Applying an operation's record swaps the stored bytes with the
// current ones, so the same record serves for undo and redo.

import { computeTileStats, type CloudShared } from '../scene/cloud';
import type { UndoEntry } from '../workers/kernels/apply';

export interface Op { label: string; entries: UndoEntry[]; bytes: number }

export function opBytes(entries: UndoEntry[]) {
  let n = 0;
  for (const e of entries) n += (e.cls?.byteLength ?? 0) + (e.flags?.byteLength ?? 0);
  return n;
}

/** Swap the record's bytes with the cloud's; returns the tiles touched. */
export function swapOp(c: CloudShared, op: Op): number[] {
  const tiles: number[] = [];
  for (const e of op.entries) {
    const a = c.tiles.start[e.tile], b = a + c.tiles.count[e.tile];
    if (e.cls) { const cur = c.cls.slice(a, b); c.cls.set(e.cls, a); e.cls = cur; }
    if (e.flags) { const cur = c.flags.slice(a, b); c.flags.set(e.flags, a); e.flags = cur; }
    computeTileStats(c, e.tile);
    tiles.push(e.tile);
  }
  return tiles;
}

export class UndoStack {
  private done: Op[] = [];
  private undone: Op[] = [];
  private bytes = 0;
  constructor(public capBytes = 384 * 1024 * 1024) {}

  push(label: string, entries: UndoEntry[]) {
    if (!entries.length) return;
    const op = { label, entries, bytes: opBytes(entries) };
    this.done.push(op);
    this.bytes += op.bytes;
    for (const r of this.undone) this.bytes -= r.bytes;
    this.undone = [];
    while (this.bytes > this.capBytes && this.done.length > 1) this.bytes -= this.done.shift()!.bytes;
  }

  undo(c: CloudShared): { label: string; tiles: number[] } | null {
    const op = this.done.pop();
    if (!op) return null;
    const tiles = swapOp(c, op);
    this.undone.push(op);
    return { label: op.label, tiles };
  }

  redo(c: CloudShared): { label: string; tiles: number[] } | null {
    const op = this.undone.pop();
    if (!op) return null;
    const tiles = swapOp(c, op);
    this.done.push(op);
    return { label: op.label, tiles };
  }

  clear() { this.done = []; this.undone = []; this.bytes = 0; }
  get canUndo() { return this.done.length > 0; }
  get canRedo() { return this.undone.length > 0; }
  get nextUndo() { return this.done.at(-1)?.label ?? null; }
  get nextRedo() { return this.undone.at(-1)?.label ?? null; }
  get usedBytes() { return this.bytes; }
}
