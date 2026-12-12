// The point cloud as held in the browser: per-point arrays over SharedArrayBuffers (shared with the
// workers) plus the immutable tile table. Positions are decoded on the fly: local = origin + pos * step.

import type { SceneMeta } from '../../api/client';

export const DELETED = 1;
export const HIDDEN = 2;
export const SELECTED = 4;
export const PERSISTED_FLAGS = DELETED | HIDDEN;

/** Per-tile statistics layout (Int32 per entry). */
export const STATS = 260;
export const ST_HIDDEN = 256;   // alive points with HIDDEN set
export const ST_DELETED = 257;
export const ST_SELECTED = 258; // alive, selected
export const LEVELS = 6;        // level_end entries per tile

export interface TileTable {
  nTiles: number;
  start: Uint32Array;
  count: Uint32Array;
  origin: Float64Array;   // 3 per tile
  step: Float64Array;
  min: Float64Array;      // 3 per tile (tight bbox, local)
  max: Float64Array;
  levelEnd: Uint32Array;  // LEVELS per tile
}

/** Everything a worker needs; all fields are structured-cloneable (SABs are shared, not copied). */
export interface CloudShared {
  n: number;
  pos: Uint16Array;
  cls: Uint8Array;
  flags: Uint8Array;
  stats: Int32Array;      // STATS per tile
  tiles: TileTable;
  /** Optional per-point byte features (noise density / cluster size codes, intensity), set later. */
  feat?: Record<string, Uint8Array>;
}

export function sab(bytes: number): SharedArrayBuffer {
  return new SharedArrayBuffer(Math.max(bytes, 4));
}

export function buildTileTable(meta: SceneMeta): TileTable {
  const nt = meta.tiles.length;
  const t: TileTable = {
    nTiles: nt,
    start: new Uint32Array(nt), count: new Uint32Array(nt),
    origin: new Float64Array(nt * 3), step: new Float64Array(nt),
    min: new Float64Array(nt * 3), max: new Float64Array(nt * 3),
    levelEnd: new Uint32Array(nt * LEVELS),
  };
  meta.tiles.forEach((m, i) => {
    t.start[i] = m.start; t.count[i] = m.count; t.step[i] = m.step;
    t.origin.set(m.origin, i * 3); t.min.set(m.min, i * 3); t.max.set(m.max, i * 3);
    for (let k = 0; k < LEVELS; k++) t.levelEnd[i * LEVELS + k] = m.level_end[Math.min(k, m.level_end.length - 1)] ?? m.count;
    t.levelEnd[i * LEVELS + LEVELS - 1] = m.count;
  });
  return t;
}

export function allocCloud(meta: SceneMeta): CloudShared {
  const n = meta.points;
  const tiles = buildTileTable(meta);
  return {
    n,
    pos: new Uint16Array(sab(n * 6), 0, n * 3),
    cls: new Uint8Array(sab(n), 0, n),
    flags: new Uint8Array(sab(n), 0, n),
    stats: new Int32Array(sab(tiles.nTiles * STATS * 4), 0, tiles.nTiles * STATS),
    tiles,
  };
}

/** Recompute the statistics block of one tile from the per-point arrays. */
export function computeTileStats(c: CloudShared, t: number) {
  const s = c.stats;
  const o = t * STATS;
  s.fill(0, o, o + STATS);
  const a = c.tiles.start[t], b = a + c.tiles.count[t];
  const cls = c.cls, fl = c.flags;
  for (let i = a; i < b; i++) {
    const f = fl[i];
    if (f & DELETED) { s[o + ST_DELETED]++; continue; }
    if (f & SELECTED) s[o + ST_SELECTED]++;
    if (f & HIDDEN) s[o + ST_HIDDEN]++;
    else s[o + cls[i]]++;
  }
}

/** Local position of point i of tile t into out[0..2]. */
export function pointPos(c: CloudShared, t: number, i: number, out: Float64Array | number[]) {
  const tt = c.tiles, s = tt.step[t];
  out[0] = tt.origin[t * 3] + c.pos[i * 3] * s;
  out[1] = tt.origin[t * 3 + 1] + c.pos[i * 3 + 1] * s;
  out[2] = tt.origin[t * 3 + 2] + c.pos[i * 3 + 2] * s;
}

/** Tile containing cache index i (binary search over tile starts). */
export function tileOf(c: CloudShared, i: number): number {
  const st = c.tiles.start;
  let lo = 0, hi = c.tiles.nTiles - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (st[mid] <= i) lo = mid; else hi = mid - 1;
  }
  return lo;
}
