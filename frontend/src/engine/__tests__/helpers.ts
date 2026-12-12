// Build an in-memory CloudShared from raw points, tiled on a simple grid (for tests only).

import { computeTileStats, LEVELS, sab, STATS, type CloudShared, type TileTable } from '../scene/cloud';

export function rng(seed = 1) {
  let s = seed >>> 0 || 1;
  return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}

export function makeCloud(xyz: number[], cls: number[], tile = 2, step = 0.001): CloudShared {
  const n = cls.length;
  const keys = new Map<string, number[]>();
  for (let i = 0; i < n; i++) {
    const k = [0, 1, 2].map((a) => Math.floor(xyz[i * 3 + a] / tile)).join(',');
    if (!keys.has(k)) keys.set(k, []);
    keys.get(k)!.push(i);
  }
  const groups = [...keys.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1));
  const nt = groups.length;
  const T: TileTable = {
    nTiles: nt, start: new Uint32Array(nt), count: new Uint32Array(nt), origin: new Float64Array(nt * 3),
    step: new Float64Array(nt).fill(step), min: new Float64Array(nt * 3), max: new Float64Array(nt * 3),
    levelEnd: new Uint32Array(nt * LEVELS),
  };
  const c: CloudShared = {
    n, pos: new Uint16Array(sab(n * 6), 0, n * 3), cls: new Uint8Array(sab(n), 0, n), flags: new Uint8Array(sab(n), 0, n),
    stats: new Int32Array(sab(nt * STATS * 4), 0, nt * STATS), tiles: T,
  };
  let o = 0;
  groups.forEach(([k, idx], t) => {
    const g = k.split(',').map(Number);
    T.start[t] = o; T.count[t] = idx.length;
    const origin = g.map((v) => v * tile);
    T.origin.set(origin, t * 3);
    const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
    for (const i of idx) {
      for (let a = 0; a < 3; a++) {
        const q = Math.round((xyz[i * 3 + a] - origin[a]) / step);
        c.pos[o * 3 + a] = q;
        const v = origin[a] + q * step;
        mn[a] = Math.min(mn[a], v); mx[a] = Math.max(mx[a], v);
      }
      c.cls[o] = cls[i];
      o++;
    }
    T.min.set(mn, t * 3); T.max.set(mx, t * 3);
    for (let L = 0; L < LEVELS; L++) T.levelEnd[t * LEVELS + L] = Math.min(idx.length, Math.ceil(idx.length * (L + 1) / LEVELS));
  });
  for (let t = 0; t < nt; t++) computeTileStats(c, t);
  return c;
}

/** Decoded local position of cache point i (brute-force reference). */
export function posOf(c: CloudShared, i: number): number[] {
  let t = 0;
  while (t + 1 < c.tiles.nTiles && c.tiles.start[t + 1] <= i) t++;
  const s = c.tiles.step[t];
  return [0, 1, 2].map((a) => c.tiles.origin[t * 3 + a] + c.pos[i * 3 + a] * s);
}

export function allTiles(c: CloudShared) { return Array.from({ length: c.tiles.nTiles }, (_, i) => i); }

export function elig(over: Partial<import('../workers/kernels/apply').Eligibility> = {}) {
  return {
    classVisible: new Uint8Array(256).fill(1), locked: new Uint8Array(256), onlyClass: -1, includeHidden: false,
    clipMin: null, clipMax: null, ...over,
  };
}

/** A room-ish cloud: floor (class 1), ceiling (class 2), random clutter (class 3). */
export function roomCloud(n = 20000, seed = 3) {
  const r = rng(seed);
  const xyz: number[] = [], cls: number[] = [];
  for (let i = 0; i < n; i++) {
    const k = r();
    if (k < 0.4) { xyz.push(r() * 8, r() * 6, 0); cls.push(1); }
    else if (k < 0.8) { xyz.push(r() * 8, r() * 6, 2.8); cls.push(2); }
    else { xyz.push(r() * 8, r() * 6, r() * 2.8); cls.push(3); }
  }
  return { xyz, cls };
}
