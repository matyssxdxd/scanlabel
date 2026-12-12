// The one editing kernel: for every eligible point of the given tiles that matches a predicate, apply an
// action. Runs on the main thread (brush) and in workers (large selections); tiles given to different
// callers never overlap, so writes to the shared arrays do not race.

import { computeTileStats, DELETED, HIDDEN, SELECTED, STATS, ST_SELECTED, type CloudShared } from '../../scene/cloud';

export type Pred =
  | { t: 'all' }
  | { t: 'selected' }
  | { t: 'unselected' }
  | { t: 'class'; id: number }
  | { t: 'sphere'; c: number[]; r: number }
  | { t: 'capsule'; a: number[]; b: number[]; r: number }
  | { t: 'polygon'; m: Float64Array; w: number; h: number; poly: Float64Array; depth?: DepthTest }
  | { t: 'plane'; n: number[]; d: number; thr: number; mask?: Mask | null }
  | { t: 'feature'; name: string; min: number; max: number }          // per-point byte feature in [min, max]
  | { t: 'box'; min: number[]; max: number[]; outside: boolean }
  | { t: 'beyond'; n: number[]; d: number; side: number; margin: number; mask?: Mask | null }; // side*(n·p+d) > margin

export interface DepthTest {
  map: Float32Array;     // view-space distance of the visible surface per pixel (Infinity = empty)
  w: number; h: number;
  view: Float64Array;    // local -> view matrix (for the point's own depth)
  rel: number;           // relative tolerance
  abs: number;           // absolute tolerance (m)
}

export interface Mask { origin: number[]; u: number[]; v: number[]; cell: number; w: number; h: number; bits: Uint8Array }

export type Action =
  | { a: 'select'; mode: 'add' | 'remove' | 'toggle' }
  | { a: 'class'; id: number }
  | { a: 'flag'; bit: number; on: boolean };

export interface Eligibility {
  classVisible: Uint8Array;   // 256 entries, 1 = class shown
  locked: Uint8Array;         // 256 entries, 1 = class locked (untouchable)
  onlyClass: number;          // -1 = any
  includeHidden: boolean;     // HIDDEN points are eligible (for unhide)
  clipMin: number[] | null;   // axis-aligned clip box (local), null = off
  clipMax: number[] | null;
}

export interface UndoEntry { tile: number; cls?: Uint8Array; flags?: Uint8Array }
export type UndoMap = Map<number, UndoEntry>;

export interface ApplyResult { matched: number; changed: number; changedTiles: number[] }

export function pointInPolygon(x: number, y: number, poly: Float64Array): boolean {
  let inside = false;
  const n = poly.length >> 1;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = poly[i * 2], yi = poly[i * 2 + 1], xj = poly[j * 2], yj = poly[j * 2 + 1];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/** Bounding box of a predicate in local coordinates, or null when unbounded. */
export function predBounds(p: Pred): { min: number[]; max: number[] } | null {
  if (p.t === 'sphere') return { min: p.c.map((v) => v - p.r), max: p.c.map((v) => v + p.r) };
  if (p.t === 'capsule')
    return { min: p.a.map((v, k) => Math.min(v, p.b[k]) - p.r), max: p.a.map((v, k) => Math.max(v, p.b[k]) + p.r) };
  return null;
}

/** Can tile t contain a matching point? Cheap test on the tile's bounding box. */
export function tileMayMatch(c: CloudShared, t: number, p: Pred, e: Eligibility): boolean {
  const T = c.tiles;
  if (T.count[t] === 0) return false;
  const mn = [T.min[t * 3], T.min[t * 3 + 1], T.min[t * 3 + 2]];
  const mx = [T.max[t * 3], T.max[t * 3 + 1], T.max[t * 3 + 2]];
  if (e.clipMin && e.clipMax) {
    for (let k = 0; k < 3; k++) if (mx[k] < e.clipMin[k] || mn[k] > e.clipMax[k]) return false;
  }
  const b = predBounds(p);
  if (b) for (let k = 0; k < 3; k++) if (mx[k] < b.min[k] || mn[k] > b.max[k]) return false;
  if (p.t === 'box') {
    let inside = true, overlap = true;
    for (let k = 0; k < 3; k++) {
      if (mn[k] < p.min[k] || mx[k] > p.max[k]) inside = false;
      if (mx[k] < p.min[k] || mn[k] > p.max[k]) overlap = false;
    }
    if (p.outside ? inside : !overlap) return false;
  }
  if (p.t === 'beyond') {
    let hi = -Infinity;
    for (let k = 0; k < 8; k++) {
      const x = k & 1 ? mx[0] : mn[0], y = k & 2 ? mx[1] : mn[1], z = k & 4 ? mx[2] : mn[2];
      hi = Math.max(hi, p.side * (p.n[0] * x + p.n[1] * y + p.n[2] * z + p.d));
    }
    if (hi <= p.margin) return false;
  }
  if (p.t === 'feature' && !c.feat?.[p.name]) return false;
  if (p.t === 'plane') {
    // signed distance range of the box corners to the plane
    let lo = p.d, hi = p.d;
    for (let k = 0; k < 3; k++) {
      const a = p.n[k] * mn[k], bb = p.n[k] * mx[k];
      lo += Math.min(a, bb); hi += Math.max(a, bb);
    }
    if (lo > p.thr || hi < -p.thr) return false;
  }
  return true;
}

function makeMatcher(p: Pred, c: CloudShared): (x: number, y: number, z: number, i: number, flags: number) => boolean {
  switch (p.t) {
    case 'all': return () => true;
    case 'selected': return (_x, _y, _z, _i, f) => (f & SELECTED) !== 0;
    case 'unselected': return (_x, _y, _z, _i, f) => (f & SELECTED) === 0;
    case 'class': return () => true; // handled through the class check in the loop
    case 'sphere': {
      const [cx, cy, cz] = p.c, r2 = p.r * p.r;
      return (x, y, z) => { const dx = x - cx, dy = y - cy, dz = z - cz; return dx * dx + dy * dy + dz * dz <= r2; };
    }
    case 'capsule': {
      const [ax, ay, az] = p.a;
      const bx = p.b[0] - ax, by = p.b[1] - ay, bz = p.b[2] - az;
      const bb = bx * bx + by * by + bz * bz, r2 = p.r * p.r;
      return (x, y, z) => {
        const px = x - ax, py = y - ay, pz = z - az;
        let s = bb > 0 ? (px * bx + py * by + pz * bz) / bb : 0;
        s = s < 0 ? 0 : s > 1 ? 1 : s;
        const dx = px - s * bx, dy = py - s * by, dz = pz - s * bz;
        return dx * dx + dy * dy + dz * dz <= r2;
      };
    }
    case 'polygon': {
      const m = p.m, poly = p.poly, W = p.w, H = p.h;
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (let k = 0; k < poly.length; k += 2) {
        x0 = Math.min(x0, poly[k]); x1 = Math.max(x1, poly[k]);
        y0 = Math.min(y0, poly[k + 1]); y1 = Math.max(y1, poly[k + 1]);
      }
      const dt = p.depth;
      return (x, y, z) => {
        const w = m[3] * x + m[7] * y + m[11] * z + m[15];
        if (w <= 1e-6) return false;
        const sx = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * W;
        const sy = (0.5 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5) * H;
        if (sx < x0 || sx > x1 || sy < y0 || sy > y1) return false;
        if (!pointInPolygon(sx, sy, poly)) return false;
        if (dt) {
          const v = dt.view;
          const dz = -(v[2] * x + v[6] * y + v[10] * z + v[14]);
          const px = Math.floor(sx * dt.w / W), py = Math.floor(sy * dt.h / H);
          let best = Infinity;
          for (let oy = -1; oy <= 1; oy++) {
            const yy = py + oy;
            if (yy < 0 || yy >= dt.h) continue;
            for (let ox = -1; ox <= 1; ox++) {
              const xx = px + ox;
              if (xx < 0 || xx >= dt.w) continue;
              const d = dt.map[yy * dt.w + xx];
              if (d < best) best = d;
            }
          }
          if (best === Infinity) return false;
          if (dz > best * (1 + dt.rel) + dt.abs) return false;
        }
        return true;
      };
    }
    case 'feature': {
      const f = c.feat![p.name], lo = p.min, hi = p.max;
      return (_x, _y, _z, i) => { const v = f[i]; return v >= lo && v <= hi; };
    }
    case 'box': {
      const [ax, ay, az] = p.min, [bx, by, bz] = p.max, out = p.outside;
      return (x, y, z) => (x >= ax && y >= ay && z >= az && x <= bx && y <= by && z <= bz) !== out;
    }
    case 'beyond': {
      const [nx, ny, nz] = p.n, d = p.d, side = p.side, margin = p.margin, mk = p.mask;
      if (!mk) return (x, y, z) => side * (nx * x + ny * y + nz * z + d) > margin;
      const [ox, oy, oz] = mk.origin, [ux, uy, uz] = mk.u, [vx, vy, vz] = mk.v;
      const inv = 1 / mk.cell, W = mk.w, H = mk.h, bits = mk.bits;
      // the footprint: the point's projection onto the plane falls inside the patch (grown by one cell)
      return (x, y, z) => {
        if (side * (nx * x + ny * y + nz * z + d) <= margin) return false;
        const qx = x - ox, qy = y - oy, qz = z - oz;
        const cu = Math.floor((ux * qx + uy * qy + uz * qz) * inv);
        const cv = Math.floor((vx * qx + vy * qy + vz * qz) * inv);
        for (let dv = -1; dv <= 1; dv++) {
          const yy = cv + dv;
          if (yy < 0 || yy >= H) continue;
          for (let du = -1; du <= 1; du++) {
            const xx = cu + du;
            if (xx >= 0 && xx < W && bits[yy * W + xx]) return true;
          }
        }
        return false;
      };
    }
    case 'plane': {
      const [nx, ny, nz] = p.n, d = p.d, thr = p.thr, mk = p.mask;
      if (!mk) return (x, y, z) => Math.abs(nx * x + ny * y + nz * z + d) <= thr;
      const [ox, oy, oz] = mk.origin, [ux, uy, uz] = mk.u, [vx, vy, vz] = mk.v;
      const inv = 1 / mk.cell, W = mk.w, H = mk.h, bits = mk.bits;
      return (x, y, z) => {
        if (Math.abs(nx * x + ny * y + nz * z + d) > thr) return false;
        const qx = x - ox, qy = y - oy, qz = z - oz;
        const cu = Math.floor((ux * qx + uy * qy + uz * qz) * inv);
        const cv = Math.floor((vx * qx + vy * qy + vz * qz) * inv);
        return cu >= 0 && cv >= 0 && cu < W && cv < H && bits[cv * W + cu] !== 0;
      };
    }
  }
}

/**
 * Apply `act` to matching eligible points of `tiles`. For class/flag actions the first change in a tile
 * snapshots its old bytes into `undo` (when given). Recomputes stats of changed tiles.
 */
export function applyTiles(c: CloudShared, tiles: ArrayLike<number>, p: Pred, act: Action, e: Eligibility, undo?: UndoMap): ApplyResult {
  const match = makeMatcher(p, c);
  const T = c.tiles, pos = c.pos, cls = c.cls, flags = c.flags;
  const vis = e.classVisible, locked = e.locked, only = e.onlyClass;
  const skipMask = DELETED | (e.includeHidden ? 0 : HIDDEN);
  const cm = e.clipMin, cx = e.clipMax;
  const classId = p.t === 'class' ? p.id : -1;
  let matched = 0, changed = 0;
  const changedTiles: number[] = [];

  for (let k = 0; k < tiles.length; k++) {
    const t = tiles[k];
    if (!tileMayMatch(c, t, p, e)) continue;
    const a = T.start[t], b = a + T.count[t];
    const ox = T.origin[t * 3], oy = T.origin[t * 3 + 1], oz = T.origin[t * 3 + 2], s = T.step[t];
    let tileChanged = 0;
    let snap: UndoEntry | undefined;
    for (let i = a; i < b; i++) {
      const f = flags[i];
      if (f & skipMask) continue;
      const ci = cls[i];
      if (!vis[ci] || locked[ci]) continue;
      if (only >= 0 && ci !== only) continue;
      if (classId >= 0 && ci !== classId) continue;
      const x = ox + pos[i * 3] * s, y = oy + pos[i * 3 + 1] * s, z = oz + pos[i * 3 + 2] * s;
      if (cm && cx && (x < cm[0] || y < cm[1] || z < cm[2] || x > cx[0] || y > cx[1] || z > cx[2])) continue;
      if (!match(x, y, z, i, f)) continue;
      matched++;
      if (act.a === 'select') {
        const nf = act.mode === 'add' ? f | SELECTED : act.mode === 'remove' ? f & ~SELECTED : f ^ SELECTED;
        if (nf !== f) { flags[i] = nf; tileChanged++; }
      } else if (act.a === 'class') {
        if (ci !== act.id) {
          if (undo && !snap) snap = snapshot(c, t, undo, 'cls');
          cls[i] = act.id; tileChanged++;
        }
      } else {
        const nf = act.on ? f | act.bit : f & ~act.bit;
        if (nf !== f) {
          if (undo && !snap) snap = snapshot(c, t, undo, 'flags');
          flags[i] = nf; tileChanged++;
        }
      }
    }
    if (tileChanged) {
      changed += tileChanged;
      changedTiles.push(t);
      computeTileStats(c, t);
    }
  }
  return { matched, changed, changedTiles };
}

function snapshot(c: CloudShared, t: number, undo: UndoMap, attr: 'cls' | 'flags'): UndoEntry {
  let e = undo.get(t);
  if (!e) { e = { tile: t }; undo.set(t, e); }
  const a = c.tiles.start[t], b = a + c.tiles.count[t];
  if (attr === 'cls' && !e.cls) e.cls = c.cls.slice(a, b);
  if (attr === 'flags' && !e.flags) e.flags = c.flags.slice(a, b);
  return e;
}

/** Clear the SELECTED bit on every point of the given tiles; returns tiles that changed. */
export function clearSelection(c: CloudShared, tiles: ArrayLike<number>): number[] {
  const out: number[] = [];
  const T = c.tiles, fl = c.flags, st = c.stats;
  for (let k = 0; k < tiles.length; k++) {
    const t = tiles[k];
    if (st[t * STATS + ST_SELECTED] === 0) continue;
    const a = T.start[t], b = a + T.count[t];
    for (let i = a; i < b; i++) fl[i] &= ~SELECTED;
    computeTileStats(c, t);
    out.push(t);
  }
  return out;
}
