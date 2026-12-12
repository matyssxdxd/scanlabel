// Level of detail: how many points of each tile to draw. Tiles store points in level order (one point per
// 0.4 m voxel, then 0.2, 0.1, ...), so drawing a prefix gives a known spacing. Pick, per tile, the
// coarsest level whose spacing projects to <= targetPx, compensate for hidden/deleted points, then scale
// everything down uniformly to fit the budget, growing point size where the drawn density is lower.

import { boxInFrustum, distToBox, type Vec3 } from '../math';
import { LEVELS, STATS, ST_DELETED, ST_HIDDEN, type TileTable } from './cloud';

export interface LodInput {
  tiles: TileTable;
  stats: Int32Array;
  classVisible: Uint8Array;
  levels: number[];           // spacing (m) of levels 0..4
  eye: Vec3;
  planes: Float64Array;       // frustum planes
  pxPerUnit: number;          // viewport height / (2 tan(fov/2))
  near: number;
  targetPx: number;           // wanted on-screen spacing
  budget: number;             // max points (soft)
  basePx: number;             // base point size
  maxPx: number;
  clip: { min: number[]; max: number[] } | null;
}

export interface LodOutput {
  order: Int32Array;          // visible tiles, nearest first
  count: Uint32Array;         // points to draw per tile (prefix)
  size: Float32Array;         // point size per tile (px)
  want: Uint32Array;          // ideal count before budget scaling
  total: number;
  visibleTiles: number;
}

/** Visible points of tile t (alive, not hidden, class shown). */
export function visibleCount(stats: Int32Array, classVisible: Uint8Array, t: number): number {
  const o = t * STATS;
  let n = 0;
  for (let k = 0; k < 256; k++) if (classVisible[k]) n += stats[o + k];
  return n;
}

export function computeLod(inp: LodInput): LodOutput {
  const T = inp.tiles, nt = T.nTiles;
  const count = new Uint32Array(nt), size = new Float32Array(nt), want = new Uint32Array(nt);
  const dist = new Float64Array(nt), spacing = new Float64Array(nt);
  const vis: number[] = [];
  let total = 0;
  for (let t = 0; t < nt; t++) {
    const n = T.count[t];
    if (!n) continue;
    if (inp.clip) {
      let out = false;
      for (let k = 0; k < 3; k++) if (T.max[t * 3 + k] < inp.clip.min[k] || T.min[t * 3 + k] > inp.clip.max[k]) out = true;
      if (out) continue;
    }
    if (!boxInFrustum(inp.planes, T.min, T.max, t * 3)) continue;
    const v = visibleCount(inp.stats, inp.classVisible, t);
    if (!v) continue;
    const d = Math.max(distToBox(inp.eye, T.min, T.max, t * 3), inp.near);
    const pxPerM = inp.pxPerUnit / d;
    let k = 0;
    while (k < LEVELS - 1 && inp.levels[k] * pxPerM > inp.targetPx) k++;
    let w = T.levelEnd[t * LEVELS + k];
    // the drawn prefix also contains points that are not shown; draw proportionally more
    const alive = n - inp.stats[t * STATS + ST_DELETED] - inp.stats[t * STATS + ST_HIDDEN];
    const frac = Math.max(v / n, 0.02);
    if (v < n || alive < n) w = Math.min(n, Math.ceil(w / frac));
    want[t] = w;
    dist[t] = d;
    // level k has one point per levels[k] voxel; the last level holds everything, so estimate its spacing
    // from how many points share each finest-level voxel (dense scans are far below 2.5 cm)
    if (k < LEVELS - 1) spacing[t] = inp.levels[k];
    else {
      const l4 = Math.max(1, T.levelEnd[t * LEVELS + LEVELS - 2]);
      spacing[t] = inp.levels[LEVELS - 2] / Math.sqrt(Math.max(1, n / l4));
    }
    total += w;
    vis.push(t);
  }
  const scale = total > inp.budget ? inp.budget / total : 1;
  let drawn = 0;
  for (const t of vis) {
    const minN = Math.min(want[t], T.levelEnd[t * LEVELS]);
    const c = scale < 1 ? Math.max(minN, Math.floor(want[t] * scale)) : want[t];
    count[t] = c;
    drawn += c;
    const pxPerM = inp.pxPerUnit / dist[t];
    const sp = spacing[t] * Math.sqrt(want[t] / Math.max(c, 1)) * pxPerM;
    size[t] = Math.min(inp.maxPx, Math.max(inp.basePx, sp));
  }
  vis.sort((a, b) => dist[a] - dist[b]);
  return { order: Int32Array.from(vis), count, size, want, total: drawn, visibleTiles: vis.length };
}
