// CPU ray pick: nearest eligible point within `tol` radians of a ray. Used when no id snapshot exists
// (camera just moved) and in tests.

import { DELETED, HIDDEN, tileOf as tileOfIndex, type CloudShared } from '../../scene/cloud';
import type { Eligibility } from './apply';

function rayBox(o: number[], d: number[], mn: ArrayLike<number>, mx: ArrayLike<number>, off: number, grow: number): number {
  let t0 = 0, t1 = Infinity;
  for (let k = 0; k < 3; k++) {
    const lo = mn[off + k] - grow, hi = mx[off + k] + grow;
    if (Math.abs(d[k]) < 1e-12) { if (o[k] < lo || o[k] > hi) return Infinity; continue; }
    let a = (lo - o[k]) / d[k], b = (hi - o[k]) / d[k];
    if (a > b) [a, b] = [b, a];
    t0 = Math.max(t0, a); t1 = Math.min(t1, b);
    if (t0 > t1) return Infinity;
  }
  return t0;
}

export function rayPick(c: CloudShared, o: number[], d: number[], tol: number, e: Eligibility, maxDist = 1e4):
  { index: number; t: number; p: number[] } | null {
  const T = c.tiles;
  const cand: { t: number; enter: number }[] = [];
  for (let t = 0; t < T.nTiles; t++) {
    if (!T.count[t]) continue;
    // grow the box by the tolerance cone at the box's far side
    let dist = 0, half = 0;
    for (let k = 0; k < 3; k++) {
      const mid = (T.min[t * 3 + k] + T.max[t * 3 + k]) / 2;
      dist += (mid - o[k]) ** 2; half += ((T.max[t * 3 + k] - T.min[t * 3 + k]) / 2) ** 2;
    }
    const grow = (Math.sqrt(dist) + Math.sqrt(half)) * tol + 0.01;
    const enter = rayBox(o, d, T.min, T.max, t * 3, grow);
    if (enter === Infinity || enter > maxDist) continue;
    cand.push({ t, enter });
  }
  cand.sort((a, b) => a.enter - b.enter);
  let best = Infinity, bestI = -1;
  const skip = DELETED | (e.includeHidden ? 0 : HIDDEN);
  const cm = e.clipMin, cx = e.clipMax;
  for (const { t, enter } of cand) {
    if (enter > best) break;
    const a = T.start[t], b = a + T.count[t], s = T.step[t];
    const ox = T.origin[t * 3] - o[0], oy = T.origin[t * 3 + 1] - o[1], oz = T.origin[t * 3 + 2] - o[2];
    for (let i = a; i < b; i++) {
      if (c.flags[i] & skip) continue;
      const ci = c.cls[i];
      if (!e.classVisible[ci]) continue;
      const vx = ox + c.pos[i * 3] * s, vy = oy + c.pos[i * 3 + 1] * s, vz = oz + c.pos[i * 3 + 2] * s;
      const tt = vx * d[0] + vy * d[1] + vz * d[2];
      if (tt <= 0 || tt >= best) continue;
      const perp2 = vx * vx + vy * vy + vz * vz - tt * tt;
      const r = tt * tol;
      if (perp2 > r * r) continue;
      if (cm && cx) {
        const x = vx + o[0], y = vy + o[1], z = vz + o[2];
        if (x < cm[0] || y < cm[1] || z < cm[2] || x > cx[0] || y > cx[1] || z > cx[2]) continue;
      }
      best = tt; bestI = i;
    }
  }
  if (bestI < 0) return null;
  const t = tileOfIndex(c, bestI), s = T.step[t];
  const p = [0, 1, 2].map((k) => T.origin[t * 3 + k] + c.pos[bestI * 3 + k] * s);
  return { index: bestI, t: best, p };
}
