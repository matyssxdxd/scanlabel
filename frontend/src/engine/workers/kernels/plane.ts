// Click-to-fit plane: local RANSAC + PCA refit around a clicked point, then the connected planar patch
// containing the click (so coplanar surfaces elsewhere, e.g. the next room's ceiling, are not included).

import { DELETED, HIDDEN, type CloudShared } from '../../scene/cloud';
import { tileMayMatch, type Eligibility, type Mask } from './apply';

export interface Plane { n: number[]; d: number }

function eligible(c: CloudShared, i: number, e: Eligibility): boolean {
  const f = c.flags[i];
  if (f & (DELETED | (e.includeHidden ? 0 : HIDDEN))) return false;
  const ci = c.cls[i];
  if (!e.classVisible[ci] || e.locked[ci]) return false;
  if (e.onlyClass >= 0 && ci !== e.onlyClass) return false;
  return true;
}

function inClip(e: Eligibility, x: number, y: number, z: number) {
  const a = e.clipMin, b = e.clipMax;
  return !a || !b || (x >= a[0] && y >= a[1] && z >= a[2] && x <= b[0] && y <= b[1] && z <= b[2]);
}

/** Collect eligible points within `r` of `p` (subsampled to at most `max`). */
export function gatherNear(c: CloudShared, p: number[], r: number, e: Eligibility, max = 20000): Float64Array {
  const T = c.tiles;
  const pred = { t: 'sphere' as const, c: p, r };
  const out: number[] = [];
  const r2 = r * r;
  for (let t = 0; t < T.nTiles; t++) {
    if (!tileMayMatch(c, t, pred, e)) continue;
    const a = T.start[t], b = a + T.count[t], s = T.step[t];
    const ox = T.origin[t * 3], oy = T.origin[t * 3 + 1], oz = T.origin[t * 3 + 2];
    for (let i = a; i < b; i++) {
      if (!eligible(c, i, e)) continue;
      const x = ox + c.pos[i * 3] * s, y = oy + c.pos[i * 3 + 1] * s, z = oz + c.pos[i * 3 + 2] * s;
      const dx = x - p[0], dy = y - p[1], dz = z - p[2];
      if (dx * dx + dy * dy + dz * dz > r2 || !inClip(e, x, y, z)) continue;
      out.push(x, y, z);
    }
  }
  let pts = Float64Array.from(out);
  const n = pts.length / 3;
  if (n > max) {
    const sub = new Float64Array(max * 3);
    const stride = n / max;
    for (let k = 0; k < max; k++) {
      const j = Math.floor(k * stride);
      sub[k * 3] = pts[j * 3]; sub[k * 3 + 1] = pts[j * 3 + 1]; sub[k * 3 + 2] = pts[j * 3 + 2];
    }
    pts = sub;
  }
  return pts;
}

/** Deterministic small PRNG so results are reproducible in tests. */
function rng(seed: number) {
  let s = seed >>> 0 || 1;
  return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}

/** Smallest-eigenvalue eigenvector of a symmetric 3x3 matrix (Jacobi rotations). */
export function smallestEigenvector(m: number[]): number[] {
  const a = [[m[0], m[1], m[2]], [m[1], m[4], m[5]], [m[2], m[5], m[8]]];
  const v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 32; sweep++) {
    let off = 0;
    for (let p = 0; p < 3; p++) for (let q = p + 1; q < 3; q++) off += a[p][q] * a[p][q];
    if (off < 1e-30) break;
    for (let p = 0; p < 3; p++) {
      for (let q = p + 1; q < 3; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const cs = 1 / Math.sqrt(t * t + 1), sn = t * cs;
        for (let k = 0; k < 3; k++) {
          const akp = a[k][p], akq = a[k][q];
          a[k][p] = cs * akp - sn * akq; a[k][q] = sn * akp + cs * akq;
        }
        for (let k = 0; k < 3; k++) {
          const apk = a[p][k], aqk = a[q][k];
          a[p][k] = cs * apk - sn * aqk; a[q][k] = sn * apk + cs * aqk;
        }
        for (let k = 0; k < 3; k++) {
          const vkp = v[k][p], vkq = v[k][q];
          v[k][p] = cs * vkp - sn * vkq; v[k][q] = sn * vkp + cs * vkq;
        }
      }
    }
  }
  let best = 0;
  for (let k = 1; k < 3; k++) if (a[k][k] < a[best][best]) best = k;
  return [v[0][best], v[1][best], v[2][best]];
}

/** Least-squares plane through the points (centroid + smallest principal axis). */
export function pcaPlane(pts: Float64Array, idx?: number[]): Plane {
  const n = idx ? idx.length : pts.length / 3;
  let mx = 0, my = 0, mz = 0;
  for (let k = 0; k < n; k++) { const j = idx ? idx[k] : k; mx += pts[j * 3]; my += pts[j * 3 + 1]; mz += pts[j * 3 + 2]; }
  mx /= n; my /= n; mz /= n;
  const C = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let k = 0; k < n; k++) {
    const j = idx ? idx[k] : k;
    const x = pts[j * 3] - mx, y = pts[j * 3 + 1] - my, z = pts[j * 3 + 2] - mz;
    C[0] += x * x; C[1] += x * y; C[2] += x * z; C[4] += y * y; C[5] += y * z; C[8] += z * z;
  }
  C[3] = C[1]; C[6] = C[2]; C[7] = C[5];
  let nv = smallestEigenvector(C);
  const l = Math.hypot(nv[0], nv[1], nv[2]) || 1;
  nv = nv.map((v) => v / l);
  if (nv[2] < 0 || (Math.abs(nv[2]) < 1e-9 && nv[0] < 0)) nv = nv.map((v) => -v);
  return { n: nv, d: -(nv[0] * mx + nv[1] * my + nv[2] * mz) };
}

/** RANSAC (3-point) on the sample, then PCA refit on the inliers. Returns null with < 3 points. */
export function fitPlane(pts: Float64Array, thr: number, iters = 300, seed = 7): (Plane & { inliers: number }) | null {
  const n = pts.length / 3;
  if (n < 3) return null;
  const rand = rng(seed);
  let best: Plane | null = null, bestCount = -1;
  for (let it = 0; it < iters; it++) {
    const i = Math.floor(rand() * n), j = Math.floor(rand() * n), k = Math.floor(rand() * n);
    if (i === j || j === k || i === k) continue;
    const ax = pts[j * 3] - pts[i * 3], ay = pts[j * 3 + 1] - pts[i * 3 + 1], az = pts[j * 3 + 2] - pts[i * 3 + 2];
    const bx = pts[k * 3] - pts[i * 3], by = pts[k * 3 + 1] - pts[i * 3 + 1], bz = pts[k * 3 + 2] - pts[i * 3 + 2];
    let nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    const l = Math.hypot(nx, ny, nz);
    if (l < 1e-12) continue;
    nx /= l; ny /= l; nz /= l;
    const d = -(nx * pts[i * 3] + ny * pts[i * 3 + 1] + nz * pts[i * 3 + 2]);
    let cnt = 0;
    for (let q = 0; q < n; q++) if (Math.abs(nx * pts[q * 3] + ny * pts[q * 3 + 1] + nz * pts[q * 3 + 2] + d) <= thr) cnt++;
    if (cnt > bestCount) { bestCount = cnt; best = { n: [nx, ny, nz], d }; }
  }
  if (!best) return null;
  const inl: number[] = [];
  for (let q = 0; q < n; q++) {
    if (Math.abs(best.n[0] * pts[q * 3] + best.n[1] * pts[q * 3 + 1] + best.n[2] * pts[q * 3 + 2] + best.d) <= thr) inl.push(q);
  }
  if (inl.length < 3) return { ...best, inliers: inl.length };
  const refit = pcaPlane(pts, inl);
  return { ...refit, inliers: inl.length };
}

export function planeBasis(n: number[]): { u: number[]; v: number[] } {
  const a = Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
  let u = [n[1] * a[2] - n[2] * a[1], n[2] * a[0] - n[0] * a[2], n[0] * a[1] - n[1] * a[0]];
  const l = Math.hypot(u[0], u[1], u[2]);
  u = u.map((x) => x / l);
  const v = [n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2], n[0] * u[1] - n[1] * u[0]];
  return { u, v };
}

export interface PatchResult { mask: Mask; area: number; cells: number }

/**
 * Occupancy grid of the plane (cells of `cell` metres): a cell is planar when at least 60% of the points
 * within 4*thr of the plane are within thr. With `connected`, keep only the component holding `seed`
 * (bridging one-cell gaps); otherwise every planar cell. The result is dilated by one cell.
 */
export function planePatch(c: CloudShared, plane: Plane, thr: number, seed: number[] | null, e: Eligibility,
  connected = true, cell = 0.05, maxCells = 24_000_000): PatchResult | null {
  const T = c.tiles;
  const [nx, ny, nz] = plane.n, d = plane.d;
  const { u, v } = planeBasis(plane.n);
  const wide = { t: 'plane' as const, n: plane.n, d, thr: 4 * thr };
  const tiles: number[] = [];
  for (let t = 0; t < T.nTiles; t++) if (tileMayMatch(c, t, wide, e)) tiles.push(t);

  // pass 1: extent of the in-plane points
  let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
  const each = (fn: (x: number, y: number, z: number, dist: number) => void) => {
    for (const t of tiles) {
      const a = T.start[t], b = a + T.count[t], s = T.step[t];
      const ox = T.origin[t * 3], oy = T.origin[t * 3 + 1], oz = T.origin[t * 3 + 2];
      for (let i = a; i < b; i++) {
        if (!eligible(c, i, e)) continue;
        const x = ox + c.pos[i * 3] * s, y = oy + c.pos[i * 3 + 1] * s, z = oz + c.pos[i * 3 + 2] * s;
        const dist = Math.abs(nx * x + ny * y + nz * z + d);
        if (dist > 4 * thr || !inClip(e, x, y, z)) continue;
        fn(x, y, z, dist);
      }
    }
  };
  each((x, y, z, dist) => {
    if (dist > thr) return;
    const pu = u[0] * x + u[1] * y + u[2] * z, pv = v[0] * x + v[1] * y + v[2] * z;
    if (pu < u0) u0 = pu; if (pu > u1) u1 = pu; if (pv < v0) v0 = pv; if (pv > v1) v1 = pv;
  });
  if (!isFinite(u0)) return null;
  while (((u1 - u0) / cell + 1) * ((v1 - v0) / cell + 1) > maxCells) cell *= 1.5;
  u0 -= cell; v0 -= cell;
  const W = Math.ceil((u1 - u0) / cell) + 2, H = Math.ceil((v1 - v0) / cell) + 2;
  const near = new Uint16Array(W * H), wideCnt = new Uint16Array(W * H);

  // pass 2: counts per cell
  each((x, y, z, dist) => {
    const cu = Math.floor((u[0] * x + u[1] * y + u[2] * z - u0) / cell);
    const cv = Math.floor((v[0] * x + v[1] * y + v[2] * z - v0) / cell);
    if (cu < 0 || cv < 0 || cu >= W || cv >= H) return;
    const k = cv * W + cu;
    if (wideCnt[k] < 65535) wideCnt[k]++;
    if (dist <= thr && near[k] < 65535) near[k]++;
  });
  const good = new Uint8Array(W * H);
  for (let k = 0; k < W * H; k++) if (near[k] >= 2 && near[k] >= 0.6 * wideCnt[k]) good[k] = 1;

  let comp: Uint8Array;
  if (connected && seed) {
    let su = Math.floor((u[0] * seed[0] + u[1] * seed[1] + u[2] * seed[2] - u0) / cell);
    let sv = Math.floor((v[0] * seed[0] + v[1] * seed[1] + v[2] * seed[2] - v0) / cell);
    // nearest planar cell to the click within 5 cells
    let found = -1;
    for (let r = 0; r <= 5 && found < 0; r++) {
      for (let dv = -r; dv <= r && found < 0; dv++) for (let du = -r; du <= r; du++) {
        const cu = su + du, cv = sv + dv;
        if (cu >= 0 && cv >= 0 && cu < W && cv < H && good[cv * W + cu]) { found = cv * W + cu; break; }
      }
    }
    if (found < 0) return null;
    comp = new Uint8Array(W * H);
    const queue = new Int32Array(W * H);
    let qh = 0, qt = 0;
    queue[qt++] = found; comp[found] = 1;
    while (qh < qt) {
      const k = queue[qh++];
      const cu = k % W, cv = (k / W) | 0;
      for (let dv = -2; dv <= 2; dv++) {
        const yy = cv + dv;
        if (yy < 0 || yy >= H) continue;
        for (let du = -2; du <= 2; du++) {
          const xx = cu + du;
          if (xx < 0 || xx >= W) continue;
          const j = yy * W + xx;
          if (good[j] && !comp[j]) { comp[j] = 1; queue[qt++] = j; }
        }
      }
    }
    su = sv = 0;
  } else {
    comp = good;
  }
  // dilate by one cell into cells that hold in-plane points (edges against walls/corners)
  const out = new Uint8Array(W * H);
  let cells = 0;
  for (let cv = 0; cv < H; cv++) for (let cu = 0; cu < W; cu++) {
    const k = cv * W + cu;
    let on = comp[k] === 1;
    if (!on && near[k] > 0) {
      for (let dv = -1; dv <= 1 && !on; dv++) for (let du = -1; du <= 1; du++) {
        const yy = cv + dv, xx = cu + du;
        if (yy >= 0 && yy < H && xx >= 0 && xx < W && comp[yy * W + xx]) { on = true; break; }
      }
    }
    if (on) { out[k] = 1; cells++; }
  }
  const origin = [u[0] * u0 + v[0] * v0, u[1] * u0 + v[1] * v0, u[2] * u0 + v[2] * v0];
  return { mask: { origin, u, v, cell, w: W, h: H, bits: out }, area: cells * cell * cell, cells };
}
