// Cluster select: flood fill over a voxel occupancy grid of eligible points, starting at a clicked point.
// Tiles are loaded into the occupancy set lazily, per 2 m block the fill reaches, so selecting a small
// object only touches the tiles around it.

import { computeTileStats, DELETED, HIDDEN, SELECTED, type CloudShared } from '../../scene/cloud';
import type { Eligibility } from './apply';

const K = 131072; // 2^17 voxels per axis; keys stay below 2^51 (exact in doubles)
const BLOCK = 2.0;

export interface ClusterResult {
  voxels: number; matched: number; changedTiles: number[]; limitHit: boolean; bboxMin: number[]; bboxMax: number[];
}

export function clusterSelect(c: CloudShared, seed: number[], voxel: number, e: Eligibility, origin: number[],
  maxVoxels = 1_500_000, mode: 'add' | 'remove' = 'add'): ClusterResult {
  const T = c.tiles;
  const inv = 1 / voxel;
  const key = (x: number, y: number, z: number) =>
    Math.floor((x - origin[0]) * inv) + Math.floor((y - origin[1]) * inv) * K + Math.floor((z - origin[2]) * inv) * K * K;

  // tile index by 2 m block
  const blocks = new Map<number, number[]>();
  const bkey = (bx: number, by: number, bz: number) => bx + by * 65536 + bz * 65536 * 65536;
  for (let t = 0; t < T.nTiles; t++) {
    if (!T.count[t]) continue;
    const b0 = [0, 1, 2].map((k) => Math.floor((T.min[t * 3 + k] - voxel - origin[k]) / BLOCK));
    const b1 = [0, 1, 2].map((k) => Math.floor((T.max[t * 3 + k] + voxel - origin[k]) / BLOCK));
    for (let bz = b0[2]; bz <= b1[2]; bz++) for (let by = b0[1]; by <= b1[1]; by++) for (let bx = b0[0]; bx <= b1[0]; bx++) {
      const k = bkey(bx, by, bz);
      let l = blocks.get(k);
      if (!l) { l = []; blocks.set(k, l); }
      l.push(t);
    }
  }

  const occupied = new Set<number>();
  const loadedTiles = new Uint8Array(T.nTiles);
  const loadedBlocks = new Set<number>();
  const usedTiles: number[] = [];
  const skip = DELETED | (e.includeHidden ? 0 : HIDDEN);
  const clipA = e.clipMin, clipB = e.clipMax;

  const loadTile = (t: number) => {
    if (loadedTiles[t]) return;
    loadedTiles[t] = 1;
    usedTiles.push(t);
    const a = T.start[t], b = a + T.count[t], s = T.step[t];
    const ox = T.origin[t * 3], oy = T.origin[t * 3 + 1], oz = T.origin[t * 3 + 2];
    for (let i = a; i < b; i++) {
      if (c.flags[i] & skip) continue;
      const ci = c.cls[i];
      if (!e.classVisible[ci] || e.locked[ci] || (e.onlyClass >= 0 && ci !== e.onlyClass)) continue;
      const x = ox + c.pos[i * 3] * s, y = oy + c.pos[i * 3 + 1] * s, z = oz + c.pos[i * 3 + 2] * s;
      if (clipA && clipB && (x < clipA[0] || y < clipA[1] || z < clipA[2] || x > clipB[0] || y > clipB[1] || z > clipB[2])) continue;
      occupied.add(key(x, y, z));
    }
  };
  const ensureBlock = (vx: number, vy: number, vz: number) => {
    const bx = Math.floor((vx + 0.5) * voxel / BLOCK), by = Math.floor((vy + 0.5) * voxel / BLOCK), bz = Math.floor((vz + 0.5) * voxel / BLOCK);
    const k = bkey(bx, by, bz);
    if (loadedBlocks.has(k)) return;
    loadedBlocks.add(k);
    const l = blocks.get(k);
    if (l) for (const t of l) loadTile(t);
  };

  const sx = Math.floor((seed[0] - origin[0]) * inv), sy = Math.floor((seed[1] - origin[1]) * inv), sz = Math.floor((seed[2] - origin[2]) * inv);
  // load the seed's block and its neighbours so the seed voxel itself is known
  for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++)
    ensureBlock(sx + dx * BLOCK * inv, sy + dy * BLOCK * inv, sz + dz * BLOCK * inv);

  const visited = new Set<number>();
  const qx: number[] = [], qy: number[] = [], qz: number[] = [];
  // start from the nearest occupied voxel within 2 voxels of the seed
  outer: for (let r = 0; r <= 2; r++) {
    for (let dz = -r; dz <= r; dz++) for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      const k = (sx + dx) + (sy + dy) * K + (sz + dz) * K * K;
      if (occupied.has(k)) { visited.add(k); qx.push(sx + dx); qy.push(sy + dy); qz.push(sz + dz); break outer; }
    }
  }
  let limitHit = false;
  let head = 0;
  const bmin = [Infinity, Infinity, Infinity], bmax = [-Infinity, -Infinity, -Infinity];
  while (head < qx.length) {
    const x = qx[head], y = qy[head], z = qz[head];
    head++;
    if (x < bmin[0]) bmin[0] = x; if (y < bmin[1]) bmin[1] = y; if (z < bmin[2]) bmin[2] = z;
    if (x > bmax[0]) bmax[0] = x; if (y > bmax[1]) bmax[1] = y; if (z > bmax[2]) bmax[2] = z;
    for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      if (!dx && !dy && !dz) continue;
      const nx = x + dx, ny = y + dy, nz = z + dz;
      const k = nx + ny * K + nz * K * K;
      if (visited.has(k)) continue;
      ensureBlock(nx, ny, nz);
      if (!occupied.has(k)) continue;
      visited.add(k);
      qx.push(nx); qy.push(ny); qz.push(nz);
    }
    if (visited.size > maxVoxels) { limitHit = true; break; }
  }

  let matched = 0;
  const changedTiles: number[] = [];
  if (!limitHit && visited.size) {
    for (const t of usedTiles) {
      const a = T.start[t], b = a + T.count[t], s = T.step[t];
      const ox = T.origin[t * 3], oy = T.origin[t * 3 + 1], oz = T.origin[t * 3 + 2];
      let ch = 0;
      for (let i = a; i < b; i++) {
        const f = c.flags[i];
        if (f & skip) continue;
        const ci = c.cls[i];
        if (!e.classVisible[ci] || e.locked[ci] || (e.onlyClass >= 0 && ci !== e.onlyClass)) continue;
        const x = ox + c.pos[i * 3] * s, y = oy + c.pos[i * 3 + 1] * s, z = oz + c.pos[i * 3 + 2] * s;
        if (!visited.has(key(x, y, z))) continue;
        matched++;
        const nf = mode === 'add' ? f | SELECTED : f & ~SELECTED;
        if (nf !== f) { c.flags[i] = nf; ch++; }
      }
      if (ch) { changedTiles.push(t); computeTileStats(c, t); }
    }
  }
  const toWorld = (v: number, k: number) => origin[k] + v * voxel;
  return {
    voxels: visited.size, matched, changedTiles, limitHit,
    bboxMin: bmin.map(toWorld), bboxMax: bmax.map((v, k) => toWorld(v + 1, k)),
  };
}
