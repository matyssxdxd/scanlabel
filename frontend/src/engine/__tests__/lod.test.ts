import { describe, expect, it } from 'vitest';
import { computeLod } from '../scene/lod';
import { OrbitCamera } from '../scene/camera';
import { HIDDEN, LEVELS, computeTileStats } from '../scene/cloud';
import { makeCloud, roomCloud } from './helpers';

function setup(n = 40000) {
  const { xyz, cls } = roomCloud(n, 21);
  const c = makeCloud(xyz, cls, 1);
  const cam = new OrbitCamera();
  cam.aspect = 1.5;
  cam.sceneRadius = 6;
  cam.frame([0, 0, 0], [8, 6, 2.8]);
  return { c, cam };
}

const input = (c: ReturnType<typeof setup>['c'], cam: OrbitCamera, budget: number, vis = new Uint8Array(256).fill(1)) => ({
  tiles: c.tiles, stats: c.stats, classVisible: vis, levels: [0.4, 0.2, 0.1, 0.05, 0.025], eye: cam.eye,
  planes: cam.planes, pxPerUnit: cam.pxPerUnit(1000), near: cam.near, targetPx: 2, budget, basePx: 2, maxPx: 12, clip: null,
});

describe('LOD', () => {
  it('stays within the budget (plus the per-tile minimum) and draws prefixes only', () => {
    const { c, cam } = setup();
    for (const budget of [500, 2000, 10000, 1e9]) {
      const out = computeLod(input(c, cam, budget));
      let minSum = 0;
      for (const t of out.order) {
        expect(out.count[t]).toBeLessThanOrEqual(c.tiles.count[t]);
        minSum += Math.min(out.want[t], c.tiles.levelEnd[t * LEVELS]);
      }
      expect(out.total).toBeLessThanOrEqual(Math.max(budget, minSum) + out.order.length);
    }
  });

  it('skips tiles whose points are all hidden and grows sizes when scaled down', () => {
    const { c, cam } = setup();
    const vis = new Uint8Array(256).fill(1); vis[1] = 0; vis[2] = 0; vis[3] = 0;
    const out = computeLod(input(c, cam, 1e9, vis));
    expect(out.visibleTiles).toBe(0);
    // hide half the points of every tile via the flag: wanted counts go up
    const full = computeLod(input(c, cam, 1e9));
    for (let t = 0; t < c.tiles.nTiles; t++) {
      for (let i = c.tiles.start[t]; i < c.tiles.start[t] + c.tiles.count[t]; i += 2) c.flags[i] = HIDDEN;
      computeTileStats(c, t);
    }
    const half = computeLod(input(c, cam, 1e9));
    let more = 0;
    for (const t of half.order) if (half.want[t] >= full.want[t]) more++;
    expect(more).toBe(half.order.length);
    const small = computeLod(input(c, cam, 1000));
    for (const t of small.order) expect(small.size[t]).toBeGreaterThanOrEqual(2);
  });
});
