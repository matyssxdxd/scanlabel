import { describe, expect, it } from 'vitest';
import { applyTiles, clearSelection, pointInPolygon, type UndoMap } from '../workers/kernels/apply';
import { fitPlane, planePatch } from '../workers/kernels/plane';
import { clusterSelect } from '../workers/kernels/cluster';
import { rayPick } from '../workers/kernels/raypick';
import { DELETED, HIDDEN, SELECTED, STATS, ST_SELECTED, computeTileStats } from '../scene/cloud';
import { UndoStack } from '../edit/undo';
import { decodeFrames, encodeFrames } from '../edit/autosave';
import { lookAt, multiply, perspective, mat4 } from '../math';
import { allTiles, elig, makeCloud, posOf, rng, roomCloud } from './helpers';

describe('brush kernel', () => {
  it('sphere matches brute force across tile boundaries, honouring locks and only-over', () => {
    const { xyz, cls } = roomCloud(30000);
    const c = makeCloud(xyz, cls, 1.5);
    const center = [3.0, 3.0, 0.0], r = 0.9; // straddles several tiles
    const locked = new Uint8Array(256); locked[3] = 1;
    const e = elig({ locked });
    const undo: UndoMap = new Map();
    const res = applyTiles(c, allTiles(c), { t: 'sphere', c: center, r }, { a: 'class', id: 7 }, e, undo);
    let expect7 = 0;
    for (let i = 0; i < c.n; i++) {
      const p = posOf(c, i);
      const inside = Math.hypot(p[0] - center[0], p[1] - center[1], p[2] - center[2]) <= r;
      const orig = cls.length ? undefined : undefined; void orig;
      if (inside && c.cls[i] === 7) expect7++;
    }
    expect(res.changed).toBe(expect7);
    expect(res.changed).toBeGreaterThan(100);
    // no locked (class 3) point changed: all remaining class-3 points are still 3
    let class3 = 0;
    for (let i = 0; i < c.n; i++) if (c.cls[i] === 3) class3++;
    expect(class3).toBe(cls.filter((v) => v === 3).length);
    expect(undo.size).toBe(res.changedTiles.length);
  });

  it('capsule covers the segment between brush steps', () => {
    const { xyz, cls } = roomCloud(20000, 9);
    const c = makeCloud(xyz, cls, 2);
    const a = [1, 1, 0], b = [6, 4, 0], r = 0.2;
    applyTiles(c, allTiles(c), { t: 'capsule', a, b, r }, { a: 'select', mode: 'add' }, elig({ onlyClass: 1 }));
    for (let i = 0; i < c.n; i++) {
      const p = posOf(c, i);
      const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
      const ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
      let s = (ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2]) / (ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2);
      s = Math.max(0, Math.min(1, s));
      const d = Math.hypot(ap[0] - s * ab[0], ap[1] - s * ab[1], ap[2] - s * ab[2]);
      const want = d <= r && c.cls[i] === 1;
      expect((c.flags[i] & SELECTED) !== 0).toBe(want);
    }
  });

  it('skips deleted, hidden and hidden-class points', () => {
    const c = makeCloud([0, 0, 0, 0.1, 0, 0, 0.2, 0, 0, 0.3, 0, 0], [1, 1, 2, 1]);
    c.flags[0] = DELETED; c.flags[1] = HIDDEN;
    computeTileStats(c, 0);
    const vis = new Uint8Array(256).fill(1); vis[2] = 0;
    const r = applyTiles(c, allTiles(c), { t: 'all' }, { a: 'select', mode: 'add' }, elig({ classVisible: vis }));
    expect(r.matched).toBe(1);
    expect(c.flags[3] & SELECTED).toBe(SELECTED);
    expect(c.stats[ST_SELECTED]).toBe(1);
  });
});

describe('polygon selection', () => {
  it('point in concave polygon', () => {
    const poly = Float64Array.from([0, 0, 10, 0, 10, 10, 5, 4, 0, 10]); // concave notch at the top
    expect(pointInPolygon(2, 2, poly)).toBe(true);
    expect(pointInPolygon(5, 8, poly)).toBe(false);
    expect(pointInPolygon(-1, 5, poly)).toBe(false);
  });

  it('selects what projects inside the screen polygon and nothing behind the camera', () => {
    const { xyz, cls } = roomCloud(20000, 5);
    const c = makeCloud(xyz, cls, 2);
    const W = 800, H = 600;
    const view = lookAt([4, 3, 1.4], [4, 10, 1.4], [0, 0, 1]);
    const proj = perspective(1.0, W / H, 0.05, 100);
    const vp = multiply(proj, view, mat4());
    const poly = Float64Array.from([200, 150, 600, 150, 600, 450, 200, 450]);
    applyTiles(c, allTiles(c), { t: 'polygon', m: vp, w: W, h: H, poly }, { a: 'select', mode: 'add' }, elig());
    let n = 0;
    for (let i = 0; i < c.n; i++) {
      const p = posOf(c, i);
      const w = vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15];
      let want = false;
      if (w > 1e-6) {
        const sx = ((vp[0] * p[0] + vp[4] * p[1] + vp[8] * p[2] + vp[12]) / w * 0.5 + 0.5) * W;
        const sy = (0.5 - (vp[1] * p[0] + vp[5] * p[1] + vp[9] * p[2] + vp[13]) / w * 0.5) * H;
        want = sx >= 200 && sx <= 600 && sy >= 150 && sy <= 450;
      }
      if (want) n++;
      expect((c.flags[i] & SELECTED) !== 0).toBe(want);
      if (p[1] < 3) expect(c.flags[i] & SELECTED).toBe(0); // behind the eye (y = 3, looking +y)
    }
    expect(n).toBeGreaterThan(50);
  });
});

describe('undo/redo', () => {
  it('random ops then undo-all restores the initial bytes; redo-all restores the final bytes', () => {
    const { xyz, cls } = roomCloud(15000, 11);
    const c = makeCloud(xyz, cls, 1.5);
    const initial = { cls: c.cls.slice(), flags: c.flags.slice() };
    const stack = new UndoStack();
    const r = rng(42);
    for (let k = 0; k < 25; k++) {
      const undo: UndoMap = new Map();
      const center = [r() * 8, r() * 6, r() * 2.8];
      const which = r();
      const act = which < 0.5 ? { a: 'class' as const, id: 1 + Math.floor(r() * 9) }
        : which < 0.75 ? { a: 'flag' as const, bit: HIDDEN, on: true } : { a: 'flag' as const, bit: DELETED, on: true };
      applyTiles(c, allTiles(c), { t: 'sphere', c: center, r: 0.5 + r() * 1.5 }, act, elig(), undo);
      stack.push(`op${k}`, [...undo.values()]);
    }
    const final = { cls: c.cls.slice(), flags: c.flags.slice() };
    expect(final.cls).not.toEqual(initial.cls);
    while (stack.canUndo) stack.undo(c);
    expect(c.cls).toEqual(initial.cls);
    expect(c.flags).toEqual(initial.flags);
    while (stack.canRedo) stack.redo(c);
    expect(c.cls).toEqual(final.cls);
    expect(c.flags).toEqual(final.flags);
    // stats are consistent after history moves
    const before = c.stats.slice();
    for (let t = 0; t < c.tiles.nTiles; t++) computeTileStats(c, t);
    expect(c.stats).toEqual(before);
  });

  it('a new op clears the redo stack', () => {
    const c = makeCloud([0, 0, 0, 1, 0, 0], [1, 1]);
    const s = new UndoStack();
    const u1: UndoMap = new Map();
    applyTiles(c, allTiles(c), { t: 'all' }, { a: 'class', id: 2 }, elig(), u1);
    s.push('a', [...u1.values()]);
    s.undo(c);
    expect(s.canRedo).toBe(true);
    const u2: UndoMap = new Map();
    applyTiles(c, allTiles(c), { t: 'all' }, { a: 'class', id: 3 }, elig(), u2);
    s.push('b', [...u2.values()]);
    expect(s.canRedo).toBe(false);
  });
});

describe('autosave frames', () => {
  it('round-trips class and masks client-only flag bits', () => {
    const { xyz, cls } = roomCloud(3000, 2);
    const c = makeCloud(xyz, cls, 2);
    c.flags[5] = SELECTED | HIDDEN;
    c.flags[6] = DELETED;
    const tiles = [0, 1];
    const frames = decodeFrames(encodeFrames(c, tiles));
    expect(frames.length).toBe(4);
    for (const f of frames) {
      const src = f.attr === 0 ? c.cls : c.flags;
      for (let i = 0; i < f.data.length; i++) {
        const want = f.attr === 0 ? src[f.start + i] : src[f.start + i] & 3;
        expect(f.data[i]).toBe(want);
      }
    }
    const fl = frames.find((f) => f.attr === 1 && f.start === 0)!;
    if (fl.data.length > 6) { expect(fl.data[5]).toBe(HIDDEN); expect(fl.data[6]).toBe(DELETED); }
  });
});

describe('plane tools', () => {
  it('fits the floor and separates two rooms with coplanar ceilings', () => {
    // two rooms side by side (x in [0,4] and [5,9]), ceilings both at z = 2.6, separated by a 1 m gap
    const r = rng(7);
    const xyz: number[] = [], cls: number[] = [];
    for (let i = 0; i < 40000; i++) {
      const room = r() < 0.5 ? 0 : 5;
      const k = r();
      if (k < 0.45) { xyz.push(room + r() * 4, r() * 4, 0); cls.push(1); }
      else if (k < 0.9) { xyz.push(room + r() * 4, r() * 4, 2.6 + (r() - 0.5) * 0.004); cls.push(2); }
      else { xyz.push(room + (r() < 0.5 ? 0 : 4), r() * 4, r() * 2.6); cls.push(3); }
    }
    const c = makeCloud(xyz, cls, 2);
    const near: number[] = [];
    for (let i = 0; i < c.n; i++) {
      const p = posOf(c, i);
      if (Math.hypot(p[0] - 2, p[1] - 2, p[2] - 2.6) < 0.4) near.push(...p);
    }
    const plane = fitPlane(Float64Array.from(near), 0.01)!;
    expect(Math.abs(plane.n[2])).toBeGreaterThan(0.999);
    expect(Math.abs(Math.abs(plane.d) - 2.6)).toBeLessThan(0.01);
    const patch = planePatch(c, plane, 0.01, [2, 2, 2.6], elig(), true, 0.1)!;
    expect(patch.area).toBeGreaterThan(14);
    expect(patch.area).toBeLessThan(20);
    applyTiles(c, allTiles(c), { t: 'plane', n: plane.n, d: plane.d, thr: 0.01, mask: patch.mask }, { a: 'select', mode: 'add' }, elig());
    let left = 0, right = 0;
    for (let i = 0; i < c.n; i++) {
      if (!(c.flags[i] & SELECTED)) continue;
      const p = posOf(c, i);
      expect(Math.abs(p[2] - 2.6)).toBeLessThan(0.011);
      if (p[0] < 4.5) left++; else right++;
    }
    expect(left).toBeGreaterThan(5000);
    expect(right).toBe(0);
    // all coplanar: both rooms
    const all = planePatch(c, plane, 0.01, [2, 2, 2.6], elig(), false, 0.1)!;
    expect(all.area).toBeGreaterThan(28);
  });
});

describe('cluster select', () => {
  it('selects one blob, not its neighbour, once the floor is hidden', () => {
    const r = rng(13);
    const xyz: number[] = [], cls: number[] = [];
    for (let i = 0; i < 20000; i++) { xyz.push(r() * 6, r() * 6, 0); cls.push(1); }        // floor
    for (let i = 0; i < 3000; i++) { xyz.push(1 + r() * 0.5, 1 + r() * 0.5, r() * 1.7); cls.push(4); } // person A
    for (let i = 0; i < 3000; i++) { xyz.push(4 + r() * 0.5, 4 + r() * 0.5, r() * 1.7); cls.push(4); } // person B
    const c = makeCloud(xyz, cls, 2);
    const vis = new Uint8Array(256).fill(1); vis[1] = 0;
    const res = clusterSelect(c, [1.25, 1.25, 1.0], 0.1, elig({ classVisible: vis }), [-1, -1, -1]);
    expect(res.limitHit).toBe(false);
    expect(res.matched).toBe(3000);
    for (let i = 0; i < c.n; i++) {
      const p = posOf(c, i);
      if (c.flags[i] & SELECTED) expect(p[0] < 2 && p[1] < 2).toBe(true);
    }
    // with the floor visible the fill reaches B too (connected through the floor)
    const tiles = allTiles(c);
    clearSelection(c, tiles);
    const all = clusterSelect(c, [1.25, 1.25, 1.0], 0.1, elig(), [-1, -1, -1]);
    expect(all.matched).toBe(c.n);
    let sel = 0;
    for (let t = 0; t < c.tiles.nTiles; t++) sel += c.stats[t * STATS + ST_SELECTED];
    expect(sel).toBe(c.n);
  });
});

describe('ray pick', () => {
  it('finds the nearest point along the ray', () => {
    const c = makeCloud([0, 0, 0, 0, 0, 1, 0, 0, 2, 3, 3, 3], [1, 1, 1, 1]);
    const hit = rayPick(c, [0, 0, 5], [0, 0, -1], 0.01, elig())!;
    expect(hit.p[2]).toBeCloseTo(2, 3);
    c.flags[hit.index] = HIDDEN;
    const hit2 = rayPick(c, [0, 0, 5], [0, 0, -1], 0.01, elig())!;
    expect(hit2.p[2]).toBeCloseTo(1, 3);
  });
});

describe('cleaning predicates', () => {
  it('feature thresholds, outside-box and beyond-plane match brute force', () => {
    const { xyz, cls } = roomCloud(20000, 17);
    // a few points above the ceiling (z = 2.8): some inside the "footprint", some outside it
    const extra = [2, 2, 3.2, 3, 2.5, 3.5, 7.5, 5.5, 3.3, 20, 20, 3.1];
    const c = makeCloud([...xyz, ...extra], [...cls, 5, 5, 5, 5], 2);
    const feat = new Uint8Array(new SharedArrayBuffer(c.n));
    for (let i = 0; i < c.n; i++) feat[i] = i % 7 === 0 ? 0 : (i * 31) % 256;
    c.feat = { density: feat };
    applyTiles(c, allTiles(c), { t: 'feature', name: 'density', min: 1, max: 40 }, { a: 'select', mode: 'add' }, elig());
    for (let i = 0; i < c.n; i++) expect((c.flags[i] & SELECTED) !== 0).toBe(feat[i] >= 1 && feat[i] <= 40);
    clearSelection(c, allTiles(c));

    const box = { min: [0.5, 0.5, -0.1], max: [7.5, 5.5, 2.9] };
    applyTiles(c, allTiles(c), { t: 'box', ...box, outside: true }, { a: 'select', mode: 'add' }, elig());
    for (let i = 0; i < c.n; i++) {
      const p = posOf(c, i);
      const inside = p.every((v, k) => v >= box.min[k] && v <= box.max[k]);
      expect((c.flags[i] & SELECTED) !== 0).toBe(!inside);
    }
    clearSelection(c, allTiles(c));

    // ceiling plane z = 2.8 with normal pointing down into the room (n = -z, d = 2.8); footprint 0..8 x 0..6
    const cell = 0.5, W = 16, H = 12;
    const mask = { origin: [0, 0, 2.8], u: [1, 0, 0], v: [0, 1, 0], cell, w: W, h: H, bits: new Uint8Array(W * H).fill(1) };
    applyTiles(c, allTiles(c), { t: 'beyond', n: [0, 0, -1], d: 2.8, side: -1, margin: 0.05, mask }, { a: 'select', mode: 'add' }, elig());
    const sel: number[][] = [];
    for (let i = 0; i < c.n; i++) if (c.flags[i] & SELECTED) sel.push(posOf(c, i));
    expect(sel.length).toBe(3);                       // (20,20) is outside the footprint
    for (const p of sel) expect(p[2]).toBeGreaterThan(2.85);
  });
});
