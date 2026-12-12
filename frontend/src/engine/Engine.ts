// The viewer/editor engine: owns the cloud, GPU state, camera, tools and edit history. React talks to it
// through method calls and receives state through EngineEvents.
//
// Rendering strategy:
//  * moving frame  — while the camera moves: LOD within a point budget, drawn into the front target.
//  * idle refine   — once still, the full-density plan is accumulated into the back target over a few
//                    frames, then swapped in; an id snapshot is read back asynchronously for picking.
//  * partial       — while brushing, only the screen rectangle around the brush is cleared and redrawn.

import { api, fetchInto, type DetectedPlane, type SceneMeta } from '../api/client';
import { Renderer, type DrawItem, type FrameUniforms, type Target } from './gl/renderer';
import { OrbitCamera } from './scene/camera';
import { computeLod, type LodOutput } from './scene/lod';
import { loadScene } from './scene/loader';
import {
  DELETED, HIDDEN, SELECTED, STATS, ST_DELETED, ST_HIDDEN, ST_SELECTED, tileOf, type CloudShared,
} from './scene/cloud';
import { WorkerPool } from './workers/pool';
import { applyTiles, clearSelection, tileMayMatch, type Action, type Eligibility, type Mask, type Pred, type UndoMap } from './workers/kernels/apply';
import { rayPick } from './workers/kernels/raypick';
import type { Plane, PatchResult } from './workers/kernels/plane';
import type { ClusterResult } from './workers/kernels/cluster';
import { UndoStack } from './edit/undo';
import { Autosave, type SaveState } from './edit/autosave';
import { v3, type Vec3 } from './math';
import {
  COLOR_MODES, type ClipSettings, type EngineStats, type Hover, type Perf, type SelMode, type ToolId, type ToolSettings,
  type UiClass, type ViewSettings,
} from './types';

const IDLE_MS = 90;
const BG: [number, number, number] = [0.105, 0.11, 0.12];
const SEL_COLOR: [number, number, number] = [1.0, 0.86, 0.1];
const NONE = 0xffffffff;

export interface EngineEvents {
  onStats?(s: EngineStats): void;
  onHover?(h: Hover | null): void;
  onProgress?(stage: string, frac: number): void;
  onSave?(s: SaveState, err: string | null): void;
  onUndo?(u: { canUndo: boolean; canRedo: boolean; undoLabel: string | null; redoLabel: string | null }): void;
  onMessage?(text: string, kind?: 'info' | 'error'): void;
  onPerf?(p: Perf): void;
  onBusy?(what: string | null): void;
  onLoaded?(meta: SceneMeta): void;
  onClip?(c: ClipSettings): void;
  onPlane?(info: { area: number; normal: number[]; connected: boolean } | null): void;
}

interface Snapshot { ids: Uint32Array; w: number; h: number; version: number; view: Float64Array; viewProj: Float64Array; depth?: Float32Array }

type Gesture =
  | { kind: 'orbit'; x: number; y: number; button: number }
  | { kind: 'pan'; x: number; y: number; button: number; depth: number }
  | { kind: 'brush'; button: number }
  | { kind: 'lasso'; pts: number[]; mode: SelMode }
  | { kind: 'rect'; x0: number; y0: number; x1: number; y1: number; mode: SelMode };

export class Engine {
  readonly renderer: Renderer;
  readonly cam = new OrbitCamera();
  private overlay: CanvasRenderingContext2D;
  private pool: WorkerPool | null = null;
  meta: SceneMeta | null = null;
  cloud: CloudShared | null = null;
  sceneId: string | null = null;
  readonly undo = new UndoStack();
  autosave: Autosave | null = null;
  private abort: AbortController | null = null;
  private raf = 0;
  private ro: ResizeObserver;

  // settings
  view: ViewSettings = { mode: 'class', pointSize: 2, edl: true, edlStrength: 0.7, budget: 2_000_000, autoBudget: true, resolution: 1 };
  clip: ClipSettings = { enabled: false, min: [0, 0, 0], max: [0, 0, 0] };
  tool: ToolId = 'navigate';
  tools: ToolSettings = { brushRadius: 0.25, brushMode: 'paint', onlyClass: -1, visibleOnly: true, planeTol: 0.02, planeConnected: true, clusterVoxel: 0.05 };
  activeClass = 1;
  maxClassId = 255;
  readonly classVisible = new Uint8Array(256).fill(1);
  readonly locked = new Uint8Array(256);
  private lut = new Uint8Array(1024);
  hoverClass = -1;

  // render state
  private needFull = true;
  private partial: [number, number, number, number] | null = null; // GL px x0,y0,x1,y1
  private frontRefined = false;
  private frontPlan: LodOutput | null = null;
  private refine: { plan: LodOutput | null; drawn: Uint32Array | null; cursor: number; quota: number } | null = null;
  private refineQuota = 4_000_000;
  private lastInteraction = 0;
  private lastFrame = 0;
  private lastMovingFrame = 0;
  private hasTimer = false;
  private snapshot: Snapshot | null = null;
  private gpuDirty = new Set<number>();
  private statsDirty = true;
  private lastStats = 0;
  private overlayDirty = true;
  private perf: Perf = { frameMs: 0, gpuMs: 0, points: 0, draws: 0, refine: 0, budget: 0, gpu: '', pages: '' };
  private gpuSamples: number[] | null = null;   // collected by bench()
  private cpuSamples: number[] | null = null;
  private lastPerf = 0;

  // input
  private gesture: Gesture | null = null;
  private pointer = { x: 0, y: 0, inside: false };
  private spaceHeld = false;
  private fly = new Set<string>();
  private flyFast = false;
  private polygon: number[][] = [];   // vertices anchored in 3D (local coords), so they follow the camera
  private pendingBrush: { x: number; y: number } | null = null;
  private stroke: { undo: UndoMap; last: number[] | null; snap: Snapshot | null; action: Action; label: string; tiles: Set<number> } | null = null;
  private hoverPoint: { index: number; p: number[]; depth: number } | null = null;
  private busy: string | null = null;
  lastPatch: { plane: Plane; seed: number[]; mode: SelMode } | null = null;

  constructor(private canvas: HTMLCanvasElement, overlay: HTMLCanvasElement, private ev: EngineEvents = {}) {
    this.renderer = new Renderer(canvas);
    this.overlay = overlay.getContext('2d')!;
    this.perf.gpu = this.renderer.gpuName;
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(canvas.parentElement!);
    this.resize();
    this.bindInput();
    this.raf = requestAnimationFrame(this.loop);
    canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); this.ev.onMessage?.('GPU context lost — reload the page to continue (your edits are autosaved).', 'error'); });
  }

  destroy() {
    cancelAnimationFrame(this.raf);
    this.ro.disconnect();
    this.abort?.abort();
    this.pool?.dispose();
    this.renderer.dispose();
  }

  // ================================================================== scene
  async open(sceneId: string) {
    await this.close();
    this.sceneId = sceneId;
    this.abort = new AbortController();
    this.undo.clear();
    this.emitUndo();
    try {
      const { meta, cloud } = await loadScene(sceneId, this.renderer, {
        onProgress: (s, f) => this.ev.onProgress?.(s, f),
        onMeta: async (meta, cloud) => {
          this.meta = meta;
          this.cloud = cloud;
          this.maxClassId = meta.max_class_id;
          this.cam.sceneRadius = v3.dist(meta.bbox_min, meta.bbox_max) / 2;
          this.cam.aspect = this.canvas.width / Math.max(1, this.canvas.height);
          this.cam.setView('iso');
          this.cam.frame(meta.bbox_min, meta.bbox_max);
          this.clip = { enabled: false, min: [...meta.bbox_min], max: [...meta.bbox_max] };
          this.ev.onClip?.(this.clip);
          this.autosave = new Autosave(cloud, (b) => api.edits(sceneId, b), (s) => this.ev.onSave?.(s, this.autosave?.lastError ?? null));
          this.pool = new WorkerPool();
          await this.pool.init(cloud);
          this.statsDirty = true;
          this.needFull = true;
          this.ev.onLoaded?.(meta);
        },
        onOverview: () => { this.needFull = true; },
        onPage: (_p, loaded, total) => { this.needFull = true; this.perf.pages = `${loaded}/${total}`; },
        pageOrder: (pages) => {
          const eye = this.cam.target;
          const r = this.renderer;
          const T = this.cloud!.tiles;
          const d = (p: number) => {
            const pg = r.pages[p];
            let best = Infinity;
            for (let t = pg.first; t < pg.last; t++) {
              const c = [0, 1, 2].map((k) => (T.min[t * 3 + k] + T.max[t * 3 + k]) / 2) as Vec3;
              best = Math.min(best, v3.dist(c, eye));
            }
            return best;
          };
          return pages.map((p) => [p, d(p)] as const).sort((a, b) => a[1] - b[1]).map((x) => x[0]);
        },
      }, this.abort.signal);
      this.meta = meta;
      this.cloud = cloud;
      this.needFull = true;
    } catch (err) {
      if (this.abort?.signal.aborted) return;
      this.ev.onMessage?.(`Could not load scene: ${(err as Error).message}`, 'error');
      throw err;
    }
  }

  async close() {
    this.abort?.abort();
    if (this.autosave) await this.autosave.flush().catch(() => {});
    this.pool?.dispose();
    this.pool = null;
    this.renderer.dispose();
    this.cloud = null;
    this.meta = null;
    this.snapshot = null;
    this.frontRefined = false;
    this.frontPlan = null;
    this.refine = null;
    this.autosave = null;
    this.needFull = true;
  }

  async flushSaves() { await this.autosave?.flush(); }

  // ================================================================== settings
  setClasses(classes: UiClass[]) {
    const lut = this.lut;
    lut.fill(0);
    for (let id = 0; id < 256; id++) {
      // ids without a definition: grey, visible
      lut[id * 4] = 150; lut[id * 4 + 1] = 150; lut[id * 4 + 2] = 150; lut[id * 4 + 3] = 255;
      this.classVisible[id] = 1; this.locked[id] = 0;
    }
    for (const c of classes) {
      const m = /^#?([0-9a-f]{6})$/i.exec(c.color);
      const v = m ? parseInt(m[1], 16) : 0x969696;
      lut[c.id * 4] = (v >> 16) & 255; lut[c.id * 4 + 1] = (v >> 8) & 255; lut[c.id * 4 + 2] = v & 255;
      lut[c.id * 4 + 3] = c.visible ? 255 : 0;
      this.classVisible[c.id] = c.visible ? 1 : 0;
      this.locked[c.id] = c.locked ? 1 : 0;
    }
    this.renderer.setLut(lut);
    this.statsDirty = true;
    this.invalidate();
  }

  setView(v: Partial<ViewSettings>) {
    const resChanged = v.resolution !== undefined && v.resolution !== this.view.resolution;
    this.view = { ...this.view, ...v };
    if (resChanged) this.resize();
    this.invalidate();
  }

  setClip(c: ClipSettings) { this.clip = { enabled: c.enabled, min: [...c.min], max: [...c.max] }; this.overlayDirty = true; this.invalidate(); }
  setTool(t: ToolId) { this.tool = t; this.polygon = []; this.gesture = null; this.overlayDirty = true; this.canvas.style.cursor = t === 'navigate' ? 'grab' : 'crosshair'; }
  setTools(t: Partial<ToolSettings>) { this.tools = { ...this.tools, ...t }; this.overlayDirty = true; }
  setActiveClass(id: number) { this.activeClass = id; }
  setHoverClass(id: number) { if (this.hoverClass !== id) { this.hoverClass = id; this.invalidate(); } }

  /** Something visible changed: redraw (quick frame now, refine after). */
  invalidate() { this.needFull = true; }

  frameAll() {
    if (!this.meta) return;
    this.cam.frame(this.meta.bbox_min, this.meta.bbox_max);
    this.cameraChanged();
  }

  setCameraView(kind: 'top' | 'front' | 'side' | 'iso' | 'bottom') { this.cam.setView(kind); this.cameraChanged(); }

  private cameraChanged() {
    this.lastInteraction = performance.now();
    this.needFull = true;
    this.overlayDirty = true;
  }

  // ================================================================== frame loop
  private resize() {
    const p = this.canvas.parentElement!;
    const dpr = (window.devicePixelRatio || 1) * this.view.resolution;
    const w = Math.max(1, Math.round(p.clientWidth * dpr)), h = Math.max(1, Math.round(p.clientHeight * dpr));
    this.canvas.width = w; this.canvas.height = h;
    this.canvas.style.width = p.clientWidth + 'px'; this.canvas.style.height = p.clientHeight + 'px';
    const ov = this.overlay.canvas;
    const odpr = window.devicePixelRatio || 1;
    ov.width = Math.round(p.clientWidth * odpr); ov.height = Math.round(p.clientHeight * odpr);
    ov.style.width = p.clientWidth + 'px'; ov.style.height = p.clientHeight + 'px';
    this.renderer.resize(w, h);
    this.cam.aspect = w / h;
    this.cam.update();
    this.snapshot = null;
    this.frontRefined = false;
    this.needFull = true;
    this.overlayDirty = true;
  }

  private get scale() { return this.canvas.width / Math.max(1, this.canvas.clientWidth); }

  private uniforms(): FrameUniforms {
    const m = this.meta!;
    return {
      viewProj: new Float32Array(this.cam.viewProj),
      mode: COLOR_MODES[this.view.mode],
      zRange: [m.bbox_min[2], m.bbox_max[2]],
      clip: this.clip.enabled ? { min: this.clip.min, max: this.clip.max } : null,
      selColor: SEL_COLOR,
      hoverClass: this.hoverClass,
    };
  }

  private lod(targetPx: number, budget: number, basePx: number): LodOutput {
    const c = this.cloud!;
    return computeLod({
      tiles: c.tiles, stats: c.stats, classVisible: this.classVisible, levels: this.meta!.levels,
      eye: this.cam.eye, planes: this.cam.planes, pxPerUnit: this.cam.pxPerUnit(this.canvas.height), near: this.cam.near,
      targetPx, budget, basePx, maxPx: Math.max(basePx, 8 * this.scale),
      clip: this.clip.enabled ? { min: this.clip.min, max: this.clip.max } : null,
    });
  }

  private loop = (now: number) => {
    this.raf = requestAnimationFrame(this.loop);
    const t0 = performance.now();
    try { this.frame(now); } finally { this.cpuSamples?.push(performance.now() - t0); }
  };

  private frame(now: number) {
    const dt = now - this.lastFrame;
    this.lastFrame = now;
    const r = this.renderer;
    if (!this.cloud || !this.meta || !r.targets) {
      r.gl.bindFramebuffer(r.gl.FRAMEBUFFER, null);
      r.gl.clearColor(BG[0], BG[1], BG[2], 1);
      r.gl.clear(r.gl.COLOR_BUFFER_BIT);
      return;
    }
    r.pollReadback();
    r.pollTimers();
    if (this.fly.size) this.flyStep(dt);
    if (this.pendingBrush) this.brushStep();
    if (this.gpuDirty.size) { r.uploadTiles(this.cloud, this.gpuDirty); this.gpuDirty.clear(); }

    let show = false;
    if (this.needFull) { this.renderMoving(now, dt); show = true; }
    else if (this.partial) { this.renderPartial(); show = true; }
    else if (this.refine && now - this.lastInteraction > IDLE_MS) show = this.refineStep(dt);
    if (show) this.composite();

    if (this.overlayDirty) this.drawOverlay();
    if (this.statsDirty && now - this.lastStats > 200) this.emitStats(now);
    if (now - this.lastPerf > 500) { this.lastPerf = now; this.ev.onPerf?.({ ...this.perf }); }
  }

  private composite() {
    const front = this.renderer.targets![0];
    this.renderer.composite(front, {
      edl: this.view.edl, strength: this.view.edlStrength, radius: Math.max(1, this.scale),
      near: this.cam.near, far: this.cam.far, bg: BG,
    });
  }

  private renderMoving(now: number, dt: number) {
    this.needFull = false;
    this.partial = null;
    const base = this.view.pointSize * this.scale;
    // without GPU timers, tune from the interval of consecutive moving frames (ignoring throttled gaps)
    if (!this.hasTimer && this.view.autoBudget && now - this.lastMovingFrame < 60 && dt > 0 && dt < 100) {
      if (dt > 22) this.view.budget = Math.max(300_000, this.view.budget * 0.85);
      else if (dt < 15) this.view.budget = Math.min(8_000_000, this.view.budget * 1.04);
    }
    this.lastMovingFrame = now;
    const plan = this.lod(base, this.view.budget, base);
    const items: DrawItem[] = [];
    for (const t of plan.order) items.push({ tile: t, first: 0, count: plan.count[t], size: plan.size[t] });
    const front = this.renderer.targets![0];
    const timed = this.renderer.beginTimer();
    this.renderer.clear(front);
    this.renderer.draw(front, items, this.uniforms());
    if (timed) {
      this.hasTimer = true;
      const drawn = plan.total;
      this.renderer.endTimer((ms) => {
        this.perf.gpuMs = ms;
        this.gpuSamples?.push(ms);
        // aim for ~9 ms of GPU time per moving frame (leaves room for the composite and the browser)
        if (this.view.autoBudget && drawn >= this.view.budget * 0.5) {
          const f = Math.min(1.25, Math.max(0.7, 9 / Math.max(ms, 0.5)));
          this.view.budget = Math.min(10_000_000, Math.max(300_000, this.view.budget * (0.5 + 0.5 * f)));
        }
      });
    }
    this.frontRefined = false;
    this.frontPlan = null;
    this.snapshot = this.snapshot && this.snapshot.version === this.cam.version ? this.snapshot : null;
    this.refine = { plan: null, drawn: null, cursor: 0, quota: this.refineQuota };
    this.perf.points = plan.total; this.perf.draws = items.length; this.perf.budget = Math.round(this.view.budget);
    this.perf.frameMs = dt; this.perf.refine = 0;
  }

  private refineStep(dt: number): boolean {
    const rf = this.refine!;
    const r = this.renderer;
    const back = r.targets![1];
    if (!rf.plan) {
      const base = this.view.pointSize * this.scale;
      rf.plan = this.lod(base * 0.75, 80_000_000, base);
      rf.drawn = new Uint32Array(this.cloud!.tiles.nTiles);
      rf.cursor = 0;
      r.clear(back);
    } else if (!this.hasTimer && dt < 100) {
      if (dt > 30) this.refineQuota = Math.max(1_000_000, this.refineQuota * 0.7);
      else if (dt < 18) this.refineQuota = Math.min(16_000_000, this.refineQuota * 1.2);
    }
    const plan = rf.plan, drawn = rf.drawn!;
    let left = this.refineQuota;
    const items: DrawItem[] = [];
    while (rf.cursor < plan.order.length && left > 0) {
      const t = plan.order[rf.cursor];
      const rem = plan.count[t] - drawn[t];
      if (rem <= 0) { rf.cursor++; continue; }
      const take = Math.min(rem, left);
      items.push({ tile: t, first: drawn[t], count: take, size: plan.size[t] });
      drawn[t] += take; left -= take;
      if (drawn[t] >= plan.count[t]) rf.cursor++;
    }
    if (items.length) {
      const timed = r.beginTimer();
      r.draw(back, items, this.uniforms());
      if (timed) {
        let n = 0;
        for (const it of items) n += it.count;
        r.endTimer((ms) => {
          // keep each refine step around 12 ms of GPU time so input stays responsive
          if (n >= this.refineQuota * 0.5) {
            const f = Math.min(1.5, Math.max(0.6, 12 / Math.max(ms, 0.5)));
            this.refineQuota = Math.min(20_000_000, Math.max(500_000, this.refineQuota * f));
          }
        });
      }
    }
    let total = 0, done = 0;
    for (const t of plan.order) { total += plan.count[t]; done += drawn[t]; }
    this.perf.refine = total ? done / total : 1;
    if (rf.cursor < plan.order.length) return false;
    // finished: swap in and read the id buffer for picking
    r.swapTargets();
    this.frontRefined = true;
    this.frontPlan = plan;
    this.refine = null;
    this.perf.points = total;
    this.takeSnapshot();
    return true;
  }

  private renderPartial() {
    const rect = this.partial!;
    this.partial = null;
    if (!this.frontRefined || !this.frontPlan) { this.needFull = true; return; }
    const r = this.renderer, front = r.targets![0];
    const x0 = Math.max(0, Math.floor(rect[0])), y0 = Math.max(0, Math.floor(rect[1]));
    const x1 = Math.min(front.w, Math.ceil(rect[2])), y1 = Math.min(front.h, Math.ceil(rect[3]));
    if (x1 <= x0 || y1 <= y0) return;
    const sc: [number, number, number, number] = [x0, y0, x1 - x0, y1 - y0];
    const plan = this.frontPlan;
    const items: DrawItem[] = [];
    for (const t of plan.order) {
      const b = this.tileScreenRect(t);
      if (b && (b[2] < x0 || b[0] > x1 || b[3] < y0 || b[1] > y1)) continue;
      items.push({ tile: t, first: 0, count: plan.count[t], size: plan.size[t] });
    }
    r.clear(front, sc);
    r.draw(front, items, this.uniforms(), sc);
  }

  /** Screen rectangle (GL px) of a tile's bbox, or null when it crosses the camera plane. */
  private tileScreenRect(t: number): [number, number, number, number] | null {
    const T = this.cloud!.tiles;
    return this.boxScreenRect([T.min[t * 3], T.min[t * 3 + 1], T.min[t * 3 + 2]], [T.max[t * 3], T.max[t * 3 + 1], T.max[t * 3 + 2]], 4 * this.scale);
  }

  private boxScreenRect(mn: number[], mx: number[], pad: number): [number, number, number, number] | null {
    const m = this.cam.viewProj, W = this.canvas.width, H = this.canvas.height;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let k = 0; k < 8; k++) {
      const x = k & 1 ? mx[0] : mn[0], y = k & 2 ? mx[1] : mn[1], z = k & 4 ? mx[2] : mn[2];
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];
      if (w <= 1e-6) return null;
      const sx = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w * 0.5 + 0.5) * W;
      const sy = ((m[1] * x + m[5] * y + m[9] * z + m[13]) / w * 0.5 + 0.5) * H;
      x0 = Math.min(x0, sx); x1 = Math.max(x1, sx); y0 = Math.min(y0, sy); y1 = Math.max(y1, sy);
    }
    return [x0 - pad, y0 - pad, x1 + pad, y1 + pad];
  }

  private addPartial(rect: [number, number, number, number] | null) {
    if (!rect) { this.needFull = true; return; }
    const p = this.partial;
    this.partial = p ? [Math.min(p[0], rect[0]), Math.min(p[1], rect[1]), Math.max(p[2], rect[2]), Math.max(p[3], rect[3])] : rect;
  }

  // ================================================================== picking
  private takeSnapshot() {
    const r = this.renderer, front: Target = r.targets![0];
    const version = this.cam.version;
    const view = new Float64Array(this.cam.view), viewProj = new Float64Array(this.cam.viewProj);
    r.readIds(front, (ids, _x, _y, w, h) => {
      if (version !== this.cam.version) return;
      this.snapshot = { ids, w, h, version, view, viewProj };
      this.updateHover();
    });
  }

  private validSnapshot(): Snapshot | null {
    const s = this.snapshot;
    return s && s.version === this.cam.version ? s : null;
  }

  private visiblePoint(i: number): boolean {
    const c = this.cloud!;
    if (i >= c.n) return false;
    if (c.flags[i] & (DELETED | HIDDEN)) return false;
    if (!this.classVisible[c.cls[i]]) return false;
    return true;
  }

  private localPos(i: number): number[] {
    const c = this.cloud!, t = tileOf(c, i), T = c.tiles, s = T.step[t];
    return [T.origin[t * 3] + c.pos[i * 3] * s, T.origin[t * 3 + 1] + c.pos[i * 3 + 1] * s, T.origin[t * 3 + 2] + c.pos[i * 3 + 2] * s];
  }

  private viewDepth(p: number[], view: Float64Array) {
    return -(view[2] * p[0] + view[6] * p[1] + view[10] * p[2] + view[14]);
  }

  /** Nearest visible point under a CSS pixel from a snapshot (searching outwards up to `radius` px). */
  private pickFromSnapshot(s: Snapshot, cx: number, cy: number, radius = 10): { index: number; p: number[]; depth: number } | null {
    const sc = s.w / Math.max(1, this.canvas.clientWidth);
    const x = Math.floor(cx * sc), y = s.h - 1 - Math.floor(cy * sc);
    const rings = [0, 1, 2, 3, 5, 8, 12, 16].map((r) => Math.round(r * sc)).filter((r, i, a) => r <= radius * sc && a.indexOf(r) === i);
    for (const r of rings) {
      let best = -1, bestD = Infinity;
      for (let yy = y - r; yy <= y + r; yy++) {
        if (yy < 0 || yy >= s.h) continue;
        for (let xx = x - r; xx <= x + r; xx++) {
          if (xx < 0 || xx >= s.w) continue;
          const id = s.ids[yy * s.w + xx];
          if (id === NONE || !this.visiblePoint(id)) continue;
          const p = this.localPos(id);
          const d = this.viewDepth(p, s.view);
          if (d > 0 && d < bestD) { bestD = d; best = id; }
        }
      }
      if (best >= 0) return { index: best, p: this.localPos(best), depth: bestD };
    }
    return null;
  }

  /** Point under the cursor: snapshot if valid, otherwise CPU ray pick. */
  pick(cx: number, cy: number, allowCpu = true): { index: number; p: number[]; depth: number } | null {
    if (!this.cloud) return null;
    const s = this.validSnapshot();
    if (s) return this.pickFromSnapshot(s, cx, cy);
    if (!allowCpu) return null;
    const { o, d } = this.cam.ray(cx, cy, this.canvas.clientWidth, this.canvas.clientHeight);
    const tol = (Math.max(3, this.view.pointSize * 2)) / this.cam.pxPerUnit(this.canvas.clientHeight);
    const hit = rayPick(this.cloud, o, d, tol, this.eligibility(false));
    return hit ? { index: hit.index, p: hit.p, depth: this.viewDepth(hit.p, this.cam.view) } : null;
  }

  private updateHover() {
    if (!this.cloud || !this.meta || !this.pointer.inside) { this.hoverPoint = null; this.ev.onHover?.(null); return; }
    const h = this.pick(this.pointer.x, this.pointer.y, false);
    this.hoverPoint = h;
    if (!h) { this.ev.onHover?.(null); return; }
    const c = this.meta.center;
    this.ev.onHover?.({ index: h.index, local: h.p as Vec3, world: [h.p[0] + c[0], h.p[1] + c[1], h.p[2] + c[2]], cls: this.cloud.cls[h.index] });
    if (this.tool === 'brush') this.overlayDirty = true;
  }

  /** Per-pixel view depth of the visible surface (top-down rows), built lazily from the snapshot. */
  private depthMap(s: Snapshot): Float32Array {
    if (s.depth) return s.depth;
    const out = new Float32Array(s.w * s.h).fill(Infinity);
    const c = this.cloud!;
    const T = c.tiles;
    let lastT = 0;
    for (let y = 0; y < s.h; y++) {
      const src = (s.h - 1 - y) * s.w, dst = y * s.w;
      for (let x = 0; x < s.w; x++) {
        const id = s.ids[src + x];
        if (id === NONE || id >= c.n) continue;
        // tiles are contiguous; most neighbours share a tile, so check the last one first
        let t = lastT;
        if (!(id >= T.start[t] && id < T.start[t] + T.count[t])) { t = tileOf(c, id); lastT = t; }
        const st = T.step[t];
        const px = T.origin[t * 3] + c.pos[id * 3] * st, py = T.origin[t * 3 + 1] + c.pos[id * 3 + 1] * st, pz = T.origin[t * 3 + 2] + c.pos[id * 3 + 2] * st;
        const v = s.view;
        out[dst + x] = -(v[2] * px + v[6] * py + v[10] * pz + v[14]);
      }
    }
    s.depth = out;
    return out;
  }

  // ================================================================== edits
  /** Which points tools may touch: shown classes, not locked, inside the clip box. */
  eligibility(_write: boolean, includeHidden = false): Eligibility {
    return {
      classVisible: this.classVisible.slice(), locked: this.locked.slice(),
      onlyClass: -1, includeHidden,
      clipMin: this.clip.enabled ? [...this.clip.min] : null, clipMax: this.clip.enabled ? [...this.clip.max] : null,
    };
  }

  private allTiles(): number[] {
    const c = this.cloud!;
    const out: number[] = [];
    for (let t = 0; t < c.tiles.nTiles; t++) if (c.tiles.count[t]) out.push(t);
    return out;
  }

  private tilesWithSelection(): number[] {
    const c = this.cloud!;
    const out: number[] = [];
    for (let t = 0; t < c.tiles.nTiles; t++) if (c.stats[t * STATS + ST_SELECTED] > 0) out.push(t);
    return out;
  }

  private async runOp<T>(label: string, fn: () => Promise<T>): Promise<T | undefined> {
    if (this.busy) { this.ev.onMessage?.(`Busy (${this.busy}) — try again in a moment.`); return undefined; }
    if (!this.cloud || !this.pool) return undefined;
    this.busy = label;
    this.ev.onBusy?.(label);
    try { return await fn(); }
    catch (err) { this.ev.onMessage?.(`${label} failed: ${(err as Error).message}`, 'error'); return undefined; }
    finally { this.busy = null; this.ev.onBusy?.(null); }
  }

  /** Bookkeeping after points changed: GPU upload, stats, autosave, redraw. */
  private afterChange(tiles: number[], persistent: boolean, redraw: 'full' | 'none' = 'full') {
    for (const t of tiles) this.gpuDirty.add(t);
    if (persistent) this.autosave?.mark(tiles);
    if (tiles.length) this.statsDirty = true;
    if (tiles.length && redraw === 'full') this.needFull = true;
  }

  /** Apply over all tiles in the workers. */
  private async applyAll(pred: Pred, act: Action, elig: Eligibility, undoLabel: string | null, tiles?: number[]) {
    const res = await this.pool!.apply(this.cloud!, tiles ?? this.allTiles(), pred, act, elig, !!undoLabel);
    if (undoLabel && res.undo.length) { this.undo.push(undoLabel, res.undo); this.emitUndo(); }
    this.afterChange(res.changedTiles, act.a !== 'select');
    return res;
  }

  private clearSel(): number[] {
    const tiles = clearSelection(this.cloud!, this.tilesWithSelection());
    this.afterChange(tiles, false);
    return tiles;
  }

  async select(pred: Pred, mode: SelMode, label = 'Select') {
    return this.runOp(label, async () => {
      if (mode === 'replace') this.clearSel();
      const r = await this.applyAll(pred, { a: 'select', mode: mode === 'remove' ? 'remove' : 'add' }, this.eligibility(false), null);
      return r.matched;
    });
  }

  clearSelection() { if (this.cloud && !this.busy) this.clearSel(); }
  selectAll() { return this.select({ t: 'all' }, 'add', 'Select all'); }
  selectClass(id: number, mode: SelMode = 'replace') { return this.select({ t: 'class', id }, mode, 'Select class'); }
  invertSelection() {
    return this.runOp('Invert selection', async () => {
      await this.applyAll({ t: 'all' }, { a: 'select', mode: 'toggle' }, this.eligibility(false), null);
    });
  }

  assignSelected(id: number) {
    if (id > this.maxClassId) { this.ev.onMessage?.(`Class ${id} exceeds the maximum ${this.maxClassId} for this file's point format.`, 'error'); return; }
    if (this.locked[id]) { this.ev.onMessage?.('That class is locked.', 'error'); return; }
    return this.runOp('Assign class', async () => {
      const sel = this.tilesWithSelection();
      if (!sel.length) { this.ev.onMessage?.('Nothing selected.'); return; }
      const r = await this.applyAll({ t: 'selected' }, { a: 'class', id }, this.eligibility(true), `Assign class ${id}`, sel);
      this.clearSel();
      this.ev.onMessage?.(`${r.changed.toLocaleString()} points → class ${id}`);
    });
  }

  private flagSelected(bit: number, on: boolean, label: string) {
    return this.runOp(label, async () => {
      const sel = this.tilesWithSelection();
      if (!sel.length) { this.ev.onMessage?.('Nothing selected.'); return; }
      const r = await this.applyAll({ t: 'selected' }, { a: 'flag', bit, on }, this.eligibility(true), label, sel);
      this.clearSel();
      this.ev.onMessage?.(`${label}: ${r.changed.toLocaleString()} points`);
    });
  }

  hideSelected() { return this.flagSelected(HIDDEN, true, 'Hide'); }
  deleteSelected() { return this.flagSelected(DELETED, true, 'Delete'); }
  isolateSelected() {
    return this.runOp('Isolate', async () => {
      if (!this.tilesWithSelection().length) { this.ev.onMessage?.('Nothing selected.'); return; }
      await this.applyAll({ t: 'unselected' }, { a: 'flag', bit: HIDDEN, on: true }, this.eligibility(true), 'Isolate');
    });
  }
  unhideAll() {
    return this.runOp('Show hidden', async () => {
      // every hidden point, whatever class visibility, locks or clip box say
      const elig = this.eligibility(false, true);
      elig.classVisible.fill(1); elig.locked.fill(0); elig.clipMin = null; elig.clipMax = null;
      const r = await this.applyAll({ t: 'all' }, { a: 'flag', bit: HIDDEN, on: false }, elig, 'Show hidden');
      this.ev.onMessage?.(`${r.changed.toLocaleString()} points shown again`);
    });
  }

  doUndo() { this.history('undo'); }
  doRedo() { this.history('redo'); }
  private history(kind: 'undo' | 'redo') {
    if (!this.cloud || this.busy || this.stroke) return;
    const r = kind === 'undo' ? this.undo.undo(this.cloud) : this.undo.redo(this.cloud);
    if (!r) return;
    this.afterChange(r.tiles, true);
    this.emitUndo();
    this.ev.onMessage?.(`${kind === 'undo' ? 'Undid' : 'Redid'}: ${r.label}`);
  }

  private emitUndo() {
    this.ev.onUndo?.({ canUndo: this.undo.canUndo, canRedo: this.undo.canRedo, undoLabel: this.undo.nextUndo, redoLabel: this.undo.nextRedo });
  }

  private emitStats(now: number) {
    const c = this.cloud!;
    this.statsDirty = false;
    this.lastStats = now;
    const counts = new Float64Array(256);
    let sel = 0, hid = 0, del = 0;
    for (let t = 0; t < c.tiles.nTiles; t++) {
      const o = t * STATS;
      for (let k = 0; k < 256; k++) counts[k] += c.stats[o + k];
      sel += c.stats[o + ST_SELECTED]; hid += c.stats[o + ST_HIDDEN]; del += c.stats[o + ST_DELETED];
    }
    this.ev.onStats?.({ classCounts: counts, selected: sel, hidden: hid, deleted: del, total: c.n });
  }

  /** Fit the clip box to the selection's bounds (plus a margin). */
  clipToSelection(margin = 0.1) {
    const c = this.cloud;
    if (!c) return;
    const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
    const T = c.tiles;
    for (const t of this.tilesWithSelection()) {
      const a = T.start[t], b = a + T.count[t], s = T.step[t];
      for (let i = a; i < b; i++) {
        if (!(c.flags[i] & SELECTED) || (c.flags[i] & DELETED)) continue;
        for (let k = 0; k < 3; k++) {
          const v = T.origin[t * 3 + k] + c.pos[i * 3 + k] * s;
          if (v < mn[k]) mn[k] = v; if (v > mx[k]) mx[k] = v;
        }
      }
    }
    if (!isFinite(mn[0])) { this.ev.onMessage?.('Nothing selected.'); return; }
    this.clip = { enabled: true, min: mn.map((v) => v - margin) as Vec3, max: mx.map((v) => v + margin) as Vec3 };
    this.ev.onClip?.(this.clip);
    this.overlayDirty = true;
    this.invalidate();
  }

  // ------------------------------------------------------------------ plane tools
  private async planeClick(cx: number, cy: number, mode: SelMode) {
    const hit = this.pick(cx, cy);
    if (!hit) { this.ev.onMessage?.('No point under the cursor.'); return; }
    await this.runOp('Fit plane', async () => {
      const thr = this.tools.planeTol;
      const elig = this.eligibility(false);
      const fit = await this.pool!.any<{ plane: (Plane & { inliers: number }) | null; sample: number }>({
        kind: 'planeFit', p: hit.p, r: Math.max(0.25, thr * 15), thr, elig,
      });
      if (!fit.plane || fit.plane.inliers < 20) { this.ev.onMessage?.('No plane found around that point.'); return; }
      this.lastPatch = { plane: fit.plane, seed: hit.p, mode };
      await this.applyPatch(fit.plane, hit.p, this.tools.planeConnected, mode);
    });
  }

  private async applyPatch(plane: Plane, seed: number[], connected: boolean, mode: SelMode) {
    const thr = this.tools.planeTol;
    const elig = this.eligibility(false);
    const patch = await this.pool!.any<PatchResult | null>({
      kind: 'planePatch', plane, thr, seed, elig, connected, cell: Math.max(0.05, thr * 2.5),
    });
    if (!patch) { this.ev.onMessage?.('No planar patch at that point.'); return; }
    if (mode === 'replace') this.clearSel();
    const r = await this.applyAll({ t: 'plane', n: plane.n, d: plane.d, thr, mask: patch.mask },
      { a: 'select', mode: mode === 'remove' ? 'remove' : 'add' }, elig, null);
    this.ev.onPlane?.({ area: patch.area, normal: plane.n, connected });
    this.ev.onMessage?.(`Plane: ${r.matched.toLocaleString()} points, ${patch.area.toFixed(1)} m²${connected ? '' : ' (all coplanar)'}`);
  }

  /** Re-run the last plane pick, e.g. with "expand to coplanar" or a new tolerance. */
  replanePatch(connected: boolean) {
    const lp = this.lastPatch;
    if (!lp) return;
    return this.runOp('Plane patch', () => this.applyPatch(lp.plane, lp.seed, connected, 'replace'));
  }

  /** Server-detected structure planes: select / hide / show / classify their points. */
  structureAction(p: DetectedPlane, action: 'select' | 'add' | 'hide' | 'show' | 'class', classId?: number) {
    const pred: Pred = { t: 'plane', n: p.normal, d: p.d, thr: p.thickness, mask: decodeMask(p) };
    const label = `${p.kind} #${p.id}`;
    return this.runOp(label, async () => {
      if (action === 'select' || action === 'add') {
        if (action === 'select') this.clearSel();
        const r = await this.applyAll(pred, { a: 'select', mode: 'add' }, this.eligibility(false), null);
        this.ev.onMessage?.(`${label}: ${r.matched.toLocaleString()} points selected`);
      } else if (action === 'hide' || action === 'show') {
        const r = await this.applyAll(pred, { a: 'flag', bit: HIDDEN, on: action === 'hide' }, this.eligibility(true, action === 'show'), `${action === 'hide' ? 'Hide' : 'Show'} ${label}`);
        this.ev.onMessage?.(`${label}: ${r.changed.toLocaleString()} points ${action === 'hide' ? 'hidden' : 'shown'}`);
      } else if (classId !== undefined) {
        if (classId > this.maxClassId) { this.ev.onMessage?.(`Class ${classId} exceeds the maximum ${this.maxClassId}.`, 'error'); return; }
        const r = await this.applyAll(pred, { a: 'class', id: classId }, this.eligibility(true), `Classify ${label}`);
        this.ev.onMessage?.(`${label}: ${r.changed.toLocaleString()} points → class ${classId}`);
      }
    });
  }

  // ------------------------------------------------------------------ cleaning
  /** Load a per-point byte feature file from the cache into shared memory and hand it to the workers. */
  async loadFeature(name: string, file: string): Promise<Uint8Array | null> {
    const c = this.cloud, sid = this.sceneId;
    if (!c || !sid || !this.pool) return null;
    const arr = new Uint8Array(new SharedArrayBuffer(Math.max(c.n, 4)), 0, c.n);
    await fetchInto(api.dataUrl(sid, file), arr, 0);
    if (this.cloud !== c) return null;   // scene changed meanwhile
    c.feat = { ...(c.feat ?? {}), [name]: arr };
    await this.pool.setFeature(name, arr);
    return arr;
  }

  hasFeature(name: string) { return !!this.cloud?.feat?.[name]; }

  /** Select points whose feature code lies in [min, max]. */
  selectFeature(name: string, min: number, max: number, mode: SelMode, label: string) {
    if (!this.hasFeature(name)) { this.ev.onMessage?.('Run the analysis first.', 'error'); return; }
    return this.select({ t: 'feature', name, min, max }, mode, label);
  }

  /** Select everything outside the clip box (the clip itself is ignored for eligibility here). */
  selectOutsideClip(mode: SelMode) {
    if (!this.clip.enabled) { this.ev.onMessage?.('Turn the clip box on first.'); return; }
    const box = { min: [...this.clip.min], max: [...this.clip.max] };
    return this.runOp('Select outside box', async () => {
      if (mode === 'replace') this.clearSel();
      const elig = this.eligibility(false);
      elig.clipMin = null; elig.clipMax = null;
      const r = await this.applyAll({ t: 'box', min: box.min, max: box.max, outside: true }, { a: 'select', mode: mode === 'remove' ? 'remove' : 'add' }, elig, null);
      this.ev.onMessage?.(`${r.matched.toLocaleString()} points outside the box selected — check them, then Delete`);
    });
  }

  /**
   * Select points beyond a detected plane, inside its footprint: above a ceiling, below a floor, or behind a
   * wall as seen from the camera. Catches through-ceiling returns, reflections and points seen through openings.
   */
  selectBeyond(p: DetectedPlane, mode: SelMode, margin = 0.05) {
    let side: number;
    if (p.kind === 'floor' || p.kind === 'ceiling') side = -1;   // normals point into the room
    else {
      const e = this.cam.eye;
      side = p.normal[0] * e[0] + p.normal[1] * e[1] + p.normal[2] * e[2] + p.d >= 0 ? -1 : 1;
    }
    const pred: Pred = { t: 'beyond', n: p.normal, d: p.d, side, margin: Math.max(margin, p.thickness * 1.5), mask: decodeMask(p) };
    const what = p.kind === 'ceiling' ? 'above' : p.kind === 'floor' ? 'below' : 'behind';
    return this.runOp('Select beyond plane', async () => {
      if (mode === 'replace') this.clearSel();
      const r = await this.applyAll(pred, { a: 'select', mode: mode === 'remove' ? 'remove' : 'add' }, this.eligibility(false), null);
      this.ev.onMessage?.(`${r.matched.toLocaleString()} points ${what} ${p.kind} #${p.id}`);
    });
  }

  // ------------------------------------------------------------------ cluster
  private async clusterClick(cx: number, cy: number, mode: SelMode) {
    const hit = this.pick(cx, cy);
    if (!hit) { this.ev.onMessage?.('No point under the cursor.'); return; }
    await this.runOp('Cluster', async () => {
      if (mode === 'replace') this.clearSel();
      const m = this.meta!;
      const origin = m.bbox_min.map((v) => v - 1);
      const r = await this.pool!.any<ClusterResult>({
        kind: 'cluster', seed: hit.p, voxel: this.tools.clusterVoxel, elig: this.eligibility(false), origin,
        maxVoxels: 1_500_000, mode: mode === 'remove' ? 'remove' : 'add',
      });
      if (r.limitHit) {
        this.ev.onMessage?.('The cluster keeps growing (it is connected to the floor or walls). Hide or lock those classes first, or lower the gap.', 'error');
        return;
      }
      this.afterChange(r.changedTiles, false);
      this.ev.onMessage?.(`Cluster: ${r.matched.toLocaleString()} points`);
    });
  }

  // ------------------------------------------------------------------ brush
  private brushAction(button: number, ctrl: boolean): { action: Action; label: string } | null {
    const m = this.tools.brushMode;
    const erase = button === 2 || ctrl;
    if (m === 'paint') {
      if (this.locked[this.activeClass]) { this.ev.onMessage?.('The active class is locked.', 'error'); return null; }
      if (this.activeClass > this.maxClassId) { this.ev.onMessage?.(`Class ${this.activeClass} exceeds ${this.maxClassId}.`, 'error'); return null; }
      return { action: { a: 'class', id: this.activeClass }, label: `Paint class ${this.activeClass}` };
    }
    if (m === 'select' || m === 'unselect') return { action: { a: 'select', mode: (m === 'unselect') !== erase ? 'remove' : 'add' }, label: 'Brush select' };
    if (m === 'hide') return { action: { a: 'flag', bit: HIDDEN, on: true }, label: 'Brush hide' };
    return { action: { a: 'flag', bit: DELETED, on: true }, label: 'Brush delete' };
  }

  private brushStep() {
    const pb = this.pendingBrush!;
    this.pendingBrush = null;
    const st = this.stroke;
    if (!st || !this.cloud) return;
    const hit = st.snap ? this.pickFromSnapshot(st.snap, pb.x, pb.y, 16) : this.pick(pb.x, pb.y);
    if (!hit) { st.last = null; return; }
    const r = this.tools.brushRadius;
    const pred: Pred = st.last ? { t: 'capsule', a: st.last, b: hit.p, r } : { t: 'sphere', c: hit.p, r };
    st.last = hit.p;
    const elig = this.eligibility(st.action.a !== 'select');
    elig.onlyClass = this.tools.onlyClass;
    const c = this.cloud;
    const cand: number[] = [];
    for (let t = 0; t < c.tiles.nTiles; t++) if (tileMayMatch(c, t, pred, elig)) cand.push(t);
    const res = applyTiles(c, cand, pred, st.action, elig, st.action.a === 'select' ? undefined : st.undo);
    if (!res.changedTiles.length) return;
    for (const t of res.changedTiles) st.tiles.add(t);
    this.afterChange(res.changedTiles, st.action.a !== 'select', 'none');
    // redraw only the screen area around the brush
    const pad = 8 * this.scale + 2;
    const b = pred.t === 'capsule'
      ? { min: pred.a.map((v, k) => Math.min(v, pred.b[k]) - r), max: pred.a.map((v, k) => Math.max(v, pred.b[k]) + r) }
      : { min: hit.p.map((v) => v - r), max: hit.p.map((v) => v + r) };
    this.addPartial(this.boxScreenRect(b.min, b.max, pad));
  }

  private endStroke() {
    const st = this.stroke;
    if (!st) return;
    this.stroke = null;
    if (st.action.a !== 'select' && st.undo.size) { this.undo.push(st.label, [...st.undo.values()]); this.emitUndo(); }
    // the visible surface changed: redraw fully so the id snapshot is refreshed after the refine
    if (st.tiles.size) this.needFull = true;
  }

  // ------------------------------------------------------------------ screen-space selection
  private async polygonSelect(polyCss: number[], mode: SelMode) {
    if (polyCss.length < 6) return;
    const sc = this.scale;
    const poly = Float64Array.from(polyCss, (v) => v * sc);
    const W = this.canvas.width, H = this.canvas.height;
    const pred: Pred = { t: 'polygon', m: new Float64Array(this.cam.viewProj), w: W, h: H, poly };
    if (this.tools.visibleOnly) {
      const s = this.validSnapshot();
      if (s) {
        pred.depth = { map: this.depthMap(s), w: s.w, h: s.h, view: new Float64Array(s.view), rel: 0.01, abs: Math.max(0.02, this.tools.planeTol) };
      } else this.ev.onMessage?.('View not settled yet — selected through occluded points too.');
    }
    // only tiles in front of the camera whose screen box overlaps the polygon's
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let k = 0; k < poly.length; k += 2) { x0 = Math.min(x0, poly[k]); x1 = Math.max(x1, poly[k]); y0 = Math.min(y0, H - poly[k + 1]); y1 = Math.max(y1, H - poly[k + 1]); }
    const T = this.cloud!.tiles;
    const tiles: number[] = [];
    for (let t = 0; t < T.nTiles; t++) {
      if (!T.count[t]) continue;
      const b = this.tileScreenRect(t);
      if (b && (b[2] < x0 || b[0] > x1 || b[3] < y0 || b[1] > y1)) continue;
      tiles.push(t);
    }
    await this.runOp('Select', async () => {
      if (mode === 'replace') this.clearSel();
      const r = await this.applyAll(pred, { a: 'select', mode: mode === 'remove' ? 'remove' : 'add' }, this.eligibility(false), null, tiles);
      this.ev.onMessage?.(`${r.matched.toLocaleString()} points ${mode === 'remove' ? 'deselected' : 'selected'}`);
    });
  }

  // ================================================================== input
  private selMode(e: { shiftKey: boolean; ctrlKey: boolean; metaKey: boolean; altKey: boolean }): SelMode {
    if (e.ctrlKey || e.metaKey || e.altKey) return 'remove';
    if (e.shiftKey) return 'add';
    return 'replace';
  }

  private bindInput() {
    const cv = this.canvas;
    cv.addEventListener('contextmenu', (e) => e.preventDefault());
    window.addEventListener('blur', () => { this.fly.clear(); this.spaceHeld = false; this.flyFast = false; });
    cv.addEventListener('pointerdown', (e) => this.onDown(e));
    cv.addEventListener('pointermove', (e) => this.onMove(e));
    cv.addEventListener('pointerup', (e) => this.onUp(e));
    cv.addEventListener('pointercancel', (e) => this.onUp(e));
    cv.addEventListener('pointerleave', () => { this.pointer.inside = false; this.hoverPoint = null; this.ev.onHover?.(null); this.overlayDirty = true; });
    cv.addEventListener('pointerenter', () => { this.pointer.inside = true; });
    cv.addEventListener('wheel', (e) => this.onWheel(e), { passive: false });
    cv.addEventListener('dblclick', (e) => this.onDblClick(e));
  }

  private local(e: MouseEvent) {
    const r = this.canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }

  private onDown(e: PointerEvent) {
    if (!this.cloud) return;
    const { x, y } = this.local(e);
    this.canvas.setPointerCapture(e.pointerId);
    this.pointer = { x, y, inside: true };
    const nav = this.tool === 'navigate' || this.spaceHeld;
    if (e.button === 1 || (e.button === 2 && e.shiftKey) || (nav && e.button === 0 && e.shiftKey)) {
      this.gesture = { kind: 'pan', x, y, button: e.button, depth: this.depthUnder(x, y) }; return;
    }
    if (e.button === 2 || (nav && e.button === 0)) {
      this.gesture = { kind: 'orbit', x, y, button: e.button };
      this.canvas.style.cursor = 'grabbing';
      return;
    }
    if (e.button !== 0) return;
    const mode = this.selMode(e);
    switch (this.tool) {
      case 'brush': {
        if (this.busy) { this.ev.onMessage?.(`Busy (${this.busy})`); return; }
        const ba = this.brushAction(0, e.ctrlKey || e.metaKey);
        if (!ba) return;
        this.stroke = { undo: new Map(), last: null, snap: this.validSnapshot(), action: ba.action, label: ba.label, tiles: new Set() };
        this.gesture = { kind: 'brush', button: 0 };
        this.pendingBrush = { x, y };
        return;
      }
      case 'lasso': this.gesture = { kind: 'lasso', pts: [x, y], mode }; return;
      case 'rect': this.gesture = { kind: 'rect', x0: x, y0: y, x1: x, y1: y, mode }; return;
      case 'polygon': {
        const p = this.polygon;
        const first = p.length >= 3 ? this.toScreen(p[0]) : null;
        if (first && Math.hypot(first[0] - x, first[1] - y) < 8) { this.finishPolygon(mode); return; }
        p.push(this.anchor(x, y));
        this.overlayDirty = true;
        return;
      }
      case 'plane': void this.planeClick(x, y, mode); return;
      case 'cluster': void this.clusterClick(x, y, mode); return;
    }
  }

  private onMove(e: PointerEvent) {
    const { x, y } = this.local(e);
    const px = this.pointer.x, py = this.pointer.y;
    this.pointer = { x, y, inside: true };
    const g = this.gesture;
    if (g?.kind === 'orbit') {
      this.cam.yaw -= (x - px) * 0.006;
      this.cam.pitch += (y - py) * 0.006;
      this.cam.update();
      this.cameraChanged();
      return;
    }
    if (g?.kind === 'pan') {
      const h = this.canvas.clientHeight;
      // grab-and-drag: scale by the depth of the grabbed point so it stays under the cursor
      const k = (2 * Math.tan(this.cam.fovY / 2) * g.depth) / h;
      const v = this.cam.view;
      const right: Vec3 = [v[0], v[4], v[8]], up: Vec3 = [v[1], v[5], v[9]];
      this.cam.target = v3.add(this.cam.target, v3.add(v3.scale(right, -(x - px) * k), v3.scale(up, (y - py) * k)));
      this.cam.update();
      this.cameraChanged();
      return;
    }
    if (g?.kind === 'brush') { this.pendingBrush = { x, y }; this.overlayDirty = true; this.hoverAt(); return; }
    if (g?.kind === 'lasso') {
      const n = g.pts.length;
      if (Math.hypot(g.pts[n - 2] - x, g.pts[n - 1] - y) > 3) g.pts.push(x, y);
      this.overlayDirty = true;
      return;
    }
    if (g?.kind === 'rect') { g.x1 = x; g.y1 = y; this.overlayDirty = true; return; }
    if (this.tool === 'polygon' && this.polygon.length) this.overlayDirty = true;
    this.hoverAt();
  }

  private hoverRaf = 0;
  private hoverAt() {
    if (this.hoverRaf) return;
    this.hoverRaf = requestAnimationFrame(() => { this.hoverRaf = 0; this.updateHover(); if (this.tool === 'brush') this.overlayDirty = true; });
  }

  private onUp(e: PointerEvent) {
    const g = this.gesture;
    this.gesture = null;
    try { this.canvas.releasePointerCapture(e.pointerId); } catch { /* not captured */ }
    this.canvas.style.cursor = this.tool === 'navigate' ? 'grab' : 'crosshair';
    if (!g) return;
    if (g.kind === 'brush') { if (this.pendingBrush) this.brushStep(); this.endStroke(); }
    else if (g.kind === 'lasso') { void this.polygonSelect(g.pts, g.mode); this.overlayDirty = true; }
    else if (g.kind === 'rect') {
      const { x0, y0, x1, y1 } = g;
      this.overlayDirty = true;
      if (Math.abs(x1 - x0) > 2 && Math.abs(y1 - y0) > 2) void this.polygonSelect([x0, y0, x1, y0, x1, y1, x0, y1], g.mode);
    } else if (g.kind === 'orbit' || g.kind === 'pan') this.updateHover();
  }

  private onWheel(e: WheelEvent) {
    e.preventDefault();
    if (!this.cloud) return;
    const { x, y } = this.local(e);
    if (this.tool === 'brush' && (e.ctrlKey || e.altKey)) {
      const f = Math.exp(-e.deltaY * 0.0015);
      this.setTools({ brushRadius: Math.min(5, Math.max(0.01, this.tools.brushRadius * f)) });
      this.ev.onMessage?.(`Brush radius ${(this.tools.brushRadius * 100).toFixed(0)} cm`);
      return;
    }
    const dy = e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY;
    // Move the eye along the ray under the cursor by a fraction of the distance to the surface there.
    // The step never shrinks below minDepth's share, so zooming keeps going (and can pass through a
    // surface) instead of stalling at the pivot; the view direction stays the same.
    const frac = 1 - Math.exp(dy * 0.0012);           // > 0 zooms in
    const eye = this.cam.eye;
    const fwd = v3.norm(v3.sub(this.cam.target, eye));
    const { d: ray } = this.cam.ray(x, y, this.canvas.clientWidth, this.canvas.clientHeight);
    const hit = this.pick(x, y, false);
    // floor on the step so approaching a surface never crawls (~17 cm per notch, more in big scenes)
    const minDepth = Math.max(1.5, this.cam.sceneRadius * 0.05);
    const surface = hit ? v3.dist(eye, hit.p as Vec3) : this.cam.distance / Math.max(0.2, v3.dot(ray, fwd));
    const step = frac * Math.max(surface, minDepth);
    const newEye = v3.add(eye, v3.scale(ray, step));
    // keep the orbit pivot at the depth of what is under the cursor (or a short way ahead)
    let pivot = hit ? v3.dot(v3.sub(hit.p as Vec3, newEye), fwd) : this.cam.distance - step * v3.dot(ray, fwd);
    if (!(pivot > 0.05)) pivot = minDepth;
    this.cam.distance = pivot;
    this.cam.target = v3.add(newEye, v3.scale(fwd, pivot));
    this.cam.update();
    this.cameraChanged();
  }

  /** Distance along the view direction to the point under the cursor (orbit distance if none). */
  private depthUnder(x: number, y: number): number {
    const hit = this.pick(x, y, false);
    if (!hit) return this.cam.distance;
    const eye = this.cam.eye, fwd = v3.norm(v3.sub(this.cam.target, eye));
    const d = v3.dot(v3.sub(hit.p as Vec3, eye), fwd);
    return d > 0.01 ? d : this.cam.distance;
  }

  /** Arrow keys: fly forward/back and strafe at constant speed (Shift = 4x), keeping the view direction. */
  private flyStep(dt: number) {
    if (!(dt > 0) || dt > 100) dt = 16;
    const speed = Math.max(1.5, this.cam.sceneRadius * 0.08) * (this.flyFast ? 4 : 1); // m/s
    const v = this.cam.view;
    const right: Vec3 = [v[0], v[4], v[8]];
    const fwd: Vec3 = [-v[2], -v[6], -v[10]];
    let mv: Vec3 = [0, 0, 0];
    if (this.fly.has('ArrowUp')) mv = v3.add(mv, fwd);
    if (this.fly.has('ArrowDown')) mv = v3.sub(mv, fwd);
    if (this.fly.has('ArrowRight')) mv = v3.add(mv, right);
    if (this.fly.has('ArrowLeft')) mv = v3.sub(mv, right);
    if (v3.len(mv) < 1e-9) return;
    this.cam.target = v3.add(this.cam.target, v3.scale(v3.norm(mv), (speed * dt) / 1000));
    this.cam.update();
    this.cameraChanged();
  }

  private onDblClick(e: MouseEvent) {
    if (!this.cloud) return;
    if (this.tool === 'polygon') { this.finishPolygon(this.selMode(e)); return; }
    const { x, y } = this.local(e);
    const hit = this.pick(x, y);
    if (!hit) return;
    // keep the eye where it is, orbit around the new point
    const eye = this.cam.eye;
    const d = v3.sub(eye, hit.p as Vec3);
    this.cam.target = hit.p as Vec3;
    this.cam.distance = Math.max(0.05, v3.len(d));
    this.cam.yaw = Math.atan2(d[1], d[0]);
    this.cam.pitch = Math.asin(Math.max(-1, Math.min(1, d[2] / this.cam.distance)));
    this.cam.update();
    this.cameraChanged();
  }

  /** 3D anchor for a screen click: the point under the cursor, or a point on the ray at the pivot depth. */
  private anchor(x: number, y: number): number[] {
    const hit = this.pick(x, y);
    if (hit) return hit.p;
    const { o, d } = this.cam.ray(x, y, this.canvas.clientWidth, this.canvas.clientHeight);
    const eye = this.cam.eye, fwd = v3.norm(v3.sub(this.cam.target, eye));
    const t = this.cam.distance / Math.max(0.2, v3.dot(d, fwd));
    return v3.add(o, v3.scale(d, t));
  }

  /** The polygon is selected through the view at the moment it is closed. */
  private finishPolygon(mode: SelMode) {
    const p = this.polygon;
    this.overlayDirty = true;
    const scr = p.map((q) => this.toScreen(q));
    if (scr.some((q) => !q)) {
      this.ev.onMessage?.('Some polygon corners are behind the camera — turn back so all of them are in front, then close it.', 'error');
      return;
    }
    this.polygon = [];
    // a double-click adds the same vertex twice; drop near-duplicates
    const clean: number[] = [];
    for (const q of scr as [number, number][]) {
      const n = clean.length;
      if (n && Math.hypot(clean[n - 2] - q[0], clean[n - 1] - q[1]) < 2) continue;
      clean.push(q[0], q[1]);
    }
    if (clean.length >= 6) void this.polygonSelect(clean, mode);
  }

  /** Keys the engine handles itself (called by the app's global key handler). Returns true if used. */
  key(e: KeyboardEvent, down: boolean): boolean {
    if (e.code === 'Space') { this.spaceHeld = down; this.canvas.style.cursor = down ? 'grab' : this.tool === 'navigate' ? 'grab' : 'crosshair'; return true; }
    if (e.key === 'Shift') this.flyFast = down;
    if (e.key.startsWith('Arrow')) {
      if (down) this.fly.add(e.key); else this.fly.delete(e.key);
      this.flyFast = e.shiftKey;
      return true;
    }
    if (!down) return false;
    if (this.tool === 'polygon' && this.polygon.length) {
      if (e.key === 'Enter') { this.finishPolygon(this.selMode(e)); return true; }
      if (e.key === 'Escape') { this.polygon = []; this.overlayDirty = true; return true; }
      if (e.key === 'Backspace') { this.polygon.pop(); this.overlayDirty = true; return true; }
    }
    if (this.tool === 'brush' && (e.key === '[' || e.key === ']')) {
      const f = e.key === ']' ? 1.25 : 0.8;
      this.setTools({ brushRadius: Math.min(5, Math.max(0.01, this.tools.brushRadius * f)) });
      return true;
    }
    return false;
  }

  // ================================================================== overlay
  private drawOverlay() {
    this.overlayDirty = false;
    const ctx = this.overlay;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.lineWidth = 1.5;
    const g = this.gesture;
    if (this.clip.enabled && this.cloud) this.drawBox(ctx, this.clip.min, this.clip.max);
    if (g?.kind === 'lasso' && g.pts.length >= 4) {
      ctx.strokeStyle = '#ffd21a'; ctx.fillStyle = 'rgba(255,210,26,0.08)';
      ctx.beginPath(); ctx.moveTo(g.pts[0], g.pts[1]);
      for (let k = 2; k < g.pts.length; k += 2) ctx.lineTo(g.pts[k], g.pts[k + 1]);
      ctx.closePath(); ctx.fill(); ctx.stroke();
    }
    if (g?.kind === 'rect') {
      ctx.strokeStyle = '#ffd21a'; ctx.fillStyle = 'rgba(255,210,26,0.08)';
      ctx.fillRect(g.x0, g.y0, g.x1 - g.x0, g.y1 - g.y0); ctx.strokeRect(g.x0, g.y0, g.x1 - g.x0, g.y1 - g.y0);
    }
    if (this.tool === 'polygon' && this.polygon.length) {
      // re-projected every frame: the corners stay on the points that were clicked
      const scr = this.polygon.map((q) => this.toScreen(q));
      ctx.strokeStyle = '#ffd21a'; ctx.fillStyle = '#ffd21a';
      ctx.beginPath();
      let started = false;
      for (const q of scr) {
        if (!q) { started = false; continue; }
        if (started) ctx.lineTo(q[0], q[1]); else { ctx.moveTo(q[0], q[1]); started = true; }
      }
      const last = scr[scr.length - 1];
      if (last && this.pointer.inside && !this.gesture) ctx.lineTo(this.pointer.x, this.pointer.y);
      ctx.stroke();
      for (const q of scr) if (q) ctx.fillRect(q[0] - 2.5, q[1] - 2.5, 5, 5);
      const first = scr[0];
      if (first && scr.length >= 3) { ctx.strokeRect(first[0] - 5, first[1] - 5, 10, 10); }
    }
    if (this.tool === 'brush' && this.pointer.inside) {
      const depth = this.hoverPoint?.depth ?? this.cam.distance;
      const rPx = (this.tools.brushRadius * this.cam.pxPerUnit(this.canvas.clientHeight)) / Math.max(depth, 1e-3);
      const colors = { paint: '#ffffff', select: '#ffd21a', unselect: '#ffd21a', hide: '#8ab4ff', delete: '#ff5a4a' };
      ctx.strokeStyle = colors[this.tools.brushMode];
      ctx.setLineDash(this.hoverPoint ? [] : [4, 4]);
      ctx.beginPath(); ctx.arc(this.pointer.x, this.pointer.y, Math.max(2, rPx), 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);
    }
    if (g?.kind === 'orbit' && this.cloud) {
      const p = this.toScreen(this.cam.target);
      if (p) { ctx.fillStyle = 'rgba(255,255,255,0.8)'; ctx.beginPath(); ctx.arc(p[0], p[1], 3, 0, Math.PI * 2); ctx.fill(); }
    }
  }

  private toScreen(p: number[]): [number, number] | null {
    const m = this.cam.viewProj;
    const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    if (w <= 1e-6) return null;
    const x = ((m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w * 0.5 + 0.5) * this.canvas.clientWidth;
    const y = (0.5 - (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w * 0.5) * this.canvas.clientHeight;
    return [x, y];
  }

  private drawBox(ctx: CanvasRenderingContext2D, mn: number[], mx: number[]) {
    const corner = (k: number) => [k & 1 ? mx[0] : mn[0], k & 2 ? mx[1] : mn[1], k & 4 ? mx[2] : mn[2]];
    const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
    ctx.strokeStyle = 'rgba(120,200,255,0.8)';
    ctx.beginPath();
    for (const [a, b] of edges) {
      const pa = this.toScreen(corner(a)), pb = this.toScreen(corner(b));
      if (!pa || !pb) continue;
      ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]);
    }
    ctx.stroke();
  }

  // ================================================================== misc
  get isBusy() { return this.busy; }

  /** Unsaved changes exist (for the beforeunload guard). */
  get hasPendingSaves() { return !!this.autosave?.pending; }

  /**
   * Orbit the camera for `frames` animation frames and report frame intervals (ms). Used to check that
   * navigation stays smooth: run `await scanlabel.bench()` in the console.
   */
  async bench(frames = 240, degPerFrame = 1.5): Promise<Record<string, number>> {
    const dts: number[] = [];
    this.gpuSamples = [];
    this.cpuSamples = [];
    let last = performance.now();
    for (let i = 0; i < frames; i++) {
      await new Promise((r) => requestAnimationFrame(r));
      const now = performance.now();
      if (i > 5) dts.push(now - last);
      last = now;
      this.cam.yaw += (degPerFrame * Math.PI) / 180;
      this.cam.update();
      this.cameraChanged();
    }
    await new Promise((r) => setTimeout(r, 300));
    const gpu = this.gpuSamples, cpu = this.cpuSamples;
    this.gpuSamples = null;
    this.cpuSamples = null;
    const q = (arr: number[], p: number) => {
      if (!arr.length) return NaN;
      const s = [...arr].sort((a, b) => a - b);
      return Math.round(s[Math.min(s.length - 1, Math.floor(p * s.length))] * 10) / 10;
    };
    return {
      p50: q(dts, 0.5), p95: q(dts, 0.95), p99: q(dts, 0.99), max: q(dts, 1),
      gpuP50: q(gpu, 0.5), gpuP95: q(gpu, 0.95), gpuMax: q(gpu, 1), gpuSamples: gpu.length,
      cpuP50: q(cpu, 0.5), cpuP95: q(cpu, 0.95), cpuMax: q(cpu, 1),
      budget: Math.round(this.view.budget),
    };
  }

  /** For debugging and the bench page. */
  debugState() {
    return { refined: this.frontRefined, snapshot: !!this.validSnapshot(), budget: this.view.budget, quota: this.refineQuota, perf: this.perf };
  }
}

function decodeMask(p: DetectedPlane): Mask {
  const bits = Uint8Array.from(atob(p.mask.bits), (ch) => ch.charCodeAt(0));
  return { origin: p.mask.origin, u: p.mask.u, v: p.mask.v, cell: p.mask.cell, w: p.mask.w, h: p.mask.h, bits };
}
