// UI state. The engine is imperative; this store mirrors what panels need and forwards changes to it.

import { create } from 'zustand';
import { api, waitJob, type ClassDef, type ClassesDoc, type DetectedPlane, type NoiseResult, type SceneMeta } from '../api/client';
import type { Engine } from '../engine/Engine';
import type { SaveState } from '../engine/edit/autosave';
import type { ClipSettings, EngineStats, Hover, Perf, ToolId, ToolSettings, UiClass, ViewSettings } from '../engine/types';

export const PALETTE = ['#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', '#42d4f4', '#f032e6', '#bfef45',
  '#fabed4', '#469990', '#dcbeff', '#9a6324', '#fffac8', '#800000', '#aaffc3', '#808000', '#ffd8b1', '#000075', '#a9a9a9'];

export interface Toast { id: number; text: string; kind: 'info' | 'error' }

interface State {
  engine: Engine | null;
  meta: SceneMeta | null;
  sceneId: string | null;
  loading: { stage: string; frac: number } | null;
  classes: UiClass[];
  classesDoc: ClassesDoc | null;
  activeClass: number;
  view: ViewSettings;
  clip: ClipSettings;
  tool: ToolId;
  tools: ToolSettings;
  stats: EngineStats | null;
  hover: Hover | null;
  perf: Perf | null;
  save: { state: SaveState; error: string | null };
  undo: { canUndo: boolean; canRedo: boolean; undoLabel: string | null; redoLabel: string | null };
  busy: string | null;
  toasts: Toast[];
  planes: DetectedPlane[] | null;
  planeJob: { stage: string; progress: number } | null;
  hiddenPlanes: Record<number, boolean>;
  lastPlane: { area: number; normal: number[]; connected: boolean } | null;
  noise: NoiseResult | null;
  noiseJob: { stage: string; progress: number } | null;
  intensityHist: number[] | null;
  openDialog: boolean;
  exportDialog: boolean;
  resetDialog: boolean;
  helpOpen: boolean;
}

interface Actions {
  setEngine(e: Engine | null): void;
  toast(text: string, kind?: 'info' | 'error'): void;
  dismiss(id: number): void;
  openScene(path: string, labelField?: string | null): Promise<void>;
  openCached(sceneId: string): Promise<void>;
  setView(v: Partial<ViewSettings>): void;
  setClip(c: Partial<ClipSettings>): void;
  setTool(t: ToolId): void;
  setTools(t: Partial<ToolSettings>): void;
  setActiveClass(id: number): void;
  updateClass(id: number, patch: Partial<UiClass>): void;
  addClass(): void;
  removeClass(id: number): void;
  setAllVisible(v: boolean): void;
  soloClass(id: number): void;
  detectStructure(): Promise<void>;
  runNoise(voxel: number): Promise<void>;
  resetScene(opts: { hidden: boolean; deleted: boolean; labels: boolean }): Promise<void>;
  loadIntensity(): Promise<void>;
  set(p: Partial<State>): void;
}

let toastId = 1;
let classSaveTimer: ReturnType<typeof setTimeout> | null = null;

function toUi(doc: ClassesDoc, present: number[]): UiClass[] {
  const defs = new Map<number, ClassDef>();
  for (const c of doc.classes ?? []) defs.set(c.id, c);
  // ids present in the data but not in the document still get a row
  for (const id of present) if (!defs.has(id)) defs.set(id, { id, name: `Class ${id}`, color: PALETTE[id % PALETTE.length] });
  const list = [...defs.values()].sort((a, b) => a.id - b.id);
  const used = new Set(list.map((c) => c.hotkey).filter(Boolean));
  const free = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '0'].filter((k) => !used.has(k));
  return list.map((c) => ({
    id: c.id, name: c.name, color: c.color, visible: true, locked: false,
    hotkey: c.hotkey ?? (free.length ? free.shift() : undefined),
  }));
}

function toDoc(prev: ClassesDoc | null, classes: UiClass[]): ClassesDoc {
  return {
    ...(prev ?? {}),
    version: prev?.version ?? 1,
    field: 'classification',
    classes: classes.map((c) => ({ id: c.id, name: c.name, color: c.color, ...(c.hotkey ? { hotkey: c.hotkey } : {}) })),
  };
}

export const useStore = create<State & Actions>((set, get) => ({
  engine: null,
  meta: null,
  sceneId: null,
  loading: null,
  classes: [],
  classesDoc: null,
  activeClass: 1,
  view: { mode: 'class', pointSize: 2, edl: true, edlStrength: 0.7, budget: 2_000_000, autoBudget: true, resolution: 1 },
  clip: { enabled: false, min: [0, 0, 0], max: [0, 0, 0] },
  tool: 'navigate',
  tools: { brushRadius: 0.25, brushMode: 'paint', onlyClass: -1, visibleOnly: true, planeTol: 0.02, planeConnected: true, clusterVoxel: 0.05 },
  stats: null,
  hover: null,
  perf: null,
  save: { state: 'saved', error: null },
  undo: { canUndo: false, canRedo: false, undoLabel: null, redoLabel: null },
  busy: null,
  toasts: [],
  planes: null,
  planeJob: null,
  hiddenPlanes: {},
  lastPlane: null,
  noise: null,
  noiseJob: null,
  intensityHist: null,
  openDialog: true,
  resetDialog: false,
  exportDialog: false,
  helpOpen: false,

  set: (p) => set(p),
  setEngine: (engine) => set({ engine }),

  toast: (text, kind = 'info') => {
    const id = toastId++;
    set((s) => ({ toasts: [...s.toasts.slice(-4), { id, text, kind }] }));
    setTimeout(() => get().dismiss(id), kind === 'error' ? 8000 : 3500);
  },
  dismiss: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),

  openScene: async (path, labelField = null) => {
    set({ openDialog: false, loading: { stage: 'Preparing', frac: 0 } });
    try {
      const r = await api.openScene(path, labelField);
      if (r.job_id) {
        await waitJob(r.job_id, (j) => set({ loading: { stage: j.stage || 'Indexing', frac: j.progress } }));
      }
      await get().openCached(r.scene_id);
    } catch (err) {
      set({ loading: null, openDialog: true });
      get().toast(`Could not open: ${(err as Error).message}`, 'error');
    }
  },

  openCached: async (sceneId) => {
    const e = get().engine;
    if (!e) return;
    set({ loading: { stage: 'Loading', frac: 0 }, planes: null, hiddenPlanes: {}, lastPlane: null, stats: null, sceneId,
      noise: null, noiseJob: null, intensityHist: null });
    try {
      const doc = await api.classes(sceneId);
      const metaPromise = e.open(sceneId);
      await metaPromise;
      const meta = e.meta!;
      const present = meta.class_counts.map(([id]) => id);
      const classes = toUi(doc, present);
      const active = classes.find((c) => c.id !== 0)?.id ?? classes[0]?.id ?? 1;
      set({ meta, classes, classesDoc: doc, activeClass: active, loading: null, clip: e.clip });
      e.setClasses(classes);
      // colour by class when there is more than one; otherwise show what the scan has
      const mode = present.length > 1 ? 'class' : meta.has_rgb ? 'rgb' : meta.has_intensity ? 'classInt' : 'height';
      get().setView({ mode });
      e.setActiveClass(active);
      localStorage.setItem('scanlabel.lastScene', sceneId);
      // results of earlier analyses on this scene come back with it
      void api.lastStructure(sceneId).then((r) => { if (r && get().sceneId === sceneId) set({ planes: r.planes }); }).catch(() => {});
      void api.lastNoise(sceneId).then(async (r) => {
        if (!r || get().sceneId !== sceneId) return;
        await e.loadFeature('density', 'noise_density.bin');
        await e.loadFeature('cluster', 'noise_cluster.bin');
        if (get().sceneId === sceneId) set({ noise: r });
      }).catch(() => {});
      const url = new URL(location.href);
      url.searchParams.set('scene', sceneId);
      history.replaceState(null, '', url);
    } catch (err) {
      set({ loading: null, openDialog: true });
      get().toast(`Could not load: ${(err as Error).message}`, 'error');
    }
  },

  setView: (v) => { set((s) => ({ view: { ...s.view, ...v } })); get().engine?.setView(v); },
  setClip: (c) => {
    const clip = { ...get().clip, ...c };
    set({ clip });
    get().engine?.setClip(clip);
  },
  setTool: (tool) => { set({ tool }); get().engine?.setTool(tool); },
  setTools: (t) => { set((s) => ({ tools: { ...s.tools, ...t } })); get().engine?.setTools(t); },
  setActiveClass: (id) => { set({ activeClass: id }); get().engine?.setActiveClass(id); },

  updateClass: (id, patch) => {
    const classes = get().classes.map((c) => (c.id === id ? { ...c, ...patch } : c));
    set({ classes });
    get().engine?.setClasses(classes);
    if ('name' in patch || 'color' in patch || 'hotkey' in patch) scheduleClassSave();
  },
  addClass: () => {
    const max = get().meta?.max_class_id ?? 31;
    const used = new Set(get().classes.map((c) => c.id));
    let id = 1;
    while (used.has(id) && id <= max) id++;
    if (id > max) { get().toast(`All class ids up to ${max} are in use.`, 'error'); return; }
    const classes = [...get().classes, { id, name: `Class ${id}`, color: PALETTE[id % PALETTE.length], visible: true, locked: false }]
      .sort((a, b) => a.id - b.id);
    set({ classes, activeClass: id });
    get().engine?.setClasses(classes);
    get().engine?.setActiveClass(id);
    scheduleClassSave();
  },
  removeClass: (id) => {
    const n = get().stats?.classCounts[id] ?? 0;
    if (n > 0) { get().toast(`Class ${id} still has ${n.toLocaleString()} points; relabel them first.`, 'error'); return; }
    const classes = get().classes.filter((c) => c.id !== id);
    set({ classes });
    get().engine?.setClasses(classes);
    scheduleClassSave();
  },
  setAllVisible: (v) => {
    const classes = get().classes.map((c) => ({ ...c, visible: v }));
    set({ classes });
    get().engine?.setClasses(classes);
  },
  soloClass: (id) => {
    const cur = get().classes;
    const solo = cur.every((c) => c.visible === (c.id === id));
    const classes = cur.map((c) => ({ ...c, visible: solo ? true : c.id === id }));
    set({ classes });
    get().engine?.setClasses(classes);
  },

  detectStructure: async () => {
    const id = get().sceneId, e = get().engine;
    if (!id || !e) return;
    set({ planeJob: { stage: 'Saving edits', progress: 0 } });
    try {
      await e.flushSaves();
      const { job_id } = await api.structure(id);
      const res = await waitJob<{ planes: DetectedPlane[] }>(job_id, (j) => set({ planeJob: { stage: j.stage || 'Detecting', progress: j.progress } }));
      set({ planes: res.planes, planeJob: null, hiddenPlanes: {} });
      get().toast(`Found ${res.planes.length} planes`);
    } catch (err) {
      set({ planeJob: null });
      get().toast(`Structure detection failed: ${(err as Error).message}`, 'error');
    }
  },

  resetScene: async (opts) => {
    const id = get().sceneId, e = get().engine;
    if (!id || !e) return;
    try {
      await e.flushSaves();
      const r = await api.reset(id, opts);
      set({ resetDialog: false, hiddenPlanes: {} });
      await get().openCached(id);   // reload labels/flags from the cache; the undo history starts fresh
      const parts = [opts.hidden && `${r.shown.toLocaleString()} shown`, opts.deleted && `${r.restored.toLocaleString()} restored`,
        opts.labels && `${r.relabeled.toLocaleString()} labels reverted`].filter(Boolean);
      get().toast(`Reset: ${parts.join(', ')}`);
    } catch (err) {
      get().toast(`Reset failed: ${(err as Error).message}`, 'error');
    }
  },

  runNoise: async (voxel) => {
    const id = get().sceneId, e = get().engine;
    if (!id || !e) return;
    set({ noiseJob: { stage: 'Saving edits', progress: 0 } });
    try {
      await e.flushSaves();
      const { job_id } = await api.noise(id, voxel);
      const res = await waitJob<NoiseResult>(job_id, (j) => set({ noiseJob: { stage: j.stage || 'Analysing', progress: j.progress } }));
      set({ noiseJob: { stage: 'Loading results', progress: 1 } });
      await e.loadFeature('density', 'noise_density.bin');
      await e.loadFeature('cluster', 'noise_cluster.bin');
      set({ noise: res, noiseJob: null });
    } catch (err) {
      set({ noiseJob: null });
      get().toast(`Noise analysis failed: ${(err as Error).message}`, 'error');
    }
  },

  loadIntensity: async () => {
    const e = get().engine;
    if (!e?.cloud) return;
    const arr = await e.loadFeature('intensity', 'intensity.bin');
    if (!arr) return;
    const hist = new Array(256).fill(0);
    const fl = e.cloud.flags;
    for (let i = 0; i < arr.length; i++) if (!(fl[i] & 1)) hist[arr[i]]++;
    set({ intensityHist: hist });
  },
}));

function scheduleClassSave() {
  if (classSaveTimer) clearTimeout(classSaveTimer);
  classSaveTimer = setTimeout(async () => {
    const s = useStore.getState();
    if (!s.sceneId) return;
    const doc = toDoc(s.classesDoc, s.classes);
    try {
      const stored = await api.putClasses(s.sceneId, doc);
      useStore.setState({ classesDoc: stored });
    } catch (err) {
      s.toast(`Saving classes failed: ${(err as Error).message}`, 'error');
    }
  }, 600);
}
