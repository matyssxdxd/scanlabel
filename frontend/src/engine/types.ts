import type { Vec3 } from './math';

export type ColorMode = 'class' | 'intensity' | 'rgb' | 'height' | 'classInt';
export const COLOR_MODES: Record<ColorMode, number> = { class: 0, intensity: 1, rgb: 2, height: 3, classInt: 4 };

export interface ViewSettings {
  mode: ColorMode;
  pointSize: number;       // base size in device px
  edl: boolean;
  edlStrength: number;
  budget: number;          // points while moving (auto-tuned when autoBudget)
  autoBudget: boolean;
  resolution: number;      // fraction of devicePixelRatio
}

export interface ClipSettings { enabled: boolean; min: Vec3; max: Vec3 }

export type ToolId = 'navigate' | 'brush' | 'lasso' | 'polygon' | 'rect' | 'plane' | 'cluster';
export type BrushMode = 'paint' | 'select' | 'unselect' | 'hide' | 'delete';

export interface ToolSettings {
  brushRadius: number;     // metres
  brushMode: BrushMode;
  onlyClass: number;       // -1 = any
  visibleOnly: boolean;    // lasso/rect/polygon: only the visible surface
  planeTol: number;        // metres
  planeConnected: boolean;
  clusterVoxel: number;    // metres
}

export interface UiClass { id: number; name: string; color: string; visible: boolean; locked: boolean; hotkey?: string }

export interface EngineStats {
  classCounts: Float64Array;  // 256, visible (alive, not hidden) per class
  selected: number;
  hidden: number;
  deleted: number;
  total: number;
}

export interface Perf {
  frameMs: number; gpuMs: number; points: number; draws: number; refine: number; budget: number; gpu: string; pages: string;
}

export interface Hover { index: number; world: Vec3; local: Vec3; cls: number }

export type SelMode = 'replace' | 'add' | 'remove';
