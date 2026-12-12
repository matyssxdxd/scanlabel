import { useState } from 'react';
import { useStore } from '../state/store';
import type { BrushMode, ColorMode } from '../engine/types';
import { Icon } from './icons';

function Section({ title, children, right, defaultOpen = true }: { title: string; children: React.ReactNode; right?: React.ReactNode; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <section className="section">
      <div className="section-head">
        <button className="section-toggle" onClick={() => setOpen(!open)} aria-expanded={open}>
          <span className={`chev ${open ? 'open' : ''}`}>▸</span> {title}
        </button>
        {right}
      </div>
      {open && <div className="section-body">{children}</div>}
    </section>
  );
}

// ------------------------------------------------------------------ classes
export function ClassPanel() {
  const classes = useStore((s) => s.classes);
  const stats = useStore((s) => s.stats);
  const active = useStore((s) => s.activeClass);
  const st = useStore.getState();
  const engine = useStore((s) => s.engine);
  const max = useStore((s) => s.meta?.max_class_id ?? 255);
  const [editing, setEditing] = useState<number | null>(null);
  const selected = stats?.selected ?? 0;

  return (
    <Section title="Classes" right={
      <div className="row-actions">
        <button className="mini" onClick={() => st.setAllVisible(true)} title="Show all classes"><Icon name="eye" size={14} /></button>
        <button className="mini" onClick={() => st.addClass()} title="Add class"><Icon name="plus" size={14} /></button>
      </div>
    }>
      <ul className="class-list">
        {classes.map((c) => {
          const n = stats?.classCounts[c.id] ?? 0;
          return (
            <li key={c.id} className={`class-row ${active === c.id ? 'active' : ''} ${c.visible ? '' : 'hidden'}`}
              onMouseEnter={() => engine?.setHoverClass(c.id)} onMouseLeave={() => engine?.setHoverClass(-1)}>
              <label className="swatch" style={{ background: c.color }} title="Change colour">
                <input type="color" value={c.color} onChange={(e) => st.updateClass(c.id, { color: e.target.value })} />
              </label>
              <button className="class-main" onClick={() => st.setActiveClass(c.id)} onDoubleClick={() => setEditing(c.id)}
                title="Click: make active (brush colour). Double-click: rename.">
                {editing === c.id ? (
                  <input autoFocus className="rename" defaultValue={c.name}
                    onClick={(e) => e.stopPropagation()}
                    onBlur={(e) => { st.updateClass(c.id, { name: e.target.value || c.name }); setEditing(null); }}
                    onKeyDown={(e) => { if (e.key === 'Enter' || e.key === 'Escape') (e.target as HTMLInputElement).blur(); e.stopPropagation(); }} />
                ) : (
                  <span className="class-name">{c.name}</span>
                )}
                <span className="class-meta">{c.id}{c.hotkey ? ` · ${c.hotkey}` : ''}</span>
              </button>
              <span className="class-count">{n ? fmt(n) : '—'}</span>
              <button className="mini" onClick={() => st.updateClass(c.id, { visible: !c.visible })}
                onContextMenu={(e) => { e.preventDefault(); st.soloClass(c.id); }}
                title="Show/hide (right-click: solo)" aria-pressed={!c.visible}>
                <Icon name={c.visible ? 'eye' : 'eyeOff'} size={14} />
              </button>
              <button className={`mini ${c.locked ? 'on' : ''}`} onClick={() => st.updateClass(c.id, { locked: !c.locked })}
                title="Lock: tools never change these points" aria-pressed={c.locked}>
                <Icon name={c.locked ? 'lock' : 'unlock'} size={14} />
              </button>
              <div className="class-menu">
                <button className="mini" title="Select all visible points of this class" onClick={() => engine?.selectClass(c.id)}>sel</button>
                {selected > 0 && <button className="mini" title="Assign selection to this class" onClick={() => engine?.assignSelected(c.id)}>→</button>}
                {n === 0 && <button className="mini" title="Remove class" onClick={() => st.removeClass(c.id)}><Icon name="trash" size={12} /></button>}
              </div>
            </li>
          );
        })}
      </ul>
      {max < 255 && <p className="hint">This file's point format allows class ids 0–{max}.</p>}
    </Section>
  );
}

const fmt = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(0)}k` : String(n));

// ------------------------------------------------------------------ selection
export function SelectionPanel() {
  const stats = useStore((s) => s.stats);
  const engine = useStore((s) => s.engine);
  const active = useStore((s) => s.activeClass);
  const classes = useStore((s) => s.classes);
  const sel = stats?.selected ?? 0;
  const activeName = classes.find((c) => c.id === active)?.name ?? active;
  return (
    <Section title={`Selection${sel ? ` · ${sel.toLocaleString()}` : ''}`}>
      <div className="btn-grid">
        <button className="btn primary" disabled={!sel} onClick={() => engine?.assignSelected(active)} title="Assign to the active class (A)">
          → {activeName}
        </button>
        <button className="btn" disabled={!sel} onClick={() => engine?.hideSelected()} title="Hide (H)">Hide</button>
        <button className="btn danger" disabled={!sel} onClick={() => engine?.deleteSelected()} title="Delete (Del)">Delete</button>
        <button className="btn" disabled={!sel} onClick={() => engine?.isolateSelected()} title="Hide everything else (I)">Isolate</button>
        <button className="btn" onClick={() => engine?.invertSelection()} title="Invert (Ctrl+I)">Invert</button>
        <button className="btn" disabled={!sel} onClick={() => engine?.clearSelection()} title="Clear (Esc)">Clear</button>
        <button className="btn" onClick={() => engine?.selectAll()} title="Select all visible (Ctrl+A)">All</button>
        <button className="btn" disabled={!stats?.hidden} onClick={() => engine?.unhideAll()} title="Show hidden points (Shift+H)">Unhide all</button>
        <button className="btn" disabled={!sel} onClick={() => engine?.clipToSelection()} title="Clip box around selection">Clip to sel.</button>
      </div>
      <p className="hint">Tools: Shift adds, Ctrl removes. Right-drag orbits, Shift+right-drag pans in every tool.</p>
    </Section>
  );
}

// ------------------------------------------------------------------ tool options
const BRUSH_MODES: { id: BrushMode; label: string }[] = [
  { id: 'paint', label: 'Paint' }, { id: 'select', label: 'Select' }, { id: 'unselect', label: 'Unselect' },
  { id: 'hide', label: 'Hide' }, { id: 'delete', label: 'Delete' },
];

export function ToolOptions() {
  const tool = useStore((s) => s.tool);
  const tools = useStore((s) => s.tools);
  const setTools = useStore((s) => s.setTools);
  const classes = useStore((s) => s.classes);
  const engine = useStore((s) => s.engine);
  const lastPlane = useStore((s) => s.lastPlane);
  if (tool === 'navigate') {
    return (
      <Section title="Navigate">
        <p className="hint">Left-drag orbit · right-drag orbit · Shift/middle-drag pan · wheel zoom to cursor · double-click sets the pivot · F frames all.</p>
      </Section>
    );
  }
  return (
    <Section title="Tool options">
      {tool === 'brush' && (
        <>
          <div className="seg">
            {BRUSH_MODES.map((m) => (
              <button key={m.id} className={tools.brushMode === m.id ? 'on' : ''} onClick={() => setTools({ brushMode: m.id })}>{m.label}</button>
            ))}
          </div>
          <Slider label="Radius" value={tools.brushRadius} min={0.01} max={3} log unit="m" onChange={(v) => setTools({ brushRadius: v })} />
          <label className="field">Only over
            <select value={tools.onlyClass} onChange={(e) => setTools({ onlyClass: Number(e.target.value) })}>
              <option value={-1}>any class</option>
              {classes.map((c) => <option key={c.id} value={c.id}>{c.id} · {c.name}</option>)}
            </select>
          </label>
          <p className="hint">[ ] or Ctrl+wheel change radius. Paint uses the active class. The brush sticks to the surface seen when the stroke started.</p>
        </>
      )}
      {(tool === 'lasso' || tool === 'rect' || tool === 'polygon') && (
        <>
          <Check label="Visible surface only" value={tools.visibleOnly} onChange={(v) => setTools({ visibleOnly: v })} />
          {tool === 'polygon' && <p className="hint">Click to add vertices; double-click, Enter or click the first vertex to close. Backspace removes a vertex, Esc cancels.</p>}
        </>
      )}
      {tool === 'plane' && (
        <>
          <Slider label="Tolerance" value={tools.planeTol} min={0.003} max={0.15} log unit="m" onChange={(v) => setTools({ planeTol: v })} />
          <Check label="Connected patch only" value={tools.planeConnected} onChange={(v) => setTools({ planeConnected: v })} />
          <p className="hint">Click a surface: fits a plane locally and selects the connected planar patch under the cursor.</p>
          {lastPlane && (
            <div className="btn-row">
              <button className="btn" onClick={() => engine?.replanePatch(!lastPlane.connected)}>
                {lastPlane.connected ? 'Expand to all coplanar' : 'Back to patch'}
              </button>
              <span className="dim small">{lastPlane.area.toFixed(1)} m²</span>
            </div>
          )}
        </>
      )}
      {tool === 'cluster' && (
        <>
          <Slider label="Max gap" value={tools.clusterVoxel} min={0.01} max={0.3} log unit="m" onChange={(v) => setTools({ clusterVoxel: v })} />
          <p className="hint">Click an object to select everything connected to it. Hide or lock the floor first, otherwise everything is connected.</p>
        </>
      )}
    </Section>
  );
}

function Slider({ label, value, min, max, onChange, unit, log, step }: {
  label: string; value: number; min: number; max: number; onChange: (v: number) => void; unit?: string; log?: boolean; step?: number;
}) {
  const toS = (v: number) => (log ? Math.log(v / min) / Math.log(max / min) : (v - min) / (max - min));
  const fromS = (s: number) => (log ? min * Math.pow(max / min, s) : min + s * (max - min));
  const shown = unit === 'm' ? (value < 1 ? `${(value * 100).toFixed(value < 0.1 ? 1 : 0)} cm` : `${value.toFixed(2)} m`) : step && step >= 1 ? value.toFixed(0) : value.toFixed(2);
  return (
    <label className="field slider">
      <span>{label}</span>
      <input type="range" min={0} max={1} step={0.001} value={toS(value)} onChange={(e) => onChange(fromS(Number(e.target.value)))} />
      <span className="mono val">{shown}</span>
    </label>
  );
}

function Check({ label, value, onChange }: { label: string; value: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="check"><input type="checkbox" checked={value} onChange={(e) => onChange(e.target.checked)} /> {label}</label>
  );
}

// ------------------------------------------------------------------ view
const MODES: { id: ColorMode; label: string }[] = [
  { id: 'class', label: 'Class' }, { id: 'classInt', label: 'Class×Int' }, { id: 'intensity', label: 'Intensity' },
  { id: 'rgb', label: 'RGB' }, { id: 'height', label: 'Height' },
];

function availableModes(meta: { has_rgb: boolean; has_intensity: boolean } | null) {
  return MODES.filter((m) => (m.id !== 'rgb' || meta?.has_rgb) && ((m.id !== 'intensity' && m.id !== 'classInt') || meta?.has_intensity));
}

export function ViewPanel() {
  const view = useStore((s) => s.view);
  const setView = useStore((s) => s.setView);
  const meta = useStore((s) => s.meta);
  const engine = useStore((s) => s.engine);
  return (
    <Section title="View">
      <div className="seg">
        {availableModes(meta).map((m) => (
          <button key={m.id} className={view.mode === m.id ? 'on' : ''} onClick={() => setView({ mode: m.id })}>{m.label}</button>
        ))}
      </div>
      <Slider label="Point size" value={view.pointSize} min={1} max={6} step={0.5} onChange={(v) => setView({ pointSize: Math.round(v * 2) / 2 })} />
      <Check label="Eye-dome lighting (E)" value={view.edl} onChange={(v) => setView({ edl: v })} />
      {view.edl && <Slider label="Shading" value={view.edlStrength} min={0.1} max={2} onChange={(v) => setView({ edlStrength: v })} />}
      <label className="field">Resolution
        <select value={view.resolution} onChange={(e) => setView({ resolution: Number(e.target.value) })}>
          <option value={1}>Full</option><option value={0.75}>75%</option><option value={0.5}>50% (faster)</option>
        </select>
      </label>
      <div className="btn-row views">
        {(['top', 'front', 'side', 'iso'] as const).map((k) => <button key={k} className="btn" onClick={() => engine?.setCameraView(k)}>{k}</button>)}
        <button className="btn" onClick={() => engine?.frameAll()} title="Frame all (F)">fit</button>
      </div>
    </Section>
  );
}

// ------------------------------------------------------------------ clip box
export function ClipPanel() {
  const clip = useStore((s) => s.clip);
  const setClip = useStore((s) => s.setClip);
  const meta = useStore((s) => s.meta);
  if (!meta) return null;
  const axes = ['x', 'y', 'z'];
  const reset = () => setClip({ min: [...meta.bbox_min], max: [...meta.bbox_max] });
  const c = meta.center;
  return (
    <Section title="Clip box" defaultOpen={false} right={
      <label className="check inline"><input type="checkbox" checked={clip.enabled} onChange={(e) => setClip({ enabled: e.target.checked })} /> on (X)</label>
    }>
      {axes.map((ax, k) => {
        const lo = meta.bbox_min[k], hi = meta.bbox_max[k];
        return (
          <div key={ax} className="range2">
            <span className="axis">{ax}</span>
            <DualRange lo={lo} hi={hi} a={clip.min[k]} b={clip.max[k]}
              onChange={(a, b) => {
                const min = [...clip.min] as [number, number, number], max = [...clip.max] as [number, number, number];
                min[k] = a; max[k] = b;
                setClip({ min, max, enabled: true });
              }} />
            <span className="mono val small">{(clip.min[k] + c[k]).toFixed(2)} … {(clip.max[k] + c[k]).toFixed(2)}</span>
          </div>
        );
      })}
      <div className="btn-row">
        <button className="btn" onClick={reset}>Reset</button>
        <button className="btn" onClick={() => {
          const z0 = clip.min[2], z1 = clip.max[2], h = z1 - z0;
          setClip({ enabled: true, min: [clip.min[0], clip.min[1], z0 + h * 0.0], max: [clip.max[0], clip.max[1], z0 + h * 0.85] });
        }} title="Cut away the top 15% (quick ceiling removal)">Cut top</button>
        <button className="btn" onClick={() => {
          const zc = (clip.min[2] + clip.max[2]) / 2;
          setClip({ enabled: true, min: [clip.min[0], clip.min[1], zc - 0.15], max: [clip.max[0], clip.max[1], zc + 0.15] });
        }} title="30 cm horizontal slice (floor plan)">Slice</button>
      </div>
      <p className="hint">Only points inside the box are drawn and editable. PgUp/PgDn move the box up/down by 10 cm.</p>
    </Section>
  );
}

function DualRange({ lo, hi, a, b, onChange }: { lo: number; hi: number; a: number; b: number; onChange: (a: number, b: number) => void }) {
  const span = Math.max(hi - lo, 1e-6);
  const s = (v: number) => (v - lo) / span;
  return (
    <div className="dual">
      <input type="range" min={0} max={1} step={0.0005} value={s(a)} onChange={(e) => onChange(Math.min(lo + Number(e.target.value) * span, b - 0.01), b)} />
      <input type="range" min={0} max={1} step={0.0005} value={s(b)} onChange={(e) => onChange(a, Math.max(lo + Number(e.target.value) * span, a + 0.01))} />
    </div>
  );
}

// ------------------------------------------------------------------ structure
export function StructurePanel() {
  const planes = useStore((s) => s.planes);
  const job = useStore((s) => s.planeJob);
  const engine = useStore((s) => s.engine);
  const hidden = useStore((s) => s.hiddenPlanes);
  const classes = useStore((s) => s.classes);
  const active = useStore((s) => s.activeClass);
  const st = useStore.getState();
  const toggle = async (id: number) => {
    const p = planes!.find((x) => x.id === id)!;
    const on = !hidden[id];
    await engine?.structureAction(p, on ? 'hide' : 'show');
    useStore.setState({ hiddenPlanes: { ...useStore.getState().hiddenPlanes, [id]: on } });
  };
  const hideKind = async (kind: string) => {
    for (const p of planes ?? []) if (p.kind === kind && !useStore.getState().hiddenPlanes[p.id]) await toggle(p.id);
  };
  const activeName = classes.find((c) => c.id === active)?.name ?? String(active);
  return (
    <Section title="Structure (RANSAC)" right={
      <button className="mini" disabled={!!job} onClick={() => st.detectStructure()} title="Detect floors, ceilings and walls">
        {planes ? 'redo' : 'detect'}
      </button>
    }>
      {job && <div className="progress"><div style={{ width: `${(job.progress * 100).toFixed(0)}%` }} /><span>{job.stage}</span></div>}
      {!planes && !job && <p className="hint">Finds floors, ceilings and walls as connected planar patches. Hide the ceiling with one click to look into rooms.</p>}
      {planes && (
        <>
          <div className="btn-row">
            <button className="btn" onClick={() => hideKind('ceiling')}>Hide ceilings</button>
            <button className="btn" onClick={() => hideKind('floor')}>Hide floors</button>
          </div>
          <ul className="plane-list">
            {planes.map((p) => (
              <li key={p.id} className={hidden[p.id] ? 'hidden' : ''}>
                <span className={`kind kind-${p.kind}`}>{p.kind}</span>
                <span className="mono small">{p.area.toFixed(1)} m²</span>
                <span className="spacer" />
                <button className="mini" onClick={() => engine?.structureAction(p, 'select')} title="Select its points">sel</button>
                <button className="mini" onClick={(e) => engine?.selectBeyond(p, e.shiftKey ? 'add' : 'replace')}
                  title={p.kind === 'ceiling' ? 'Select points above it (within its footprint)' : p.kind === 'floor' ? 'Select points below it' : 'Select points behind it (seen from here)'}>out</button>
                <button className="mini" onClick={() => engine?.structureAction(p, 'class', active)} title={`Label as ${activeName}`}>→</button>
                <button className="mini" onClick={() => toggle(p.id)} title={hidden[p.id] ? 'Show' : 'Hide'}>
                  <Icon name={hidden[p.id] ? 'eyeOff' : 'eye'} size={14} />
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </Section>
  );
}

// ------------------------------------------------------------------ cleaning
const sumRange = (h: number[] | undefined | null, a: number, b: number) => {
  if (!h) return 0;
  let n = 0;
  for (let k = Math.max(0, a); k <= Math.min(255, b); k++) n += h[k];
  return n;
};

export function CleanPanel() {
  const noise = useStore((s) => s.noise);
  const job = useStore((s) => s.noiseJob);
  const engine = useStore((s) => s.engine);
  const clip = useStore((s) => s.clip);
  const ihist = useStore((s) => s.intensityHist);
  const hasInt = useStore((s) => !!s.meta?.has_intensity);
  const st = useStore.getState();
  const [voxel, setVoxel] = useState(0.05);
  const [sparse, setSparse] = useState(3);
  const [small, setSmall] = useState(500);
  const [irange, setIrange] = useState<[number, number]>([0, 0]);
  const mode = (e: React.MouseEvent) => (e.shiftKey ? 'add' : e.ctrlKey || e.metaKey ? 'remove' : 'replace') as 'add' | 'remove' | 'replace';

  const ds = noise?.density_scale ?? 16, cs = noise?.cluster_scale ?? 10;
  const sparseMax = Math.floor(Math.log2(1 + sparse) * ds);
  const smallMax = Math.ceil(Math.log2(small) * cs) - 1;
  const nSparse = sumRange(noise?.hist_density, 1, sparseMax);
  const nSmall = sumRange(noise?.hist_cluster, 1, smallMax);
  const nInt = sumRange(ihist, irange[0], irange[1]);
  const block = noise ? `${Math.round(noise.voxel * 300)} cm` : '';

  return (
    <Section title="Clean" defaultOpen={false} right={
      <button className="mini" disabled={!!job} onClick={() => st.runNoise(voxel)} title="Measure density and connectivity of every point">
        {noise ? 'redo' : 'analyse'}
      </button>
    }>
      <p className="hint" style={{ marginTop: 0 }}>Each filter <b>selects</b> candidates (Shift adds, Ctrl removes). Check them, then Delete or assign a noise class.</p>
      {job && <div className="progress"><div style={{ width: `${(job.progress * 100).toFixed(0)}%` }} /><span>{job.stage}</span></div>}
      {!noise && !job && (
        <label className="field">Resolution
          <select value={voxel} onChange={(e) => setVoxel(Number(e.target.value))}>
            <option value={0.025}>2.5 cm (dense scans)</option><option value={0.05}>5 cm</option><option value={0.1}>10 cm (sparse scans)</option>
          </select>
        </label>
      )}
      {noise && (
        <>
          <div className="clean-row">
            <Slider label="Sparse ≤" value={sparse} min={0.5} max={300} log onChange={(v) => setSparse(Math.max(0, Math.round(v)))} step={1} />
            <div className="clean-act">
              <span className="dim small">neighbours in {block} · ≈{nSparse.toLocaleString()} pts</span>
              <button className="btn" disabled={!nSparse} onClick={(e) => engine?.selectFeature('density', 1, sparseMax, mode(e), 'Select sparse points')}>Select</button>
            </div>
          </div>
          <div className="clean-row">
            <Slider label="Pieces <" value={small} min={5} max={1_000_000} log onChange={(v) => setSmall(Math.max(2, Math.round(v)))} step={1} />
            <div className="clean-act">
              <span className="dim small">points, floating apart (gap {Math.round(noise.voxel * 100)}–{Math.round(noise.voxel * 200)} cm) · ≈{nSmall.toLocaleString()} pts</span>
              <button className="btn" disabled={!nSmall} onClick={(e) => engine?.selectFeature('cluster', 1, smallMax, mode(e), 'Select small clusters')}>Select</button>
            </div>
          </div>
        </>
      )}
      {hasInt && (
        <div className="clean-row">
          {!ihist ? (
            <div className="clean-act"><span className="dim small">Intensity range</span><button className="btn" onClick={() => st.loadIntensity()}>Load intensity</button></div>
          ) : (
            <>
              <div className="range2">
                <span className="axis">int</span>
                <DualRange lo={0} hi={255} a={irange[0]} b={irange[1] + 0.999}
                  onChange={(a, b) => setIrange([Math.round(a), Math.min(255, Math.floor(b))])} />
                <span className="mono val small">{irange[0]} … {irange[1]}</span>
              </div>
              <div className="clean-act">
                <span className="dim small">scaled 0–255 · ≈{nInt.toLocaleString()} pts</span>
                <button className="btn" disabled={!nInt} onClick={(e) => engine?.selectFeature('intensity', irange[0], irange[1], mode(e), 'Select by intensity')}>Select</button>
              </div>
            </>
          )}
        </div>
      )}
      <div className="clean-act">
        <span className="dim small">Everything outside the clip box</span>
        <button className="btn" disabled={!clip.enabled} onClick={(e) => engine?.selectOutsideClip(mode(e))}>Select</button>
      </div>
      <p className="hint">Above a ceiling / below a floor / behind a wall: use “out” on a plane in Structure.</p>
    </Section>
  );
}
