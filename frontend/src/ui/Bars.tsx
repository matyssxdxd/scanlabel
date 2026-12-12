import { useStore } from '../state/store';
import type { ToolId } from '../engine/types';
import { Icon } from './icons';

const TOOLS: { id: ToolId; icon: string; label: string; key: string }[] = [
  { id: 'navigate', icon: 'navigate', label: 'Navigate', key: 'V' },
  { id: 'brush', icon: 'brush', label: 'Brush', key: 'B' },
  { id: 'lasso', icon: 'lasso', label: 'Lasso', key: 'L' },
  { id: 'polygon', icon: 'polygon', label: 'Polygon', key: 'P' },
  { id: 'rect', icon: 'rect', label: 'Rectangle', key: 'R' },
  { id: 'plane', icon: 'plane', label: 'Plane pick', key: 'G' },
  { id: 'cluster', icon: 'cluster', label: 'Cluster pick', key: 'C' },
];

export function Toolbar() {
  const tool = useStore((s) => s.tool);
  const setTool = useStore((s) => s.setTool);
  const undo = useStore((s) => s.undo);
  const engine = useStore((s) => s.engine);
  return (
    <nav className="toolbar" aria-label="Tools">
      {TOOLS.map((t) => (
        <button key={t.id} className={`tool ${tool === t.id ? 'on' : ''}`} onClick={() => setTool(t.id)}
          title={`${t.label} (${t.key})`} aria-pressed={tool === t.id}>
          <Icon name={t.icon} size={20} />
          <span className="tool-key">{t.key}</span>
        </button>
      ))}
      <div className="toolbar-sep" />
      <button className="tool" disabled={!undo.canUndo} onClick={() => engine?.doUndo()} title={`Undo ${undo.undoLabel ?? ''} (Ctrl+Z)`}>
        <Icon name="undo" size={20} />
      </button>
      <button className="tool" disabled={!undo.canRedo} onClick={() => engine?.doRedo()} title={`Redo ${undo.redoLabel ?? ''} (Ctrl+Shift+Z)`}>
        <Icon name="redo" size={20} />
      </button>
    </nav>
  );
}

const SAVE_TEXT = { saved: 'All changes saved', dirty: 'Unsaved changes', saving: 'Saving…', error: 'Save failed — retrying' };

export function TopBar() {
  const meta = useStore((s) => s.meta);
  const save = useStore((s) => s.save);
  const set = useStore((s) => s.set);
  const busy = useStore((s) => s.busy);
  const name = meta ? meta.source.path.split('/').pop() : null;
  return (
    <header className="topbar">
      <div className="brand">scanlabel</div>
      <button className="btn" onClick={() => set({ openDialog: true })}><Icon name="folder" /> Open</button>
      {meta && (
        <>
          <div className="scene-name" title={meta.source.path}>{name}</div>
          <div className="scene-info">
            {meta.points.toLocaleString()} pts
            {meta.decimation > 1 && <span className="warn-chip" title="The file has more points than the browser limit; every k-th point was kept. Export contains only these points.">1/{meta.decimation} subsample</span>}
            <span className="dim"> · labels from <b>{meta.label_field}</b></span>
          </div>
        </>
      )}
      <div className="spacer" />
      {busy && <div className="busy"><span className="spinner" /> {busy}</div>}
      {meta && <div className={`save save-${save.state}`} title={save.error ?? ''}>{SAVE_TEXT[save.state]}</div>}
      {meta && <button className="btn" onClick={() => set({ resetDialog: true })} title="Show hidden points, restore deleted points, revert labels">Reset…</button>}
      {meta && <button className="btn primary" onClick={() => set({ exportDialog: true })}><Icon name="export" /> Export LAS</button>}
      <button className="btn icon-only" onClick={() => set({ helpOpen: true })} title="Shortcuts (?)" aria-label="Keyboard shortcuts"><Icon name="help" /></button>
    </header>
  );
}

export function StatusBar() {
  const hover = useStore((s) => s.hover);
  const perf = useStore((s) => s.perf);
  const classes = useStore((s) => s.classes);
  const stats = useStore((s) => s.stats);
  const name = hover ? classes.find((c) => c.id === hover.cls)?.name ?? `Class ${hover.cls}` : null;
  return (
    <footer className="statusbar">
      <span className="mono">
        {hover
          ? `x ${hover.world[0].toFixed(3)}  y ${hover.world[1].toFixed(3)}  z ${hover.world[2].toFixed(3)}  ·  ${name} (${hover.cls})`
          : 'Hover a point to inspect it'}
      </span>
      <span className="spacer" />
      {stats && (
        <span className="dim">
          {stats.selected > 0 && <b className="sel-count">{stats.selected.toLocaleString()} selected · </b>}
          {stats.hidden > 0 && `${stats.hidden.toLocaleString()} hidden · `}
          {stats.deleted > 0 && `${stats.deleted.toLocaleString()} deleted · `}
        </span>
      )}
      {perf && (
        <span className="mono dim" title={perf.gpu}>
          {perf.gpuMs > 0 ? `GPU ${perf.gpuMs.toFixed(1)} ms` : perf.frameMs > 0 && perf.frameMs < 100 ? `${perf.frameMs.toFixed(1)} ms` : ''} · {(perf.points / 1e6).toFixed(2)}M drawn
          {perf.refine > 0 && perf.refine < 1 ? ` · refining ${(perf.refine * 100).toFixed(0)}%` : ''}
          {perf.pages && !perf.pages.startsWith('0/') && perf.pages.split('/')[0] !== perf.pages.split('/')[1] ? ` · loading ${perf.pages}` : ''}
        </span>
      )}
    </footer>
  );
}
