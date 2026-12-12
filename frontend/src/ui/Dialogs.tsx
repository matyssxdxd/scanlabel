import { useEffect, useState } from 'react';
import { api, waitJob, type FsListing, type Preflight } from '../api/client';
import { useStore } from '../state/store';
import { Icon } from './icons';

function Modal({ title, onClose, children, wide }: { title: string; onClose?: () => void; children: React.ReactNode; wide?: boolean }) {
  useEffect(() => {
    if (!onClose) return;
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); onClose(); } };
    window.addEventListener('keydown', k, true);
    return () => window.removeEventListener('keydown', k, true);
  }, [onClose]);
  return (
    <div className="modal-back" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose?.(); }}>
      <div className={`modal ${wide ? 'wide' : ''}`} role="dialog" aria-modal="true" aria-label={title}>
        <div className="modal-head"><h2>{title}</h2>{onClose && <button className="mini" onClick={onClose} aria-label="Close">✕</button>}</div>
        {children}
      </div>
    </div>
  );
}

const sizeStr = (n: number) => (n > 1e9 ? `${(n / 1e9).toFixed(2)} GB` : n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${(n / 1e3).toFixed(0)} kB`);

export function OpenDialog() {
  const open = useStore((s) => s.openDialog);
  const set = useStore((s) => s.set);
  const openScene = useStore((s) => s.openScene);
  const openCached = useStore((s) => s.openCached);
  const meta = useStore((s) => s.meta);
  const [listing, setListing] = useState<FsListing | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [recent, setRecent] = useState<{ scene_id: string; path: string; points: number }[]>([]);
  const [labelField, setLabelField] = useState('');
  const [pathInput, setPathInput] = useState('');

  const go = (dir?: string) => {
    api.fs(dir).then((l) => { setListing(l); setErr(null); setPathInput(l.dir); localStorage.setItem('scanlabel.lastDir', l.dir); })
      .catch((e) => setErr(String(e.message)));
  };
  useEffect(() => {
    if (!open) return;
    go(localStorage.getItem('scanlabel.lastDir') || undefined);
    api.scenes().then(setRecent).catch(() => {});
  }, [open]);
  if (!open) return null;
  return (
    <Modal title="Open point cloud" onClose={meta ? () => set({ openDialog: false }) : undefined} wide>
      <div className="open-grid">
        <div>
          <form className="path-row" onSubmit={(e) => { e.preventDefault(); go(pathInput); }}>
            <button type="button" className="mini" disabled={!listing?.parent} onClick={() => listing?.parent && go(listing.parent)} title="Up"><Icon name="up" size={14} /></button>
            <input value={pathInput} onChange={(e) => setPathInput(e.target.value)} spellCheck={false} aria-label="Folder" />
          </form>
          {err && <p className="error">{err}</p>}
          <ul className="file-list">
            {listing?.entries.map((e) => (
              <li key={e.path}>
                <button onClick={() => (e.type === 'dir' ? go(e.path) : openScene(e.path, labelField || null))} title={e.path}>
                  <Icon name={e.type === 'dir' ? 'folder' : 'file'} size={15} />
                  <span className="fname">{e.name}</span>
                  {e.type === 'file' && <span className="fmeta">{e.format} · {sizeStr(e.size)}</span>}
                </button>
              </li>
            ))}
            {listing && !listing.entries.length && <li className="dim pad">No folders or .las/.laz/.e57/.ply files here.</li>}
          </ul>
          <label className="field">Label field
            <input placeholder="auto (classification, or an integer extra dimension)" value={labelField} onChange={(e) => setLabelField(e.target.value)} />
          </label>
        </div>
        <div>
          <h3>Recently opened</h3>
          <ul className="file-list recent">
            {recent.map((r) => (
              <li key={r.scene_id}>
                <button onClick={() => { set({ openDialog: false }); void openCached(r.scene_id); }} title={r.path}>
                  <span className="fname">{r.path.split('/').pop()}</span>
                  <span className="fmeta">{(r.points / 1e6).toFixed(1)}M pts</span>
                </button>
              </li>
            ))}
            {!recent.length && <li className="dim pad">Nothing yet.</li>}
          </ul>
          <p className="hint">Opening a file the first time builds a cache (a few seconds per 10M points). Edits are saved to the cache automatically; nothing is written next to your file until you export.</p>
        </div>
      </div>
    </Modal>
  );
}

export function ExportDialog() {
  const open = useStore((s) => s.exportDialog);
  const set = useStore((s) => s.set);
  const sceneId = useStore((s) => s.sceneId);
  const engine = useStore((s) => s.engine);
  const toast = useStore((s) => s.toast);
  const [pf, setPf] = useState<Preflight | null>(null);
  const [path, setPath] = useState('');
  const [overwrite, setOverwrite] = useState(false);
  const [upgrade, setUpgrade] = useState(false);
  const [writeClasses, setWriteClasses] = useState(true);
  const [job, setJob] = useState<{ stage: string; progress: number } | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!open || !sceneId) return;
    setPf(null); setErr(null); setJob(null);
    (async () => {
      try {
        await engine?.flushSaves();
        const p = await api.preflight(sceneId, upgrade);
        setPf(p);
        setPath((cur) => cur || p.default_path);
      } catch (e) { setErr((e as Error).message); }
    })();
  }, [open, sceneId, upgrade]);
  if (!open) return null;
  const blocking = pf?.problems.filter((p) => (p.severity ?? 'error') === 'error' && !(upgrade && p.code === 'class_overflow')) ?? [];
  const run = async () => {
    if (!sceneId) return;
    setErr(null);
    try {
      await engine?.flushSaves();
      setJob({ stage: 'Starting', progress: 0 });
      const { job_id } = await api.exportScene(sceneId, { path, overwrite, upgrade, write_classes: writeClasses });
      const res = await waitJob<{ path: string; points: number; classes_path: string | null }>(job_id, (j) => setJob({ stage: j.stage, progress: j.progress }));
      toast(`Exported ${res.points.toLocaleString()} points to ${res.path}`);
      set({ exportDialog: false });
    } catch (e) {
      setErr((e as Error).message);
    } finally { setJob(null); }
  };
  return (
    <Modal title="Export labeled LAS" onClose={job ? undefined : () => set({ exportDialog: false })}>
      {!pf && !err && <p className="dim">Checking…</p>}
      {pf && (
        <div className="export">
          <dl className="kv">
            <dt>Points kept</dt><dd>{pf.points_kept.toLocaleString()}</dd>
            <dt>Deleted (dropped)</dt><dd>{pf.points_deleted.toLocaleString()}</dd>
            <dt>Classes</dt><dd>{pf.class_counts.map(([id, n]) => `${id}: ${n.toLocaleString()}`).join(' · ')}</dd>
          </dl>
          {pf.source_changed && <p className="error">The source file changed since it was opened. Re-open it before exporting.</p>}
          {pf.problems.map((p) => (
            <p key={p.code} className={(p.severity ?? 'error') === 'error' && !(upgrade && p.code === 'class_overflow') ? 'error' : 'warn'}>{p.message}</p>
          ))}
          {pf.can_upgrade && (
            <label className="check"><input type="checkbox" checked={upgrade} onChange={(e) => setUpgrade(e.target.checked)} /> Write LAS 1.4 (point format 6/7) so class ids up to 255 fit</label>
          )}
          <label className="field">Output file
            <input value={path} onChange={(e) => setPath(e.target.value)} spellCheck={false} />
          </label>
          <label className="check"><input type="checkbox" checked={overwrite} onChange={(e) => setOverwrite(e.target.checked)} /> Overwrite if it exists (never the source file)</label>
          <label className="check"><input type="checkbox" checked={writeClasses} onChange={(e) => setWriteClasses(e.target.checked)} /> Write classes JSON next to it</label>
        </div>
      )}
      {err && <p className="error">{err}</p>}
      {job && <div className="progress"><div style={{ width: `${(job.progress * 100).toFixed(0)}%` }} /><span>{job.stage}</span></div>}
      <div className="modal-foot">
        <button className="btn" disabled={!!job} onClick={() => set({ exportDialog: false })}>Cancel</button>
        <button className="btn primary" disabled={!pf || !!job || blocking.length > 0 || pf.source_changed || !path} onClick={run}>Export</button>
      </div>
    </Modal>
  );
}

const KEYS: [string, string][] = [
  ['V B L P R G C', 'Navigate, Brush, Lasso, Polygon, Rectangle, Plane, Cluster'],
  ['1 … 9, 0', 'Class hotkeys: assign the selection, or pick the brush class'],
  ['A', 'Assign selection to the active class'],
  ['H / Shift+H', 'Hide selection / show all hidden'],
  ['Del', 'Delete selection (dropped on export)'],
  ['I', 'Isolate selection (hide everything else)'],
  ['Ctrl+A / Ctrl+I / Esc', 'Select all / invert / clear selection'],
  ['Ctrl+Z / Ctrl+Shift+Z', 'Undo / redo'],
  ['Shift / Ctrl + tool', 'Add to / remove from selection'],
  ['Right-drag, Shift+right-drag', 'Orbit, pan (in every tool)'],
  ['Wheel, double-click', 'Zoom to cursor, set orbit pivot'],
  ['Arrow keys (+Shift)', 'Fly forward/back and sideways (faster)'],
  ['Space (hold)', 'Navigate temporarily'],
  ['[ ]  or Ctrl+wheel', 'Brush radius'],
  ['F, E, M, X', 'Frame all, eye-dome lighting, cycle colour mode, clip box'],
  ['PgUp / PgDn', 'Move clip box up / down'],
  ['Ctrl+S', 'Save now'],
];

export function HelpDialog() {
  const open = useStore((s) => s.helpOpen);
  const set = useStore((s) => s.set);
  if (!open) return null;
  return (
    <Modal title="Keyboard shortcuts" onClose={() => set({ helpOpen: false })}>
      <table className="keys"><tbody>{KEYS.map(([k, v]) => <tr key={k}><td><kbd>{k}</kbd></td><td>{v}</td></tr>)}</tbody></table>
    </Modal>
  );
}

export function Toasts() {
  const toasts = useStore((s) => s.toasts);
  const dismiss = useStore((s) => s.dismiss);
  return (
    <div className="toasts" role="status" aria-live="polite">
      {toasts.map((t) => <div key={t.id} className={`toast ${t.kind}`} onClick={() => dismiss(t.id)}>{t.text}</div>)}
    </div>
  );
}

export function LoadingOverlay() {
  const loading = useStore((s) => s.loading);
  if (!loading) return null;
  return (
    <div className="loading">
      <div className="loading-box">
        <div>{loading.stage}</div>
        <div className="progress"><div style={{ width: `${(loading.frac * 100).toFixed(0)}%` }} /></div>
      </div>
    </div>
  );
}

export function ResetDialog() {
  const open = useStore((s) => s.resetDialog);
  const set = useStore((s) => s.set);
  const stats = useStore((s) => s.stats);
  const reset = useStore((s) => s.resetScene);
  const [hidden, setHidden] = useState(true);
  const [deleted, setDeleted] = useState(true);
  const [labels, setLabels] = useState(false);
  const [busy, setBusy] = useState(false);
  if (!open) return null;
  const run = async () => { setBusy(true); try { await reset({ hidden, deleted, labels }); } finally { setBusy(false); } };
  return (
    <Modal title="Reset to the original cloud" onClose={busy ? undefined : () => set({ resetDialog: false })}>
      <p className="dim" style={{ marginTop: 0 }}>Your edits are kept in the scene cache, not in the source file. Choose what to undo:</p>
      <label className="check"><input type="checkbox" checked={hidden} onChange={(e) => setHidden(e.target.checked)} />
        Show all hidden points {stats ? `(${stats.hidden.toLocaleString()})` : ''}</label>
      <label className="check"><input type="checkbox" checked={deleted} onChange={(e) => setDeleted(e.target.checked)} />
        Restore deleted points {stats ? `(${stats.deleted.toLocaleString()})` : ''}</label>
      <label className="check"><input type="checkbox" checked={labels} onChange={(e) => setLabels(e.target.checked)} />
        Revert all labels to the ones in the file</label>
      {labels && <p className="warn">Every class you painted or assigned in this scene will be lost.</p>}
      <p className="hint">This clears the undo history. Class colours and names stay; a hidden class is shown again with its eye icon.</p>
      <div className="modal-foot">
        <button className="btn" disabled={busy} onClick={() => set({ resetDialog: false })}>Cancel</button>
        <button className="btn primary" disabled={busy || !(hidden || deleted || labels)} onClick={run}>{busy ? 'Resetting…' : 'Reset'}</button>
      </div>
    </Modal>
  );
}
