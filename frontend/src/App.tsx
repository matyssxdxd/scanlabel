import { useEffect } from 'react';
import { useStore } from './state/store';
import { Viewport } from './ui/Viewport';
import { StatusBar, Toolbar, TopBar } from './ui/Bars';
import { ClassPanel, CleanPanel, ClipPanel, SelectionPanel, StructurePanel, ToolOptions, ViewPanel } from './ui/Panels';
import { ExportDialog, HelpDialog, LoadingOverlay, OpenDialog, ResetDialog, Toasts } from './ui/Dialogs';
import type { ColorMode, ToolId } from './engine/types';

const TOOL_KEYS: Record<string, ToolId> = { v: 'navigate', b: 'brush', l: 'lasso', p: 'polygon', r: 'rect', g: 'plane', c: 'cluster' };
const MODES: ColorMode[] = ['class', 'classInt', 'intensity', 'rgb', 'height'];

function useHotkeys() {
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      const field = t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA');
      if (field && (e.key.startsWith('Arrow') || ((t as HTMLInputElement).type !== 'range' && (t as HTMLInputElement).type !== 'checkbox'))) return;
      const s = useStore.getState();
      const eng = s.engine;
      if (!eng || s.openDialog || s.exportDialog || s.resetDialog) return;
      if (eng.key(e, true)) { e.preventDefault(); return; }
      const k = e.key.toLowerCase();
      const ctrl = e.ctrlKey || e.metaKey;
      if (ctrl && k === 'z') { e.preventDefault(); if (e.shiftKey) eng.doRedo(); else eng.doUndo(); return; }
      if (ctrl && k === 'y') { e.preventDefault(); eng.doRedo(); return; }
      if (ctrl && k === 'a') { e.preventDefault(); void eng.selectAll(); return; }
      if (ctrl && k === 'i') { e.preventDefault(); void eng.invertSelection(); return; }
      if (ctrl && k === 's') { e.preventDefault(); void eng.flushSaves().then(() => s.toast('Saved')); return; }
      if (ctrl || e.altKey) return;
      if (e.key === '?') { s.set({ helpOpen: true }); return; }
      if (TOOL_KEYS[k] && !e.shiftKey) { s.setTool(TOOL_KEYS[k]); return; }
      const cls = s.classes.find((c) => c.hotkey === e.key);
      if (cls) {
        if ((s.stats?.selected ?? 0) > 0) void eng.assignSelected(cls.id);
        else s.setActiveClass(cls.id);
        return;
      }
      switch (k) {
        case 'a': void eng.assignSelected(s.activeClass); break;
        case 'h': if (e.shiftKey) void eng.unhideAll(); else void eng.hideSelected(); break;
        case 'delete': void eng.deleteSelected(); break;
        case 'i': void eng.isolateSelected(); break;
        case 'escape': eng.clearSelection(); break;
        case 'f': eng.frameAll(); break;
        case 'e': s.setView({ edl: !s.view.edl }); break;
        case 'm': {
          const modes = MODES.filter((m) => (m !== 'rgb' || s.meta?.has_rgb) && ((m !== 'intensity' && m !== 'classInt') || s.meta?.has_intensity));
          s.setView({ mode: modes[(modes.indexOf(s.view.mode) + 1) % modes.length] });
          break;
        }
        case 'x': s.setClip({ enabled: !s.clip.enabled }); break;
        case 'pageup': case 'pagedown': {
          const dz = k === 'pageup' ? 0.1 : -0.1;
          s.setClip({ enabled: true, min: [s.clip.min[0], s.clip.min[1], s.clip.min[2] + dz], max: [s.clip.max[0], s.clip.max[1], s.clip.max[2] + dz] });
          break;
        }
        default: return;
      }
      e.preventDefault();
    };
    const up = (e: KeyboardEvent) => { useStore.getState().engine?.key(e, false); };
    window.addEventListener('keydown', down);
    window.addEventListener('keyup', up);
    return () => { window.removeEventListener('keydown', down); window.removeEventListener('keyup', up); };
  }, []);
}

export function App() {
  useHotkeys();
  const meta = useStore((s) => s.meta);
  return (
    <div className="app">
      <TopBar />
      <Toolbar />
      <main className="main">
        <Viewport />
        <LoadingOverlay />
        <Toasts />
      </main>
      <aside className="side">
        {meta ? (
          <>
            <ClassPanel />
            <SelectionPanel />
            <ToolOptions />
            <StructurePanel />
            <CleanPanel />
            <ClipPanel />
            <ViewPanel />
          </>
        ) : <p className="hint pad">Open a point cloud to start.</p>}
      </aside>
      <StatusBar />
      <OpenDialog />
      <ExportDialog />
      <ResetDialog />
      <HelpDialog />
    </div>
  );
}
