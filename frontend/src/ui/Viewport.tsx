import { useEffect, useRef, useState } from 'react';
import { Engine } from '../engine/Engine';
import { useStore } from '../state/store';

export function Viewport() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const overlay = useRef<HTMLCanvasElement>(null);
  const [fatal, setFatal] = useState<string | null>(null);

  useEffect(() => {
    if (!canvas.current || !overlay.current) return;
    const st = useStore.getState();
    let engine: Engine;
    try {
      engine = new Engine(canvas.current, overlay.current, {
        onStats: (stats) => useStore.setState({ stats }),
        onHover: (hover) => useStore.setState({ hover }),
        onProgress: (stage, frac) => {
          const cur = useStore.getState().loading;
          if (stage === 'Ready') useStore.setState({ loading: null });
          else if (cur || frac < 1) useStore.setState({ loading: { stage, frac } });
        },
        onSave: (state, error) => useStore.setState({ save: { state, error } }),
        onUndo: (undo) => useStore.setState({ undo }),
        onMessage: (text, kind) => useStore.getState().toast(text, kind),
        onPerf: (perf) => useStore.setState({ perf }),
        onBusy: (busy) => useStore.setState({ busy }),
        onClip: (clip) => useStore.setState({ clip: { ...clip } }),
        onPlane: (lastPlane) => useStore.setState({ lastPlane }),
      });
    } catch (err) {
      setFatal((err as Error).message);
      return;
    }
    engine.setView(st.view);
    engine.setTools(st.tools);
    engine.setTool(st.tool);
    useStore.getState().setEngine(engine);
    (window as unknown as { scanlabel: Engine }).scanlabel = engine; // for debugging and benchmarks
    const params = new URLSearchParams(location.search);
    const scene = params.get('scene');
    if (scene) { useStore.setState({ openDialog: false }); void useStore.getState().openCached(scene); }
    const beforeUnload = (e: BeforeUnloadEvent) => {
      if (engine.hasPendingSaves) { void engine.flushSaves(); e.preventDefault(); }
    };
    window.addEventListener('beforeunload', beforeUnload);
    return () => {
      window.removeEventListener('beforeunload', beforeUnload);
      engine.destroy();
      useStore.getState().setEngine(null);
    };
  }, []);

  if (fatal) {
    return (
      <div className="viewport fatal">
        <div className="fatal-box">
          <h2>Cannot start the 3D view</h2>
          <p>{fatal}</p>
        </div>
      </div>
    );
  }
  return (
    <div className="viewport">
      <canvas ref={canvas} className="gl" tabIndex={0} />
      <canvas ref={overlay} className="overlay" />
    </div>
  );
}
