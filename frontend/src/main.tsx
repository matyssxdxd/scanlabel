import { createRoot } from 'react-dom/client';
import { App } from './App';
import './styles.css';

const root = createRoot(document.getElementById('root')!);
if (!window.crossOriginIsolated) {
  // SharedArrayBuffer (points shared with the workers) needs COOP/COEP headers and a localhost/https origin.
  root.render(
    <div className="fatal-page">
      <h1>scanlabel needs cross-origin isolation</h1>
      <p>The page must be served with <code>Cross-Origin-Opener-Policy: same-origin</code> and
        <code> Cross-Origin-Embedder-Policy: require-corp</code>, from <code>http://localhost</code> or
        <code> http://127.0.0.1</code>. Start it with <code>scanlabel serve</code> (or <code>pnpm dev</code>) and open the address it prints.</p>
    </div>,
  );
} else {
  root.render(<App />);
}
