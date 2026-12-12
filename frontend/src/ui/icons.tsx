// Small stroke icons (24x24 viewBox).

const P: Record<string, string> = {
  navigate: 'M12 2v20M2 12h20M12 2l-3 3M12 2l3 3M12 22l-3-3M12 22l3-3M2 12l3-3M2 12l3 3M22 12l-3-3M22 12l-3 3',
  brush: 'M18.4 2.6a2 2 0 0 1 2.9 2.9L11 15.8l-2.9-2.9zM8.1 12.9 6 15c-1.7 1.7-1 4-3 6 3 0 6-.5 7.4-2l2.1-2.1',
  lasso: 'M7 22a5 5 0 0 1-2-4c0-3 4-4 4-1s-4 4-6 2M12 18c5.5 0 10-3.1 10-7s-4.5-7-10-7S2 7.1 2 11c0 1.6.7 3 2 4.2',
  polygon: 'M4 18 3 7l9-4 8 6-3 11zM3 7h0M12 3h0M20 9h0M17 20h0M4 18h0',
  rect: 'M4 5h16v14H4z',
  plane: 'M2 15 8 9h14l-6 6zM8 9v-5M16 15v5',
  cluster: 'M8 8m-3 0a3 3 0 1 0 6 0a3 3 0 1 0-6 0M16 9m-2 0a2 2 0 1 0 4 0a2 2 0 1 0-4 0M12 16m-4 0a4 4 0 1 0 8 0a4 4 0 1 0-8 0',
  eye: 'M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12zM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z',
  eyeOff: 'M3 3l18 18M10.6 5.1A10 10 0 0 1 12 5c6.5 0 10 7 10 7a17 17 0 0 1-3.2 4.2M6.6 6.6A17 17 0 0 0 2 12s3.5 7 10 7a9.6 9.6 0 0 0 5.4-1.6M9.9 9.9a3 3 0 0 0 4.2 4.2',
  lock: 'M5 11h14v10H5zM8 11V7a4 4 0 0 1 8 0v4',
  unlock: 'M5 11h14v10H5zM8 11V7a4 4 0 0 1 7.5-2',
  trash: 'M3 6h18M8 6V4h8v2M6 6l1 15h10l1-15',
  undo: 'M9 14 4 9l5-5M4 9h11a5 5 0 0 1 0 10h-3',
  redo: 'M15 14l5-5-5-5M20 9H9a5 5 0 0 0 0 10h3',
  folder: 'M3 6h6l2 2h10v11H3z',
  export: 'M12 3v12M7 10l5 5 5-5M4 21h16',
  help: 'M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20zM9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3M12 17h0',
  plus: 'M12 5v14M5 12h14',
  target: 'M12 12m-8 0a8 8 0 1 0 16 0a8 8 0 1 0-16 0M12 2v4M12 18v4M2 12h4M18 12h4',
  box: 'M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10',
  file: 'M14 2H6v20h12V6zM14 2v4h4',
  up: 'M12 19V5M5 12l7-7 7 7',
};

export function Icon({ name, size = 18, title }: { name: keyof typeof P | string; size?: number; title?: string }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8}
      strokeLinecap="round" strokeLinejoin="round" aria-hidden={title ? undefined : true} role={title ? 'img' : undefined}>
      {title && <title>{title}</title>}
      <path d={P[name] ?? ''} />
    </svg>
  );
}
