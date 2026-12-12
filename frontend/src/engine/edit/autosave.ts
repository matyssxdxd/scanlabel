// Autosave: tiles whose labels or persisted flags changed are sent to the server as edit frames
// (docs/FORMAT.md). Selection bits are client-only and masked off.

import { PERSISTED_FLAGS, type CloudShared } from '../scene/cloud';

export const ATTR_CLASS = 0;
export const ATTR_FLAGS = 1;

/** Encode edit frames for the given tiles (class + flags records per tile). */
export function encodeFrames(c: CloudShared, tiles: Iterable<number>): ArrayBuffer {
  const list = [...tiles];
  let size = 0;
  for (const t of list) size += 2 * (12 + pad4(c.tiles.count[t]));
  const buf = new ArrayBuffer(size);
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);
  let o = 0;
  for (const t of list) {
    const a = c.tiles.start[t], n = c.tiles.count[t];
    for (const attr of [ATTR_CLASS, ATTR_FLAGS]) {
      dv.setUint8(o, attr);
      dv.setUint32(o + 4, a, true);
      dv.setUint32(o + 8, n, true);
      o += 12;
      if (attr === ATTR_CLASS) u8.set(c.cls.subarray(a, a + n), o);
      else {
        const f = c.flags;
        for (let i = 0; i < n; i++) u8[o + i] = f[a + i] & PERSISTED_FLAGS;
      }
      o += pad4(n);
    }
  }
  return buf;
}

/** Inverse of encodeFrames, used by tests. */
export function decodeFrames(buf: ArrayBuffer): { attr: number; start: number; data: Uint8Array }[] {
  const dv = new DataView(buf);
  const out: { attr: number; start: number; data: Uint8Array }[] = [];
  let o = 0;
  while (o < buf.byteLength) {
    const attr = dv.getUint8(o), start = dv.getUint32(o + 4, true), n = dv.getUint32(o + 8, true);
    o += 12;
    out.push({ attr, start, data: new Uint8Array(buf, o, n) });
    o += pad4(n);
  }
  return out;
}

const pad4 = (n: number) => (n + 3) & ~3;

export type SaveState = 'saved' | 'dirty' | 'saving' | 'error';

export class Autosave {
  private dirty = new Set<number>();
  private timer: ReturnType<typeof setTimeout> | null = null;
  private inflight: Promise<void> | null = null;
  state: SaveState = 'saved';
  lastError: string | null = null;

  constructor(private cloud: CloudShared, private send: (body: ArrayBuffer) => Promise<unknown>,
    private onState: (s: SaveState) => void, private delayMs = 1500) {}

  mark(tiles: Iterable<number>) {
    let any = false;
    for (const t of tiles) { this.dirty.add(t); any = true; }
    if (!any) return;
    this.set('dirty');
    if (this.timer) clearTimeout(this.timer);
    this.timer = setTimeout(() => { this.timer = null; void this.flush(); }, this.delayMs);
  }

  /** Send everything that is dirty now; resolves when the server has it. */
  async flush(): Promise<void> {
    if (this.inflight) await this.inflight;
    if (!this.dirty.size) return;
    const tiles = [...this.dirty];
    this.dirty.clear();
    this.set('saving');
    this.inflight = (async () => {
      // send in batches of ~16 MB so one request never gets huge
      let batch: number[] = [], bytes = 0;
      const sendBatch = async () => { if (batch.length) await this.send(encodeFrames(this.cloud, batch)); batch = []; bytes = 0; };
      try {
        for (const t of tiles) {
          batch.push(t);
          bytes += 2 * this.cloud.tiles.count[t];
          if (bytes > 16 << 20) await sendBatch();
        }
        await sendBatch();
        this.lastError = null;
        this.set(this.dirty.size ? 'dirty' : 'saved');
      } catch (err) {
        for (const t of tiles) this.dirty.add(t);
        this.lastError = String((err as Error).message || err);
        this.set('error');
        if (!this.timer) this.timer = setTimeout(() => { this.timer = null; void this.flush(); }, 5000);
      }
    })();
    await this.inflight;
    this.inflight = null;
  }

  get pending() { return this.dirty.size > 0 || this.inflight !== null; }

  private set(s: SaveState) { this.state = s; this.onState(s); }
}
