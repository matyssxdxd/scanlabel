// Raw WebGL2 point renderer. Points live in pages (contiguous runs of whole tiles, <= PAGE_POINTS) with
// separate buffers per attribute so label/flag edits never touch positions. Each frame draws a list of
// tile ranges with per-tile uniforms (origin, step, point size). Rendering goes into an offscreen target
// (colour + point id + depth); a composite pass (with eye-dome lighting) puts it on screen.

import type { CloudShared, TileTable } from '../scene/cloud';
import { COMPOSITE_FS, POINT_FS, POINT_VS, QUAD_VS } from './shaders';

export const PAGE_POINTS = 4_000_000;

export interface Page {
  first: number; last: number;   // tile index range [first, last)
  start: number; count: number;  // point range
  vao: WebGLVertexArrayObject;
  pos: WebGLBuffer; int: WebGLBuffer; rgb: WebGLBuffer | null; cls: WebGLBuffer; flags: WebGLBuffer;
  loaded: boolean;
}

export interface Target {
  fbo: WebGLFramebuffer; color: WebGLTexture; id: WebGLTexture; depth: WebGLTexture; w: number; h: number;
}

export interface DrawItem { tile: number; first: number; count: number; size: number }

export interface FrameUniforms {
  viewProj: Float32Array; mode: number; zRange: [number, number];
  clip: { min: number[]; max: number[] } | null; selColor: [number, number, number]; hoverClass: number;
}

function compile(gl: WebGL2RenderingContext, type: number, src: string) {
  const s = gl.createShader(type)!;
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('shader: ' + gl.getShaderInfoLog(s));
  return s;
}

function program(gl: WebGL2RenderingContext, vs: string, fs: string) {
  const p = gl.createProgram()!;
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('link: ' + gl.getProgramInfoLog(p));
  const u: Record<string, WebGLUniformLocation | null> = {};
  const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) {
    const info = gl.getActiveUniform(p, i)!;
    u[info.name.replace(/\[0\]$/, '')] = gl.getUniformLocation(p, info.name);
  }
  return { p, u };
}

export class Renderer {
  readonly gl: WebGL2RenderingContext;
  readonly gpuName: string;
  private pointProg: ReturnType<typeof program>;
  private compProg: ReturnType<typeof program>;
  private lut: WebGLTexture;
  private emptyVao: WebGLVertexArrayObject;
  targets: [Target, Target] | null = null;
  pages: Page[] = [];
  pageOfTile = new Int32Array(0);
  // overview: the first ovCount[t] points of every tile, at ovOffset[t] in its own buffers
  overview: { vao: WebGLVertexArrayObject; bufs: WebGLBuffer[]; offset: Uint32Array; count: Uint32Array } | null = null;
  private tiles: TileTable | null = null;
  private pbo: WebGLBuffer;
  private pending: { sync: WebGLSync; w: number; h: number; x: number; y: number; cb: (ids: Uint32Array) => void } | null = null;
  maxPointSize: number;

  constructor(readonly canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl2', {
      antialias: false, depth: false, stencil: false, alpha: false, premultipliedAlpha: false,
      preserveDrawingBuffer: false, powerPreference: 'high-performance', desynchronized: true,
    });
    if (!gl) throw new Error('WebGL2 is not available in this browser.');
    this.gl = gl;
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    this.gpuName = dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)) : String(gl.getParameter(gl.RENDERER));
    if (/swiftshader|llvmpipe|software|softpipe/i.test(this.gpuName)) {
      throw new Error(`Hardware acceleration is off (renderer: ${this.gpuName}). Enable it in the browser settings; ` +
        'drawing millions of points in software would saturate the CPU.');
    }
    this.pointProg = program(gl, POINT_VS, POINT_FS);
    this.compProg = program(gl, QUAD_VS, COMPOSITE_FS);
    this.emptyVao = gl.createVertexArray()!;
    this.lut = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.lut);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(1024));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    this.pbo = gl.createBuffer()!;
    const range = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE) as Float32Array;
    this.maxPointSize = range ? range[1] : 64;
  }

  // ------------------------------------------------------------------ targets
  resize(w: number, h: number) {
    const gl = this.gl;
    if (this.targets && this.targets[0].w === w && this.targets[0].h === h) return;
    if (this.targets) for (const t of this.targets) {
      gl.deleteFramebuffer(t.fbo); gl.deleteTexture(t.color); gl.deleteTexture(t.id); gl.deleteTexture(t.depth);
    }
    const make = (): Target => {
      const tex = (internal: number, format: number, type: number) => {
        const t = gl.createTexture()!;
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texStorage2D(gl.TEXTURE_2D, 1, internal, w, h);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        void format; void type;
        return t;
      };
      const color = tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
      const id = tex(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
      const depth = tex(gl.DEPTH_COMPONENT32F, gl.DEPTH_COMPONENT, gl.FLOAT);
      const fbo = gl.createFramebuffer()!;
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, color, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, id, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depth, 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      const st = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      if (st !== gl.FRAMEBUFFER_COMPLETE) throw new Error('framebuffer incomplete: ' + st);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return { fbo, color, id, depth, w, h };
    };
    this.targets = [make(), make()];
    this.cancelReadback();
  }

  swapTargets() {
    if (this.targets) this.targets = [this.targets[1], this.targets[0]];
  }

  clear(t: Target, scissor?: [number, number, number, number]) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbo);
    gl.viewport(0, 0, t.w, t.h);
    if (scissor) { gl.enable(gl.SCISSOR_TEST); gl.scissor(...scissor); }
    gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
    gl.clearBufferfv(gl.COLOR, 1, [1, 1, 1, 1]);
    gl.clearBufferfv(gl.DEPTH, 0, [1]);
    if (scissor) gl.disable(gl.SCISSOR_TEST);
  }

  // ------------------------------------------------------------------ data
  /** Create (empty) GPU pages for a cloud. */
  setup(c: CloudShared, hasRgb: boolean) {
    this.dispose();
    const gl = this.gl;
    const T = c.tiles;
    this.tiles = T;
    this.pageOfTile = new Int32Array(T.nTiles);
    let first = 0;
    while (first < T.nTiles) {
      let last = first, cnt = 0;
      while (last < T.nTiles && (last === first || cnt + T.count[last] <= PAGE_POINTS)) { cnt += T.count[last]; last++; }
      const start = T.start[first];
      const mk = (bytes: number, usage: number) => {
        const b = gl.createBuffer()!;
        gl.bindBuffer(gl.ARRAY_BUFFER, b);
        gl.bufferData(gl.ARRAY_BUFFER, Math.max(bytes, 4), usage);
        return b;
      };
      const page: Page = {
        first, last, start, count: cnt, loaded: false,
        vao: gl.createVertexArray()!,
        pos: mk(cnt * 6, gl.STATIC_DRAW), int: mk(cnt, gl.STATIC_DRAW), rgb: hasRgb ? mk(cnt * 3, gl.STATIC_DRAW) : null,
        cls: mk(cnt, gl.DYNAMIC_DRAW), flags: mk(cnt, gl.DYNAMIC_DRAW),
      };
      this.bindVao(page.vao, page.pos, page.int, page.rgb, page.cls, page.flags);
      for (let t = first; t < last; t++) this.pageOfTile[t] = this.pages.length;
      this.pages.push(page);
      first = last;
    }
  }

  private bindVao(vao: WebGLVertexArrayObject, pos: WebGLBuffer, int: WebGLBuffer, rgb: WebGLBuffer | null, cls: WebGLBuffer, flags: WebGLBuffer) {
    const gl = this.gl;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, pos);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.UNSIGNED_SHORT, false, 6, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, int);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 1, gl.UNSIGNED_BYTE, true, 1, 0);
    if (rgb) {
      gl.bindBuffer(gl.ARRAY_BUFFER, rgb);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 3, gl.UNSIGNED_BYTE, true, 3, 0);
    } else {
      gl.disableVertexAttribArray(2);
      gl.vertexAttrib3f(2, 0.8, 0.8, 0.8);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, cls);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribIPointer(3, 1, gl.UNSIGNED_BYTE, 1, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, flags);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribIPointer(4, 1, gl.UNSIGNED_BYTE, 1, 0);
    gl.bindVertexArray(null);
  }

  /** Upload one page's static attributes (views into page-local data). */
  uploadPage(p: number, pos: Uint16Array, int: Uint8Array, rgb: Uint8Array | null, c: CloudShared) {
    const gl = this.gl, page = this.pages[p];
    gl.bindBuffer(gl.ARRAY_BUFFER, page.pos); gl.bufferSubData(gl.ARRAY_BUFFER, 0, pos);
    gl.bindBuffer(gl.ARRAY_BUFFER, page.int); gl.bufferSubData(gl.ARRAY_BUFFER, 0, int);
    if (rgb && page.rgb) { gl.bindBuffer(gl.ARRAY_BUFFER, page.rgb); gl.bufferSubData(gl.ARRAY_BUFFER, 0, rgb); }
    this.uploadAttrs(p, c, page.start, page.count);
    page.loaded = true;
  }

  /** Re-upload class + flags for a point range inside page p. */
  uploadAttrs(p: number, c: CloudShared, start: number, count: number) {
    const gl = this.gl, page = this.pages[p];
    const off = start - page.start;
    gl.bindBuffer(gl.ARRAY_BUFFER, page.cls); gl.bufferSubData(gl.ARRAY_BUFFER, off, c.cls, start, count);
    gl.bindBuffer(gl.ARRAY_BUFFER, page.flags); gl.bufferSubData(gl.ARRAY_BUFFER, off, c.flags, start, count);
  }

  /** Upload class/flags of tiles (after edits); also patches the overview copy. */
  uploadTiles(c: CloudShared, tiles: Iterable<number>) {
    const T = c.tiles;
    const ov = this.overview;
    for (const t of tiles) {
      const p = this.pageOfTile[t];
      if (this.pages[p]?.loaded) this.uploadAttrs(p, c, T.start[t], T.count[t]);
      if (ov && ov.count[t]) {
        const gl = this.gl;
        gl.bindBuffer(gl.ARRAY_BUFFER, ov.bufs[3]); gl.bufferSubData(gl.ARRAY_BUFFER, ov.offset[t], c.cls, T.start[t], ov.count[t]);
        gl.bindBuffer(gl.ARRAY_BUFFER, ov.bufs[4]); gl.bufferSubData(gl.ARRAY_BUFFER, ov.offset[t], c.flags, T.start[t], ov.count[t]);
      }
    }
  }

  /** Overview buffers: pos/int/rgb from overview.bin, class/flags gathered from the cloud. */
  setOverview(c: CloudShared, counts: Uint32Array, pos: Uint16Array, int: Uint8Array, rgb: Uint8Array | null) {
    const gl = this.gl;
    const T = c.tiles;
    const offset = new Uint32Array(T.nTiles);
    let m = 0;
    for (let t = 0; t < T.nTiles; t++) { offset[t] = m; m += counts[t]; }
    const cls = new Uint8Array(m), flags = new Uint8Array(m);
    for (let t = 0; t < T.nTiles; t++) {
      cls.set(c.cls.subarray(T.start[t], T.start[t] + counts[t]), offset[t]);
      flags.set(c.flags.subarray(T.start[t], T.start[t] + counts[t]), offset[t]);
    }
    const mk = (data: ArrayBufferView, usage: number) => {
      const b = gl.createBuffer()!;
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, usage);
      return b;
    };
    const bufs = [mk(pos, gl.STATIC_DRAW), mk(int, gl.STATIC_DRAW), rgb ? mk(rgb, gl.STATIC_DRAW) : null, mk(cls, gl.DYNAMIC_DRAW), mk(flags, gl.DYNAMIC_DRAW)];
    const vao = gl.createVertexArray()!;
    this.bindVao(vao, bufs[0]!, bufs[1]!, bufs[2], bufs[3]!, bufs[4]!);
    this.overview = { vao, bufs: bufs as WebGLBuffer[], offset, count: counts };
  }

  dropOverview() {
    if (!this.overview) return;
    const gl = this.gl;
    for (const b of this.overview.bufs) if (b) gl.deleteBuffer(b);
    gl.deleteVertexArray(this.overview.vao);
    this.overview = null;
  }

  get allLoaded() { return this.pages.length > 0 && this.pages.every((p) => p.loaded); }

  setLut(rgba: Uint8Array) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.lut);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, 1, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
  }

  // ------------------------------------------------------------------ drawing
  /** Draw tile ranges into a target. Items are drawn in the given order (front to back is best). */
  draw(t: Target, items: DrawItem[], u: FrameUniforms, scissor?: [number, number, number, number]) {
    const gl = this.gl, T = this.tiles;
    if (!T) return;
    const P = this.pointProg;
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbo);
    gl.viewport(0, 0, t.w, t.h);
    if (scissor) { gl.enable(gl.SCISSOR_TEST); gl.scissor(...scissor); }
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.useProgram(P.p);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.lut);
    gl.uniform1i(P.u.uLut, 0);
    gl.uniformMatrix4fv(P.u.uViewProj, false, u.viewProj);
    gl.uniform1i(P.u.uMode, u.mode);
    gl.uniform2f(P.u.uZRange, u.zRange[0], u.zRange[1]);
    gl.uniform1i(P.u.uClip, u.clip ? 1 : 0);
    if (u.clip) { gl.uniform3fv(P.u.uClipMin, u.clip.min); gl.uniform3fv(P.u.uClipMax, u.clip.max); }
    gl.uniform3fv(P.u.uSelColor, u.selColor);
    gl.uniform1i(P.u.uHoverClass, u.hoverClass);

    // group by source (page or overview) to minimise VAO switches; keep order within a group
    let curVao: WebGLVertexArrayObject | null = null;
    const ov = this.overview;
    let lastSize = -1;
    for (const it of items) {
      if (it.count <= 0) continue;
      const p = this.pageOfTile[it.tile];
      const page = this.pages[p];
      let vao: WebGLVertexArrayObject, first: number, idBase: number;
      if (page.loaded) {
        vao = page.vao;
        first = T.start[it.tile] - page.start + it.first;
        idBase = page.start;
      } else if (ov) {
        const n = ov.count[it.tile];
        if (it.first >= n) continue;
        it.count = Math.min(it.count, n - it.first);
        vao = ov.vao;
        first = ov.offset[it.tile] + it.first;
        idBase = T.start[it.tile] - ov.offset[it.tile];
      } else continue;
      if (vao !== curVao) { gl.bindVertexArray(vao); curVao = vao; }
      gl.uniform4f(P.u.uTile, T.origin[it.tile * 3], T.origin[it.tile * 3 + 1], T.origin[it.tile * 3 + 2], T.step[it.tile]);
      gl.uniform1i(P.u.uIdBase, idBase);
      if (it.size !== lastSize) { gl.uniform1f(P.u.uSize, Math.min(it.size, this.maxPointSize)); lastSize = it.size; }
      gl.drawArrays(gl.POINTS, first, it.count);
    }
    gl.bindVertexArray(null);
    if (scissor) gl.disable(gl.SCISSOR_TEST);
  }

  composite(t: Target, opts: { edl: boolean; strength: number; radius: number; near: number; far: number; bg: [number, number, number] }) {
    const gl = this.gl, C = this.compProg;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(C.p);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t.color); gl.uniform1i(C.u.tColor, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, t.depth); gl.uniform1i(C.u.tDepth, 1);
    gl.uniform2f(C.u.uTexel, 1 / t.w, 1 / t.h);
    gl.uniform1f(C.u.uStrength, opts.strength);
    gl.uniform1f(C.u.uRadius, opts.radius);
    gl.uniform1f(C.u.uNear, opts.near);
    gl.uniform1f(C.u.uFar, opts.far);
    gl.uniform1i(C.u.uEdl, opts.edl ? 1 : 0);
    gl.uniform3fv(C.u.uBg, opts.bg);
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
    gl.activeTexture(gl.TEXTURE0);
  }

  // ------------------------------------------------------------------ GPU timing
  private timerExt: any = undefined;
  private timers: { q: WebGLQuery; cb: (ms: number) => void }[] = [];
  private activeTimer: WebGLQuery | null = null;

  /** Start timing GPU work (no-op without EXT_disjoint_timer_query_webgl2). */
  beginTimer(): boolean {
    if (this.timerExt === undefined) this.timerExt = this.gl.getExtension('EXT_disjoint_timer_query_webgl2');
    if (!this.timerExt || this.activeTimer || this.timers.length > 8) return false;
    const q = this.gl.createQuery()!;
    this.gl.beginQuery(this.timerExt.TIME_ELAPSED_EXT, q);
    this.activeTimer = q;
    return true;
  }

  endTimer(cb: (ms: number) => void) {
    if (!this.activeTimer) return;
    this.gl.endQuery(this.timerExt.TIME_ELAPSED_EXT);
    this.timers.push({ q: this.activeTimer, cb });
    this.activeTimer = null;
  }

  /** Deliver finished timer results; call once per frame. */
  pollTimers() {
    const gl = this.gl, ext = this.timerExt;
    if (!ext || !this.timers.length) return;
    const disjoint = gl.getParameter(ext.GPU_DISJOINT_EXT);
    while (this.timers.length) {
      const t = this.timers[0];
      if (!gl.getQueryParameter(t.q, gl.QUERY_RESULT_AVAILABLE)) break;
      this.timers.shift();
      const ns = gl.getQueryParameter(t.q, gl.QUERY_RESULT) as number;
      gl.deleteQuery(t.q);
      if (!disjoint) t.cb(ns / 1e6);
    }
  }

  // ------------------------------------------------------------------ id readback
  /** Start an async read of the id buffer (or a sub-rectangle, GL coordinates). */
  readIds(t: Target, cb: (ids: Uint32Array, x: number, y: number, w: number, h: number) => void, rect?: [number, number, number, number]) {
    const gl = this.gl;
    this.cancelReadback();
    const [x, y, w, h] = rect ?? [0, 0, t.w, t.h];
    if (w <= 0 || h <= 0) return;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, t.fbo);
    gl.readBuffer(gl.COLOR_ATTACHMENT1);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo);
    gl.bufferData(gl.PIXEL_PACK_BUFFER, w * h * 4, gl.STREAM_READ);
    gl.readPixels(x, y, w, h, gl.RGBA, gl.UNSIGNED_BYTE, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0)!;
    gl.flush();
    this.pending = { sync, x, y, w, h, cb: (ids) => cb(ids, x, y, w, h) };
  }

  /** Poll the pending readback; call once per frame. */
  pollReadback() {
    const p = this.pending;
    if (!p) return;
    const gl = this.gl;
    const st = gl.clientWaitSync(p.sync, 0, 0);
    if (st === gl.TIMEOUT_EXPIRED) return;
    gl.deleteSync(p.sync);
    this.pending = null;
    if (st === gl.WAIT_FAILED) return;
    const ids = new Uint32Array(p.w * p.h);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo);
    gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, ids);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    p.cb(ids);
  }

  /** Synchronous read of a small id rectangle (fallback when no snapshot exists). */
  readIdsSync(t: Target, x: number, y: number, w: number, h: number): Uint32Array {
    const gl = this.gl;
    const out = new Uint8Array(w * h * 4);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, t.fbo);
    gl.readBuffer(gl.COLOR_ATTACHMENT1);
    gl.readPixels(x, y, w, h, gl.RGBA, gl.UNSIGNED_BYTE, out);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    return new Uint32Array(out.buffer);
  }

  cancelReadback() {
    if (this.pending) { this.gl.deleteSync(this.pending.sync); this.pending = null; }
  }

  dispose() {
    const gl = this.gl;
    for (const p of this.pages) {
      for (const b of [p.pos, p.int, p.rgb, p.cls, p.flags]) if (b) gl.deleteBuffer(b);
      gl.deleteVertexArray(p.vao);
    }
    this.pages = [];
    this.dropOverview();
    this.tiles = null;
  }
}
