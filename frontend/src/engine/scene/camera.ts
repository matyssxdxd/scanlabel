// Orbit camera, z up. Position = target + distance * direction(yaw, pitch).

import { clamp, lookAt, multiply, perspective, frustumPlanes, invert, mat4, v3, type Mat4, type Vec3 } from '../math';

export class OrbitCamera {
  target: Vec3 = [0, 0, 0];
  distance = 10;
  yaw = -Math.PI / 4;     // around z
  pitch = 0.6;            // elevation, radians
  fovY = (55 * Math.PI) / 180;
  aspect = 1;
  sceneRadius = 10;
  version = 0;            // bumps on every change

  view: Mat4 = mat4();
  proj: Mat4 = mat4();
  viewProj: Mat4 = mat4();
  invViewProj: Mat4 = mat4();
  planes: Float64Array = new Float64Array(24);
  near = 0.05;
  far = 1000;

  get eye(): Vec3 {
    const cp = Math.cos(this.pitch);
    return [
      this.target[0] + this.distance * cp * Math.cos(this.yaw),
      this.target[1] + this.distance * cp * Math.sin(this.yaw),
      this.target[2] + this.distance * Math.sin(this.pitch),
    ];
  }

  /** Recompute matrices; call after changing parameters. */
  update() {
    this.pitch = clamp(this.pitch, -Math.PI / 2 + 1e-3, Math.PI / 2 - 1e-3);
    this.distance = clamp(this.distance, 0.02, this.sceneRadius * 20 + 10);
    this.near = clamp(this.distance * 0.005, 0.005, 1);
    this.far = Math.max(this.distance + this.sceneRadius * 4, 50);
    lookAt(this.eye, this.target, [0, 0, 1], this.view);
    perspective(this.fovY, this.aspect, this.near, this.far, this.proj);
    multiply(this.proj, this.view, this.viewProj);
    invert(this.viewProj, this.invViewProj);
    this.planes = frustumPlanes(this.viewProj);
    this.version++;
  }

  /** Pixels per metre at distance 1 for a viewport of height h. */
  pxPerUnit(h: number) { return h / (2 * Math.tan(this.fovY / 2)); }

  /** World ray through a pixel (CSS px within a w x h viewport). */
  ray(px: number, py: number, w: number, h: number): { o: Vec3; d: Vec3 } {
    const nx = (px / w) * 2 - 1, ny = 1 - (py / h) * 2;
    const m = this.invViewProj;
    const un = (x: number, y: number, z: number): Vec3 => {
      const ww = m[3] * x + m[7] * y + m[11] * z + m[15];
      return [(m[0] * x + m[4] * y + m[8] * z + m[12]) / ww, (m[1] * x + m[5] * y + m[9] * z + m[13]) / ww, (m[2] * x + m[6] * y + m[10] * z + m[14]) / ww];
    };
    const a = un(nx, ny, -1), b = un(nx, ny, 1);
    return { o: a, d: v3.norm(v3.sub(b, a)) };
  }

  /** Frame a bounding box from the current direction. */
  frame(mn: Vec3, mx: Vec3) {
    this.target = v3.scale(v3.add(mn, mx), 0.5);
    const r = Math.max(v3.dist(mn, mx) / 2, 0.5);
    this.distance = (r / Math.sin(this.fovY / 2)) * 0.9;
    this.update();
  }

  setView(kind: 'top' | 'front' | 'side' | 'iso' | 'bottom') {
    const map = { top: [-Math.PI / 2, Math.PI / 2], bottom: [-Math.PI / 2, -Math.PI / 2], front: [-Math.PI / 2, 0.02], side: [0, 0.02], iso: [-Math.PI / 4, 0.6] };
    [this.yaw, this.pitch] = map[kind];
    this.update();
  }
}
