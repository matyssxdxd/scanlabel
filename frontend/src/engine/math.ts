// Minimal column-major 4x4 matrix and vector helpers (Float64 for precision on the CPU side).

export type Vec3 = [number, number, number];
export type Mat4 = Float64Array; // column-major, 16 entries

export const v3 = {
  add: (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  scale: (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  len: (a: Vec3) => Math.hypot(a[0], a[1], a[2]),
  norm: (a: Vec3): Vec3 => {
    const l = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / l, a[1] / l, a[2] / l];
  },
  dist: (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]),
  lerp: (a: Vec3, b: Vec3, t: number): Vec3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t],
};

export function mat4(): Mat4 {
  const m = new Float64Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}

export function perspective(fovY: number, aspect: number, near: number, far: number, out = mat4()): Mat4 {
  const f = 1 / Math.tan(fovY / 2);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) / (near - far);
  out[11] = -1;
  out[14] = (2 * far * near) / (near - far);
  return out;
}

export function lookAt(eye: Vec3, target: Vec3, up: Vec3, out = mat4()): Mat4 {
  let z = v3.sub(eye, target);
  z = v3.norm(z);
  let x = v3.cross(up, z);
  if (v3.len(x) < 1e-9) x = v3.cross([0, 1, 0], z);
  x = v3.norm(x);
  const y = v3.cross(z, x);
  out[0] = x[0]; out[1] = y[0]; out[2] = z[0]; out[3] = 0;
  out[4] = x[1]; out[5] = y[1]; out[6] = z[1]; out[7] = 0;
  out[8] = x[2]; out[9] = y[2]; out[10] = z[2]; out[11] = 0;
  out[12] = -v3.dot(x, eye); out[13] = -v3.dot(y, eye); out[14] = -v3.dot(z, eye); out[15] = 1;
  return out;
}

export function multiply(a: Mat4, b: Mat4, out = mat4()): Mat4 {
  const r = new Float64Array(16);
  for (let c = 0; c < 4; c++) {
    for (let rI = 0; rI < 4; rI++) {
      r[c * 4 + rI] = a[rI] * b[c * 4] + a[4 + rI] * b[c * 4 + 1] + a[8 + rI] * b[c * 4 + 2] + a[12 + rI] * b[c * 4 + 3];
    }
  }
  out.set(r);
  return out;
}

export function invert(m: Mat4, out = mat4()): Mat4 {
  const a = m;
  const b00 = a[0] * a[5] - a[1] * a[4], b01 = a[0] * a[6] - a[2] * a[4];
  const b02 = a[0] * a[7] - a[3] * a[4], b03 = a[1] * a[6] - a[2] * a[5];
  const b04 = a[1] * a[7] - a[3] * a[5], b05 = a[2] * a[7] - a[3] * a[6];
  const b06 = a[8] * a[13] - a[9] * a[12], b07 = a[8] * a[14] - a[10] * a[12];
  const b08 = a[8] * a[15] - a[11] * a[12], b09 = a[9] * a[14] - a[10] * a[13];
  const b10 = a[9] * a[15] - a[11] * a[13], b11 = a[10] * a[15] - a[11] * a[14];
  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det) return out.fill(0);
  det = 1 / det;
  const r = new Float64Array(16);
  r[0] = (a[5] * b11 - a[6] * b10 + a[7] * b09) * det;
  r[1] = (a[2] * b10 - a[1] * b11 - a[3] * b09) * det;
  r[2] = (a[13] * b05 - a[14] * b04 + a[15] * b03) * det;
  r[3] = (a[10] * b04 - a[9] * b05 - a[11] * b03) * det;
  r[4] = (a[6] * b08 - a[4] * b11 - a[7] * b07) * det;
  r[5] = (a[0] * b11 - a[2] * b08 + a[3] * b07) * det;
  r[6] = (a[14] * b02 - a[12] * b05 - a[15] * b01) * det;
  r[7] = (a[8] * b05 - a[10] * b02 + a[11] * b01) * det;
  r[8] = (a[4] * b10 - a[5] * b08 + a[7] * b06) * det;
  r[9] = (a[1] * b08 - a[0] * b10 - a[3] * b06) * det;
  r[10] = (a[12] * b04 - a[13] * b02 + a[15] * b00) * det;
  r[11] = (a[9] * b02 - a[8] * b04 - a[11] * b00) * det;
  r[12] = (a[5] * b07 - a[4] * b09 - a[6] * b06) * det;
  r[13] = (a[0] * b09 - a[1] * b07 + a[2] * b06) * det;
  r[14] = (a[13] * b01 - a[12] * b03 - a[14] * b00) * det;
  r[15] = (a[8] * b03 - a[9] * b01 + a[10] * b00) * det;
  out.set(r);
  return out;
}

/** Transform a point by a 4x4 matrix with perspective divide; returns [x, y, z, w] (w before divide). */
export function project(m: Mat4, x: number, y: number, z: number): [number, number, number, number] {
  const w = m[3] * x + m[7] * y + m[11] * z + m[15];
  return [
    (m[0] * x + m[4] * y + m[8] * z + m[12]) / w,
    (m[1] * x + m[5] * y + m[9] * z + m[13]) / w,
    (m[2] * x + m[6] * y + m[10] * z + m[14]) / w,
    w,
  ];
}

export function transformPoint(m: Mat4, p: Vec3): Vec3 {
  const [x, y, z] = project(m, p[0], p[1], p[2]);
  return [x, y, z];
}

/** Six frustum planes (a, b, c, d) from a view-projection matrix, normals pointing inward. */
export function frustumPlanes(m: Mat4): Float64Array {
  const p = new Float64Array(24);
  const rows = (r: number) => [m[r], m[4 + r], m[8 + r], m[12 + r]];
  const r0 = rows(0), r1 = rows(1), r2 = rows(2), r3 = rows(3);
  const sets = [
    [r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]],
    [r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]],
    [r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]],
    [r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]],
    [r3[0] + r2[0], r3[1] + r2[1], r3[2] + r2[2], r3[3] + r2[3]],
    [r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]],
  ];
  sets.forEach((s, i) => {
    const l = Math.hypot(s[0], s[1], s[2]) || 1;
    p.set([s[0] / l, s[1] / l, s[2] / l, s[3] / l], i * 4);
  });
  return p;
}

/** True when the AABB is at least partly inside all six planes. */
export function boxInFrustum(planes: Float64Array, mn: ArrayLike<number>, mx: ArrayLike<number>, o = 0): boolean {
  for (let i = 0; i < 6; i++) {
    const a = planes[i * 4], b = planes[i * 4 + 1], c = planes[i * 4 + 2], d = planes[i * 4 + 3];
    const x = a >= 0 ? mx[o] : mn[o];
    const y = b >= 0 ? mx[o + 1] : mn[o + 1];
    const z = c >= 0 ? mx[o + 2] : mn[o + 2];
    if (a * x + b * y + c * z + d < 0) return false;
  }
  return true;
}

export function distToBox(p: Vec3, mn: ArrayLike<number>, mx: ArrayLike<number>, o = 0): number {
  const dx = Math.max(mn[o] - p[0], 0, p[0] - mx[o]);
  const dy = Math.max(mn[o + 1] - p[1], 0, p[1] - mx[o + 1]);
  const dz = Math.max(mn[o + 2] - p[2], 0, p[2] - mx[o + 2]);
  return Math.hypot(dx, dy, dz);
}

export const clamp = (x: number, a: number, b: number) => (x < a ? a : x > b ? b : x);
