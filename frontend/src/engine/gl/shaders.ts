// GLSL ES 3.00 shaders.

export const POINT_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
layout(location = 0) in vec3 aPos;      // uint16 quantized, unnormalized
layout(location = 1) in float aInt;     // uint8 normalized
layout(location = 2) in vec3 aRgb;      // uint8 normalized
layout(location = 3) in uint aCls;
layout(location = 4) in uint aFlags;

uniform mat4 uViewProj;
uniform vec4 uTile;          // origin.xyz, step
uniform float uSize;
uniform int uIdBase;
uniform int uMode;           // 0 class, 1 intensity, 2 rgb, 3 height, 4 class x intensity
uniform sampler2D uLut;      // 256x1: rgb = class colour, a = visible
uniform vec2 uZRange;
uniform bool uClip;
uniform vec3 uClipMin;
uniform vec3 uClipMax;
uniform vec3 uSelColor;
uniform int uHoverClass;     // highlight one class (-1 = off)

flat out vec3 vColor;
flat out uint vId;

vec3 turbo(float t) {
  t = clamp(t, 0.0, 1.0);
  return clamp(vec3(
    0.135 + t * (4.6 + t * (-42.3 + t * (130.6 + t * (-150.6 + t * 58.1)))),
    0.091 + t * (2.19 + t * (4.81 + t * (-14.0 + t * (4.21 + t * 2.77)))),
    0.107 + t * (12.6 + t * (-60.6 + t * (110.4 + t * (-89.9 + t * 27.3))))), 0.0, 1.0);
}

void cull() { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vColor = vec3(0.0); vId = 0xFFFFFFFFu; }

void main() {
  if ((aFlags & 3u) != 0u) { cull(); return; }        // deleted or hidden
  vec4 lut = texelFetch(uLut, ivec2(int(aCls), 0), 0);
  if (lut.a < 0.5) { cull(); return; }                // class hidden
  vec3 p = uTile.xyz + aPos * uTile.w;
  if (uClip && (any(lessThan(p, uClipMin)) || any(greaterThan(p, uClipMax)))) { cull(); return; }
  vec3 c;
  if (uMode == 0) c = lut.rgb;
  else if (uMode == 1) c = vec3(aInt);
  else if (uMode == 2) c = aRgb;
  else if (uMode == 3) c = turbo((p.z - uZRange.x) / max(uZRange.y - uZRange.x, 1e-6));
  else c = lut.rgb * (0.35 + 0.65 * aInt);
  if (uHoverClass >= 0 && int(aCls) == uHoverClass) c = mix(c, vec3(1.0), 0.45);
  if ((aFlags & 4u) != 0u) c = mix(c, uSelColor, 0.75);
  vColor = c;
  vId = uint(uIdBase + gl_VertexID);
  gl_Position = uViewProj * vec4(p, 1.0);
  gl_PointSize = uSize;
}`;

export const POINT_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
flat in vec3 vColor;
flat in uint vId;
layout(location = 0) out vec4 oColor;
layout(location = 1) out vec4 oId;
void main() {
  oColor = vec4(vColor, 1.0);
  oId = vec4(float(vId & 255u), float((vId >> 8) & 255u), float((vId >> 16) & 255u), float(vId >> 24)) / 255.0;
}`;

export const QUAD_VS = /* glsl */ `#version 300 es
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

// Composite to screen with optional eye-dome lighting: darkens pixels that sit behind their neighbours,
// giving depth cues to flat-coloured points without normals.
export const COMPOSITE_FS = /* glsl */ `#version 300 es
precision highp float;
uniform sampler2D tColor;
uniform sampler2D tDepth;
uniform vec2 uTexel;
uniform float uStrength;
uniform float uRadius;
uniform float uNear;
uniform float uFar;
uniform bool uEdl;
uniform vec3 uBg;
in vec2 vUv;
out vec4 oColor;
float logDepth(vec2 uv) {
  float d = texture(tDepth, uv).x;
  if (d >= 1.0) return 0.0;
  float z = (2.0 * uNear * uFar) / (uFar + uNear - (d * 2.0 - 1.0) * (uFar - uNear));
  return log2(z);
}
void main() {
  float d = texture(tDepth, vUv).x;
  if (d >= 1.0) { oColor = vec4(uBg, 1.0); return; }
  vec3 c = texture(tColor, vUv).rgb;
  if (!uEdl) { oColor = vec4(c, 1.0); return; }
  float ld = logDepth(vUv);
  vec2 offs[8] = vec2[8](vec2(1,0), vec2(-1,0), vec2(0,1), vec2(0,-1),
                         vec2(0.7071,0.7071), vec2(-0.7071,0.7071), vec2(0.7071,-0.7071), vec2(-0.7071,-0.7071));
  float sum = 0.0;
  for (int i = 0; i < 8; i++) {
    float n = logDepth(vUv + offs[i] * uTexel * uRadius);
    if (n != 0.0) sum += max(0.0, ld - n);
  }
  float shade = exp(-sum / 8.0 * 300.0 * uStrength);
  oColor = vec4(c * shade, 1.0);
}`;
