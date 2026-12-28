// Renderer for scenes with visibility lists ("vis" in scenes.json): draws only the splats that matter from where the camera is.
// Spark draws every splat in the view, also those behind walls (1-3 million here, 5-10 % of which reach the picture), and on
// weak devices has to merge splats to bound that, which blurs whatever is far away. Here the splats that each place needs were worked
// out beforehand (colab/pvs_build.py), so the original splats are drawn and there are fewer of them than after merging.
// - visworker.js holds the positions and lists, culls and sorts. Nothing is read back from the GPU.
// - The SOG images are used as textures as they are (24 bytes a splat, spherical harmonics as a palette).
// - Pass 1 (project): one texel a splat in drawing order: decode, colour for this direction, projection to a screen ellipse.
// - Pass 2 (draw): instanced quads, cut to where the splat is at least half a step of 8 bits. Same maths as Spark's shader.
// Everything is plain WebGL 2 between two calls of three.js; renderer.resetState() after each block.
import * as THREE from "three";

const W = 4096, COL = 1024, OW = 1024;      // splat textures: four columns of parts, each 1024 wide; width of the order texture
const PARTS = 32, MAXN = 1 << 21;             // an order entry: part number 5 bits, opacity of its cluster 6 bits, splat 21 bits
const CAP = 512;                            // a splat's radius on the screen is cut to this many pixels
const VS_FULL = `#version 300 es
void main() { gl_Position = vec4(vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0), 0.0, 1.0); }`;
const FS_PROJECT = (sh) => `#version 300 es
precision highp float; precision highp int; precision highp sampler2D; precision highp usampler2D;
#define SH ${sh}
uniform usampler2D order; uniform sampler2D meansL, meansU, quats, scales, sh0, labels, palette, books, table;
uniform mat4 view; uniform vec4 proj; uniform vec2 size; uniform vec3 eye; uniform int n; uniform float sd, blur, minA;
layout(location = 0) out uvec4 o0; layout(location = 1) out uvec2 o1;
const uvec4 NONE = uvec4(0x40000000u, 0x40000000u, 0u, 0u);      // centre at (2, 2), no axes
ivec4 b4(vec4 v) { return ivec4(v * 255.0 + 0.5); }
float book(int part, int k, int i) { return texelFetch(books, ivec2(k * 256 + i, part), 0).r; }
// What belongs to a part, one row each: 0-3 matrix part -> world, 4, 5 bounds, 6 gain and opacity, 7 atlas x, y, palette row, SH bands. A texture,
// because as uniforms it took 256 vectors, all that many phones have for a whole shader (Adreno 256; WebGL 2 promises 224).
vec4 tab(int part, int k) { return texelFetch(table, ivec2(k, part), 0); }
void main() {
  o0 = NONE; o1 = uvec2(0u);
  ivec2 px = ivec2(gl_FragCoord.xy); int i = px.y * ${OW} + px.x; if (i >= n) return;
  uint e = texelFetch(order, px, 0).r; int p = int(e >> 27), k = int(e & 0x1fffffu); vec4 look = tab(p, 6); ivec4 at = ivec4(tab(p, 7)); ivec2 t = at.xy + ivec2(k & ${COL - 1}, k >> 10);
  vec4 c0 = texelFetch(sh0, t, 0); float alpha = c0.a * look.w * float((e >> 21) & 63u) / 63.0; if (alpha < minA) return;
  mat4 M = mat4(tab(p, 0), tab(p, 1), tab(p, 2), tab(p, 3)); vec3 lo = tab(p, 4).xyz, hi = tab(p, 5).xyz;
  vec3 u = lo + (vec3(b4(texelFetch(meansL, t, 0)).rgb) + 256.0 * vec3(b4(texelFetch(meansU, t, 0)).rgb)) / 65535.0 * (hi - lo);
  vec3 q3 = sign(u) * (exp(abs(u)) - 1.0), w = (M * vec4(q3, 1.0)).xyz, c = (view * vec4(w, 1.0)).xyz;
  if (c.z >= -0.02) return;
  vec2 ndc = proj.xy * c.xy / -c.z; if (any(greaterThan(abs(ndc), 1.0 + ${(2 * CAP).toFixed(1)} / size))) return;
  vec4 Q = texelFetch(quats, t, 0); vec3 a = (Q.rgb - 0.5) * 1.41421356; float d = sqrt(max(0.0, 1.0 - dot(a, a))); int big = b4(Q).a - 252;
  vec4 q = big == 0 ? vec4(d, a) : big == 1 ? vec4(a.x, d, a.yz) : big == 2 ? vec4(a.xy, d, a.z) : vec4(a, d);      // w x y z
  ivec3 si = b4(texelFetch(scales, t, 0)).rgb; vec3 s = exp(vec3(book(p, 0, si.x), book(p, 0, si.y), book(p, 0, si.z)));
  mat3 R = mat3(1.0 - 2.0 * (q.z * q.z + q.w * q.w), 2.0 * (q.y * q.z + q.x * q.w), 2.0 * (q.y * q.w - q.x * q.z),
                2.0 * (q.y * q.z - q.x * q.w), 1.0 - 2.0 * (q.y * q.y + q.w * q.w), 2.0 * (q.z * q.w + q.x * q.y),
                2.0 * (q.y * q.w + q.x * q.z), 2.0 * (q.z * q.w - q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
  mat3 A = mat3(view) * mat3(M) * R; A[0] *= s.x; A[1] *= s.y; A[2] *= s.z;
  vec2 f = 0.5 * size * proj.xy / -c.z; vec3 jx = vec3(f.x, 0.0, f.x * c.x / -c.z), jy = vec3(0.0, f.y, f.y * c.y / -c.z);      // pixels per metre
  vec3 X = jx * A, Y = jy * A; float xx = dot(X, X), yy = dot(Y, Y), xy = dot(X, Y), det0 = xx * yy - xy * xy;
  xx += blur; yy += blur; float det = xx * yy - xy * xy; alpha *= sqrt(max(0.0, det0 / det)); if (alpha < minA) return;
  float mid = 0.5 * (xx + yy), h = 0.5 * (xx - yy), dl = sqrt(h * h + xy * xy), e1 = mid + dl, e2 = max(0.0, det / e1);
  vec2 v = h >= 0.0 ? vec2(dl + h, xy) : vec2(xy, dl - h); float vl = dot(v, v); v = vl > 0.0 ? v * inversesqrt(vl) : vec2(1.0, 0.0);
  float r = min(sd, sqrt(2.0 * log(alpha / minA)));      // beyond this the splat is under half a step of 8 bits
  float r1 = min(${CAP.toFixed(1)}, sd * sqrt(e1)) * r / sd, r2 = min(${CAP.toFixed(1)}, sd * sqrt(e2)) * r / sd;
  vec2 reach = sqrt(v * v * r1 * r1 + v.yx * v.yx * r2 * r2); if (any(greaterThan(abs(ndc), 1.0 + 2.0 * reach / size))) return;      // left out only when no part of it is in the picture
  ivec3 ci = b4(c0).rgb; vec3 rgb = 0.5 + 0.28209479177387814 * vec3(book(p, 1, ci.x), book(p, 1, ci.y), book(p, 1, ci.z));
#if SH > 0
  int bands = min(at.w, SH);
  if (bands > 0) {
    ivec2 lb = b4(texelFetch(labels, t, 0)).rg; int l = lb.x + 256 * lb.y, K = at.w == 3 ? 15 : at.w == 2 ? 8 : 3; ivec2 o = ivec2((l & 63) * K, at.z + (l >> 6));
    vec3 D = normalize((w - eye) * mat3(M)); float B[15];
    B[0] = -0.4886025 * D.y; B[1] = 0.4886025 * D.z; B[2] = -0.4886025 * D.x;
    B[3] = 1.0925485 * D.x * D.y; B[4] = -1.0925485 * D.y * D.z; B[5] = 0.3153915 * (3.0 * D.z * D.z - 1.0); B[6] = -1.0925485 * D.x * D.z; B[7] = 0.5462742 * (D.x * D.x - D.y * D.y);
    B[8] = -0.5900436 * D.y * (3.0 * D.x * D.x - D.y * D.y); B[9] = 2.8906114 * D.x * D.y * D.z; B[10] = -0.4570458 * D.y * (5.0 * D.z * D.z - 1.0); B[11] = 0.3731764 * D.z * (5.0 * D.z * D.z - 3.0);
    B[12] = -0.4570458 * D.x * (5.0 * D.z * D.z - 1.0); B[13] = 1.4453057 * D.z * (D.x * D.x - D.y * D.y); B[14] = -0.5900436 * D.x * (D.x * D.x - 3.0 * D.y * D.y);
    int m = bands == 3 ? 15 : bands == 2 ? 8 : 3;
    for (int j = 0; j < m; j++) { ivec3 g = b4(texelFetch(palette, o + ivec2(j, 0), 0)).rgb; rgb += B[j] * vec3(book(p, 2, g.x), book(p, 2, g.y), book(p, 2, g.z)); }
  }
#endif
  rgb = max(rgb, 0.0) * look.rgb;
  o0 = uvec4(floatBitsToUint(ndc), packHalf2x16(v * r1), packHalf2x16(vec2(v.y, -v.x) * r2));
  o1 = uvec2(packHalf2x16(rgb.rg), packHalf2x16(vec2(rgb.b, alpha)));
}`;
// The splat's ellipse is drawn as an octagon around it: 5 % more than its area instead of a square's 27 %. As a strip.
function octagon() { const r = 1 / Math.cos(Math.PI / 8); return [0, 1, 7, 2, 6, 3, 5, 4].map((i) => { const a = (Math.PI / 4) * i + Math.PI / 8; return `vec2(${(r * Math.cos(a)).toFixed(6)}, ${(r * Math.sin(a)).toFixed(6)})`; }).join(", "); }
const VS_DRAW = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D;
uniform usampler2D p0, p1; uniform vec2 size; uniform float sd, minA; uniform int from, dir;      // drawing order: from + dir * instance
out vec2 vU; flat out vec4 vC;
const vec2 O[8] = vec2[8](${octagon()});
void main() {
  int i = from + dir * gl_InstanceID; ivec2 t = ivec2(i & ${OW - 1}, i >> 10); uvec4 a = texelFetch(p0, t, 0); uvec2 b = texelFetch(p1, t, 0).rg; vec2 ba = unpackHalf2x16(b.y);
  vec2 k = O[gl_VertexID];
  vC = vec4(unpackHalf2x16(b.x), ba); vU = k * (ba.y > minA ? min(sd, sqrt(2.0 * log(ba.y / minA))) : 0.0);
  gl_Position = vec4(uintBitsToFloat(a.xy) + 2.0 / size * (k.x * unpackHalf2x16(a.z) + k.y * unpackHalf2x16(a.w)), 0.0, 1.0);
}`;
const FS_DRAW = `#version 300 es
precision highp float; in vec2 vU; flat in vec4 vC; out vec4 o;
void main() { float a = vC.a * exp(-0.5 * dot(vU, vU)); if (a < ${(0.5 / 255).toFixed(8)}) discard; o = vec4(vC.rgb * a, a); }`;

const FS_MASK = `#version 300 es
precision highp float; precision highp sampler2D; uniform sampler2D t; out vec4 o;
void main() { if (texelFetch(t, ivec2(gl_FragCoord.xy), 0).a < 0.99) discard; o = vec4(0.0); }`;
const FS_COPY = `#version 300 es
precision highp float; precision highp sampler2D; uniform sampler2D t; uniform float gain; out vec4 o;
void main() { o = texelFetch(t, ivec2(gl_FragCoord.xy), 0); if (o.a >= 0.99) o /= o.a; o.rgb *= gain; }`;      // the skipped last 1 % counts as more of the same

export const canVis = (renderer) => { const gl = renderer.getContext(); return gl instanceof WebGL2RenderingContext && gl.getParameter(gl.MAX_TEXTURE_SIZE) >= W && typeof OffscreenCanvas !== "undefined" && typeof DecompressionStream !== "undefined"; };

export class Vis {
  constructor({ renderer, camera, invalidate, sh = 3, slabs = 0, version = "" }) {
    this.slabs = slabs;      // front to back in this many steps; 0: back to front, straight into the picture
    Object.assign(this, { renderer, camera, invalidate, sh, gl: renderer.getContext() });
    this.worker = new Worker(new URL(`./visworker.js${version}`, import.meta.url), { type: "module" }); this.worker.onmessage = (e) => this._message(e.data);
    this.worker.onerror = (e) => this._fail(`worker: ${e.message}`);
    this.onFail = null; this.failed = ""; this.proved = false; this.strikes = 0;      // see _prove
    this.on = false; this.sent = 0; this.all = false; this.every = false; this.level = 1; this.max = 3e6; this.sd = Math.sqrt(8); this.n = 0; this.stats = {}; this.w = 1280; this.h = 720;
    this._reset();
  }
  _reset() { this.parts = []; this.wait = new Map(); this.lists = new Set(); this.order = null; this.fresh = null; this.asked = ""; this.seq = 0; this.busy = false; this.n = 0; this.has = []; this.drawn = null; this.gain = 1; }

  // ---- scene ----
  // cfg: { G, lists: { cell: url }, toBuilding: 4x4 column-major viewer -> building axes }, or { G, all: true }: no lists, every splat in the view is drawn; parts: scenes.json parts with cell, m, n
  open(cfg, parts) {
    this.close(); this.on = true; this.cfg = cfg; this.toB = new THREE.Matrix4(); if (cfg.toBuilding) this.toB.fromArray(cfg.toBuilding);
    const heights = [0, 0, 0, 0]; let pal = 0;      // where every part goes in the shared textures: the shortest column
    this.parts = parts.map((p, id) => { const h = Math.ceil(p.n / COL), c = heights.indexOf(Math.min(...heights)), q = { id, cell: p.cell, m: p.m, n: p.n, x: c * COL, y: heights[c], pal, ready: false, first: p.first ?? 0, gain: 1, opacity: 1 }; heights[c] += h; pal += p.palette ?? 1024; return q; });
    if (this.parts.length > PARTS || this.parts.some((p) => p.n > MAXN)) throw new Error("too many parts or splats in a part");
    this._make(Math.max(...heights), pal);
  }
  close() { if (this.on) { this.worker.postMessage({ t: "clear" }); this._drop(); } this.on = false; for (const w of this.wait.values()) w.reject(new Error("closed")); this._reset(); }
  loadPart(id, url, onProgress) {
    const p = this.parts[id], c = p.cell, G = this.cfg.G;
    if (!this.cfg.all && !this.lists.has(c)) { this.lists.add(c); this.worker.postMessage({ t: "list", cell: c, url: new URL(this.cfg.lists[c], document.baseURI).href }); }
    this.worker.postMessage({ t: "part", id, url: new URL(url, document.baseURI).href, cell: c, first: p.first, m: p.m, G });
    return new Promise((resolve, reject) => this.wait.set(id, { resolve, reject, onProgress }));
  }
  look(id, gain, opacity) { const p = this.parts[id]; if (p.gain !== gain || p.opacity !== opacity) { p.gain = gain; p.opacity = opacity; this.invalidate(); } }
  shows(cell) { return this.has.includes(cell); }      // are this cell's splats in the current order?
  _fail(why) { if (this.failed) return; this.failed = why; this.onFail?.(why); }      // the page then draws the scene with Spark
  idle() { return !this.busy && !this.fresh && !this.stats.fading; }

  _message(d) {
    if (d.t === "progress") this.wait.get(d.id)?.onProgress?.(d.got, d.tot);
    else if (d.t === "part") { const w = this.wait.get(d.id); if (!w || !this.on) { for (const b of Object.values(d.bm)) b.close(); return; } this.wait.delete(d.id); this._upload(d); this.asked = ""; w.resolve(d.n); this.invalidate(); }
    else if (d.t === "list") { this.asked = ""; this.invalidate(); }
    else if (d.t === "unfit") this._fail(d.why);
    else if (d.t === "failed") { console.error("vis", d.why); if (d.id === undefined || d.unfit) this._fail(d.why); if (d.id !== undefined) { this.wait.get(d.id)?.reject(new Error(d.why)); this.wait.delete(d.id); } }
    else if (d.t === "order") { this.busy = false; if (this.fresh) this._back(this.fresh.out); if (this.on) { this.fresh = d; this.stats = { ms: d.ms, n: d.n, level: d.level, fading: d.fading }; if (d.fading) this.asked = "";      // the next order goes on with the fading
       this.onOrder?.(d.ms); this.invalidate(); } else this._back(d.out); }
  }
  _back(out) { this.worker.postMessage({ t: "back", out }, [out.buffer]); }

  // ---- textures ----
  _tex(fmt, w, h) { const gl = this.gl, t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, fmt, w, h); for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST); for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE); return t; }
  _make(h, pal) {
    const gl = this.gl; this.T = {};      // the programs first: when one of them cannot be made, nothing has been allocated yet
    this.pro ??= this._program(VS_FULL, FS_PROJECT(this.sh)); this.drw ??= this._program(VS_DRAW, FS_DRAW); this.mask ??= this._program(VS_FULL, FS_MASK); this.copy ??= this._program(VS_FULL, FS_COPY);
    gl.activeTexture(gl.TEXTURE0);
    for (const k of ["means_l", "means_u", "quats", "scales", "sh0"]) this.T[k] = this._tex(gl.RGBA8, W, h);
    this.T.shN_labels = this._tex(gl.RGBA8, this.sh ? W : 1, this.sh ? h : 1); this.T.shN_centroids = this._tex(gl.RGBA8, this.sh ? 960 : 1, this.sh ? pal : 1); this.T.books = this._tex(gl.R32F, 768, PARTS); this.T.table = this._tex(gl.RGBA32F, 8, PARTS);
    this.fb = gl.createFramebuffer(); this.vao = gl.createVertexArray(); this.rows = 0;
    this.renderer.resetState();
  }
  _drop() { const gl = this.gl; for (const t of [...Object.values(this.T ?? {}), this.tOrder, this.t0, this.t1]) if (t) gl.deleteTexture(t); for (const f of [this.fb, this.fbC, this.fbM]) if (f) gl.deleteFramebuffer(f); if (this.rbD) gl.deleteRenderbuffer(this.rbD); if (this.tC) gl.deleteTexture(this.tC); this.fbC = this.fbM = this.rbD = this.tC = null; gl.deleteVertexArray(this.vao); this.T = null; this.tOrder = this.t0 = this.t1 = null; }
  _program(vs, fs) {
    const gl = this.gl, p = gl.createProgram();
    for (const [k, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) { const o = gl.createShader(k); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o)); gl.attachShader(p, o); }
    gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {}; for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) - 1; i >= 0; i--) { const a = gl.getActiveUniform(p, i); u[a.name.replace("[0]", "")] = gl.getUniformLocation(p, a.name); }
    return { p, u };
  }
  _upload({ id, meta, bm }) {
    const gl = this.gl, p = this.parts[id]; gl.activeTexture(gl.TEXTURE0); gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    for (const [k, v] of [[gl.UNPACK_FLIP_Y_WEBGL, false], [gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false], [gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE], [gl.UNPACK_ALIGNMENT, 4], [gl.UNPACK_ROW_LENGTH, 0], [gl.UNPACK_SKIP_ROWS, 0], [gl.UNPACK_SKIP_PIXELS, 0]]) gl.pixelStorei(k, v);
    for (const [k, b] of Object.entries(bm)) {
      if (k in this.T && (this.sh || !k.startsWith("shN"))) { gl.bindTexture(gl.TEXTURE_2D, this.T[k]); const c = k === "shN_centroids"; gl.texSubImage2D(gl.TEXTURE_2D, 0, c ? 0 : p.x, c ? p.pal : p.y, gl.RGBA, gl.UNSIGNED_BYTE, b); }
      b.close();
    }
    const f = new Float32Array(768); f.set(meta.scales, 0); f.set(meta.sh0, 256); if (meta.shN) f.set(meta.shN, 512);
    gl.bindTexture(gl.TEXTURE_2D, this.T.books); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, id, 768, 1, gl.RED, gl.FLOAT, f);
    p.bands = meta.bands; p.lo = meta.mins; p.hi = meta.maxs; p.ready = true; this.drawn = null; this.renderer.resetState();
  }
  _rows(rows) {      // order texture and the targets of pass 1, grown when needed
    if (rows <= this.rows) return; const gl = this.gl; this.rows = Math.ceil(rows * 1.3);
    for (const t of [this.tOrder, this.t0, this.t1]) if (t) gl.deleteTexture(t);
    this.tOrder = this._tex(gl.R32UI, OW, this.rows); this.t0 = this._tex(gl.RGBA32UI, OW, this.rows); this.t1 = this._tex(gl.RG32UI, OW, this.rows);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.t0, 0); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, this.t1, 0);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]); if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error("vis: incomplete framebuffer");
  }

  // ---- every frame ----
  // Asks the worker for a new order when the camera, the shown cells or the level changed since the last request.
  ask(cells, all = false) {      // all: every splat of these cells, not only what the lists say
    if (!this.on || this.busy) return; const every = !!this.cfg.all || this.every, soft = this.all && !all && !every; all ||= soft || every;
    const c = this.camera; c.updateMatrixWorld(); const e = c.matrixWorld.elements, P = c.projectionMatrix.elements, vx = 1 / P[0], vy = 1 / P[5], tx = 1.4 * vx, ty = 1.4 * vy, lim = (v, px) => Math.max(1.4, 1 + 2 * CAP / px) * v, lx = lim(vx, this.w), ly = lim(vy, this.h);
    const id = [cells.join(), all, soft, this.level, this.max, tx.toFixed(4), ty.toFixed(4), lx.toFixed(3), ly.toFixed(3), ...[0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14].map((i) => e[i].toFixed(4))].join(); if (id === this.asked) return;
    this.asked = id; this.busy = true; this.sent = performance.now(); const b = new THREE.Vector3(e[12], e[13], e[14]).applyMatrix4(this.toB);
    this.worker.postMessage({ t: "view", seq: ++this.seq, cells, all, soft, level: this.level, max: this.max, G: this.cfg.G, probe: !this.proved, pos: [e[12], e[13], e[14]], right: [e[0], e[1], e[2]], up: [e[4], e[5], e[6]], fwd: [-e[8], -e[9], -e[10]], tx, ty, vx, vy, lx, ly, b: b.toArray() });
  }
  // Automatic exposure goes on easing for seconds after the camera has stopped, and it only scales every colour by the same factor. The
  // splats in the slab buffer then stay as they are and only the composition is done again (a tenth of a frame's cost or less).
  _same(w, h) {
    const e = this.camera.matrixWorld.elements, P = this.camera.projectionMatrix.elements, shown = this.parts.filter((q) => q.ready && q.opacity > 0), ref = shown[0]?.gain || 1, o = this.drawn;
    const now = { key: [w, h, this.slabs, this.n, this.sd, P[0], P[5], ...e, ...shown.flatMap((q) => [q.id, q.opacity])].join(), ref, rel: shown.map((q) => q.gain / ref) };
    if (o && !this.fresh && this.slabs && this.half && o.key === now.key && now.rel.every((r, i) => Math.abs(r / o.rel[i] - 1) < 0.0005)) { this.gain = ref / o.ref; return true; }
    this.drawn = now; this.gain = 1; return false;
  }
  // Everything that goes into this renderer's own buffers. Call before the scene is drawn; w, h: size of the picture in pixels. The picture itself is then drawn in one
  // go (three.js the sky, draw() the splats over it): a phone's GPU works in tiles, and leaving the picture for the slabs and coming back to it made a
  // Pixel 10 lose a part of the tiles in Firefox (black or old blocks), besides writing the whole picture out and in again.
  prepare(w, h) { this.project(w, h); if (this.on && this.n && this.slabs && !this.kept) this._slabs(w, h); }
  // Pass 1.
  project(w, h) {
    this.w = w; this.h = h; if (!this.on) return; this.camera.updateMatrixWorld(); this.kept = this._same(w, h); if (this.kept) return;
    const gl = this.gl, d = this.fresh; gl.activeTexture(gl.TEXTURE0); gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    if (d) {
      const rows = Math.max(1, Math.ceil(d.n / OW)); this._rows(rows); gl.bindTexture(gl.TEXTURE_2D, this.tOrder);
      for (const [k, v] of [[gl.UNPACK_FLIP_Y_WEBGL, false], [gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false], [gl.UNPACK_ALIGNMENT, 4], [gl.UNPACK_ROW_LENGTH, 0]]) gl.pixelStorei(k, v);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, OW, rows, gl.RED_INTEGER, gl.UNSIGNED_INT, d.out); this.n = d.n; this.has = d.cells; this.fresh = null; this._back(d.out);
    }
    if (!this.n) { this.renderer.resetState(); return; }
    const c = this.camera, P = c.projectionMatrix.elements, { p, u } = this.pro, rows = Math.ceil(this.n / OW), T = this.T;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb); gl.viewport(0, 0, OW, rows); gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.disable(gl.SCISSOR_TEST); gl.disable(gl.CULL_FACE); gl.disable(gl.STENCIL_TEST); gl.colorMask(true, true, true, true); gl.useProgram(p); gl.bindVertexArray(this.vao);
    gl.invalidateFramebuffer(gl.FRAMEBUFFER, [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    [["order", this.tOrder], ["meansL", T.means_l], ["meansU", T.means_u], ["quats", T.quats], ["scales", T.scales], ["sh0", T.sh0], ["labels", T.shN_labels], ["palette", T.shN_centroids], ["books", T.books], ["table", T.table]].forEach(([k, t], i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); if (u[k]) gl.uniform1i(u[k], i); });
    const tab = new Float32Array(32 * PARTS);
    for (const q of this.parts) if (q.ready) { const o = 32 * q.id; tab.set(q.m, o); tab.set(q.lo, o + 16); tab.set(q.hi, o + 20); tab.set([q.gain, q.gain, q.gain, q.opacity, q.x, q.y, q.pal, q.bands], o + 24); }
    for (const [k, v] of [[gl.UNPACK_FLIP_Y_WEBGL, false], [gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false], [gl.UNPACK_ALIGNMENT, 4], [gl.UNPACK_ROW_LENGTH, 0]]) gl.pixelStorei(k, v);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, T.table); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 8, PARTS, gl.RGBA, gl.FLOAT, tab); gl.bindTexture(gl.TEXTURE_2D, this.tOrder);
    c.updateMatrixWorld(); gl.uniformMatrix4fv(u.view, false, c.matrixWorldInverse.elements); gl.uniform4f(u.proj, P[0], P[5], 0, 0); gl.uniform2f(u.size, w, h); if (u.eye) gl.uniform3f(u.eye, c.matrixWorld.elements[12], c.matrixWorld.elements[13], c.matrixWorld.elements[14]);
    gl.uniform1i(u.n, this.n); gl.uniform1f(u.sd, this.sd); gl.uniform1f(u.blur, 0.3); gl.uniform1f(u.minA, 0.5 / 255);
    gl.drawArrays(gl.TRIANGLES, 0, 3); if (d?.probe && !this.proved) this._prove(d.probe); this.renderer.resetState();
  }
  // A driver can run pass 1 without an error and still leave every splat out (Firefox on a Pixel 10 did, when the parts' table was in uniforms).
  // So the first orders are checked: of one row of splats, the worker says how many centres are in the view; at least one has to have come through.
  _prove({ row, inside }) {
    if (inside < 64) return; const gl = this.gl, a = new Uint32Array(4 * OW);
    gl.readBuffer(gl.COLOR_ATTACHMENT0); gl.readPixels(0, row, OW, 1, gl.RGBA_INTEGER, gl.UNSIGNED_INT, a);
    for (let i = 0; i < a.length; i += 4) if (a[i] !== 0x40000000 && (a[i + 2] || a[i + 3])) { this.proved = true; return; }
    if (++this.strikes >= 3) this._fail("the GPU leaves out every splat"); else { this.asked = ""; this.invalidate(); }      // the camera may have turned away meanwhile: again
  }
  // Pass 2, onto the framebuffer that is bound (after three.js has drawn the sky into it).
  draw(w, h) {
    if (!this.on || !this.n) return;
    if (this.slabs) this._compose(w, h); else { const { gl, u } = this._splats(w, h); gl.uniform1i(u.from, 0); gl.uniform1i(u.dir, 1); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 8, this.n); this.renderer.resetState(); }
  }
  _splats(w, h) {      // the state for drawing splats
    const gl = this.gl, { p, u } = this.drw; gl.useProgram(p); gl.bindVertexArray(this.vao); gl.viewport(0, 0, w, h); gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE); gl.disable(gl.SCISSOR_TEST); gl.disable(gl.STENCIL_TEST); gl.colorMask(true, true, true, true);
    gl.enable(gl.BLEND); gl.blendEquation(gl.FUNC_ADD); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.t0); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.t1); gl.uniform1i(u.p0, 0); gl.uniform1i(u.p1, 1);
    gl.uniform2f(u.size, w, h); gl.uniform1f(u.sd, this.sd); gl.uniform1f(u.minA, 0.5 / 255); return { gl, p, u };
  }
  _slabs(w, h) {
    this._buffer(w, h); const { gl, p, u } = this._splats(w, h);
    // Front to back: indoors some 150 splats lie over each other in every pixel, and almost half of them behind what is already opaque. After
    // each slab the pixels that are 99 % covered get depth 0, and the GPU skips the later splats there. Then the result goes over the sky.
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbC); gl.clearColor(0, 0, 0, 0); gl.clearDepth(1); gl.depthMask(true); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.uniform1i(u.dir, -1); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, null);
    for (let k = 0; k < this.slabs; k++) {
      const a = Math.floor((this.n * k) / this.slabs), b = Math.floor((this.n * (k + 1)) / this.slabs);
      if (k) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbM); gl.useProgram(this.mask.p); gl.disable(gl.BLEND); gl.depthFunc(gl.ALWAYS); gl.depthMask(true); gl.depthRange(0, 0); gl.bindTexture(gl.TEXTURE_2D, this.tC); gl.uniform1i(this.mask.u.t, 2);
        gl.drawArrays(gl.TRIANGLES, 0, 3); gl.bindTexture(gl.TEXTURE_2D, null); gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbC); gl.useProgram(p);
      }
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE_MINUS_DST_ALPHA, gl.ONE); gl.depthFunc(gl.LESS); gl.depthMask(false); gl.depthRange(0, 1);
      gl.uniform1i(u.from, this.n - 1 - a); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 8, b - a);
    }
    gl.invalidateFramebuffer(gl.FRAMEBUFFER, [gl.DEPTH_ATTACHMENT]); gl.bindFramebuffer(gl.FRAMEBUFFER, null); this.renderer.resetState();
  }
  _compose(w, h) {
    const gl = this.gl, { p, u } = this.copy; gl.viewport(0, 0, w, h); gl.useProgram(p); gl.bindVertexArray(this.vao); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.tC); gl.uniform1i(u.t, 2); gl.uniform1f(u.gain, this.gain);
    for (const k of [gl.DEPTH_TEST, gl.CULL_FACE, gl.SCISSOR_TEST, gl.STENCIL_TEST]) gl.disable(k); gl.colorMask(true, true, true, true); gl.enable(gl.BLEND); gl.blendEquation(gl.FUNC_ADD); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.TRIANGLES, 0, 3); this.renderer.resetState();
  }
  _buffer(w, h) {      // where the slabs are drawn: colour with an exact alpha, and a depth buffer that only marks finished pixels
    if (this.tC && this.bw === w && this.bh === h) return; const gl = this.gl; this.bw = w; this.bh = h; gl.activeTexture(gl.TEXTURE2);
    if (this.tC) gl.deleteTexture(this.tC); if (this.rbD) gl.deleteRenderbuffer(this.rbD);
    this.half ??= !!(gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float"));
    this.tC = this._tex(this.half ? gl.RGBA16F : gl.RGBA8, w, h); gl.bindTexture(gl.TEXTURE_2D, null); this.rbD = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, this.rbD); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h);
    this.fbC ??= gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbC); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.tC, 0); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.rbD);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error("vis: incomplete slab buffer");
    this.fbM ??= gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbM); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.rbD); gl.drawBuffers([gl.NONE]);
  }
}
