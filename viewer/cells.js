// View cells, automatic exposure and the tone curve, for scenes made of several models ("cells" / "autoexp" in
// scenes.json), and the buffer that every scene is blended in ("passes on the finished picture", below).
//
// Cells: "cells": {"boxes": [[u0,u1,v0,v1,z0,z1,cell], ...], "angle": deg, "margin": m, "toWorld": 4x4 (viewer ->
// merged frame, column-major), "names": [...], "sky": [cells that show the sky]}. Cell 0 is the default (the exterior);
// an interior model is shown only while the camera is inside that building's outline. Every part has a "cell".
//
// index.html reads cellNow, aeS, curveC and curveG (also its test hook, colab/cells_check.py).
import * as THREE from "three";
import { lodOf } from "./memory.js?v=12290215";

export let cellNow = -1, lockedCell = -1, away = false, aeS = 0, curveC = null, curveG = 1;
let aeD = 0;      // the factor that the picture has: aeS, but only changed in steps too small to see (0.05 %), and everywhere at once
let ctx = null, cur = null;               // { renderer, spark, camera, frames, params, touch }; the scene
export function setupCells(c) { ctx = c; }

// ---- which cell the camera is in ----
const FADE_S = 0.35;        // cross-fade between two cells
const WAIT_S = 3;           // longest wait for a cell that is loaded but not ready to draw
let cellM = null, boxesFor = null, cellIds = [], cs = 1, sn = 0, moved = true;
const w = new THREE.Vector3(), lastPos = new THREE.Vector3(NaN, NaN, NaN);

// Merged-frame metres; a box is grown while its cell is shown and shrunk otherwise, so a doorway does not flicker.
export function pickCell(cfg, x, y, z, now) {
  const a = (cfg.angle * Math.PI) / 180;
  if (boxesFor !== cfg.boxes) { boxesFor = cfg.boxes; cellIds = [...new Set(cfg.boxes.map((b) => b[6]))]; }   // the test hook swaps the boxes
  cs = Math.cos(a); sn = Math.sin(a);
  const u = x * cs + y * sn, v = -x * sn + y * cs;
  const inside = (c, g) => cfg.boxes.some((b) => b[6] === c && u > b[0] - g && u < b[1] + g && v > b[2] - g && v < b[3] + g && z > b[4] - g && z < b[5] + g);
  if (now > 0 && inside(now, cfg.margin)) return now;
  for (const c of cellIds) if (inside(c, now < 0 ? 0 : -cfg.margin)) return c;
  return 0;
}

// Call once per tick after the controls, and once when a scene starts (the parts of the first cell load first).
export function locate() {
  const cfg = cur?.cells, p = ctx.camera.position;
  moved = !p.equals(lastPos); lastPos.copy(p);
  if (cfg && lockedCell >= 0) {
    if (moved) { w.copy(p).applyMatrix4(cellM); away = pickCell(cfg, w.x, w.y, w.z, lockedCell) !== lockedCell; }
    cellNow = lockedCell; return;
  }
  away = false;
  if (!cfg || (!moved && cellNow >= 0 && boxesFor === cfg.boxes)) return;
  w.copy(p).applyMatrix4(cellM); cellNow = pickCell(cfg, w.x, w.y, w.z, cellNow);
}

// Keeps cell c on the screen wherever the camera goes; -1: back to the camera's own cell. away: the camera is then outside that
// cell, where its visibility lists do not hold (vis.js draws all of it).
export function lockCell(c) { lockedCell = c; lastPos.set(NaN, NaN, NaN); }

let first = true;
export function startScene(scene) {
  cur = scene; cellNow = -1; first = true; aeS = 0; aeD = 0; pathFor = null; liveF = null; meterGen++; lastPos.set(NaN, NaN, NaN);
  if (cur?.cells) cellM = new THREE.Matrix4().fromArray(cur.cells.toWorld);
  locate();
}

export const inView = (q) => !cur?.cells || q.always || q.cell === cellNow;   // does this part belong to what the camera sees now

// A mesh with a LoD tree draws nothing until Spark has picked its splats for the current view.
const drawable = (q) => q.state === 2 && (q.mesh.vis ? q.mesh.ready() : !lodOf(q.mesh) || ctx.spark.lodInstances.has(q.mesh));

// The new cell fades in over the old one, then the old one goes, so nothing turns see-through. The fade starts once all
// loaded parts of the new cell can be drawn (its near and far parts belong together): its meshes are made visible at opacity 0, which is what makes Spark pick their splats. Starting
// at once left a hole for as long as that took. Returns the cell's index in cells.names, or -1.
export function stepCells(dt, parts, sky) {
  const cfg = cur?.cells; if (!cfg) return -1;
  const { frames } = ctx;
  const quick = parts.some((q) => q.mesh?.vis), step = first ? 1 : Math.min(1, dt / (quick ? 0.2 : FADE_S)), stepOut = quick ? Math.min(1, dt / 0.08) : step,      // vis.js has the new cell ready at once; an old one seen from outside is mostly haze
     newIn = parts.every((q) => q.cell !== cellNow || q.state === 3 || (q.state === 2 && q.fade >= 1)); first = false;
  const wait = parts.some((q) => q.cell === cellNow && !q.always && q.state === 2 && !drawable(q));
  for (const q of parts) {
    if (q.always) { if (q.mesh && q.state === 2 && !q.mesh.visible) { q.mesh.visible = true; q.mesh.opacity = 1; frames.invalidate(); } continue; }  // layers of a fused scene: always drawn, cell only picks their brightness unit
    const t = q.cell === cellNow ? (q.state === 2 ? 1 : 0) : newIn ? 0 : q.fade;
    if (q.fade === t && (!q.mesh || q.mesh.visible === t > 0)) { q.wait = 0; continue; }
    if (t > q.fade && q.fade === 0 && wait && (q.wait = (q.wait ?? 0) + dt) < WAIT_S) {
      if (!q.mesh.visible) { q.mesh.opacity = 0; q.mesh.visible = true; }
      frames.invalidate(); continue;
    }
    q.wait = 0;
    q.fade = t > q.fade ? Math.min(t, q.fade + step) : Math.max(t, q.fade - stepOut);
    if (q.mesh && q.state === 2) { q.mesh.opacity = q.fade; q.mesh.visible = q.fade > 0; frames.invalidate(); }
  }
  if (sky) { const v = cfg.sky.includes(cellNow); if (sky.visible !== v) { sky.visible = v; frames.invalidate(); } }
  return cellNow;
}

// ---- automatic exposure ----
// scene.autoexp: brightness factor of the nearest places on the walked path, eased over time; only for the parts of
// autoexp.cell (a cell number or a list). autoexp.unit {cell: u}: that cell's model is in photo values u times darker than
// the common units (exterior photos have their own exposure reference), so its factor is scaled by u^(1/2.4) and the
// brightness stays continuous across cells.
// A point may have a sixth value: the light (common units) that every training photo around there shows as plain white. What reaches it is
// drawn white (drawPicture), however far the brightness is turned down: its real value is in no photo. ?white=0 leaves it out.
let pathFor = null, pathCell = -2, pathT = 1, pathPts = [], pathW = 0, curveW = 0;
const GREY = THREE.LinearSRGBColorSpace;
const inAe = (ae, c) => !!ae && (Array.isArray(ae.cell) ? ae.cell.includes(c) : c === ae.cell);
const unitOf = (ae, c) => (ae?.unit?.[c] ?? 1) ** (1 / 2.4);
const curveOf = (ae, c) => { const q = ae?.curves?.[c] ?? ae?.curve; if (q?.plain) Object.assign(q, { a: 1e3, k: 1, xm: 2e3 }); return q; };   // autoexp.curves {cell: curve}: cells trained with another tone curve

// Only points of the camera's own cell (a wall separates the others), weighted around the nearest ones however far they
// are (flying above the courtyard keeps the exposure of the path below).
export function pathFactor(P, sigma, c, i = 3) {
  let m = Infinity, s = 0, v = 0;
  const d2 = (q) => (q[0] - c.x) ** 2 + (2 * (q[1] - c.y)) ** 2 + (q[2] - c.z) ** 2;
  for (const q of P) m = Math.min(m, d2(q));
  for (const q of P) { const k = Math.exp(-(d2(q) - m) / (2 * sigma ** 2)); s += k; v += k * Math.log(q[i]); }
  return Math.exp(v / s);
}

export function autoExposure(dt, parts, sky, on) {
  const ae = cur?.autoexp; let t = 1;
  if (!ae && !curveC && aeS === 1) return;
  if (ae && on) {
    const again = pathFor !== ae || pathCell !== cellNow;
    if (again) { pathFor = ae; pathCell = cellNow; const own = ae.pts.filter((q) => q[4] === cellNow); pathPts = own.length ? own : ae.pts; }
    if (again || moved) {   // 850 points: only when the camera moved
      pathT = pathFactor(pathPts, ae.sigma, ctx.camera.position);
      pathW = ctx.params.get("white") !== "0" && pathPts.every((q) => q[5] > 0) ? pathFactor(pathPts, ae.sigma, ctx.camera.position, 5) / (ae.unit?.[cellNow] ?? 1) : 0;
    }
    t = pathT;
    meterT += dt;
    if (ae.live && liveF) { const r = ae.live.range, f = t * (liveF / t) ** (ae.live.mix ?? 1); t = r ? Math.min(Math.max(f, t * 2 ** (-r / 2.4)), t * 2 ** (r / 2.4)) : f; }
  }
  if (!aeS) aeS = t;
  else if (Math.abs(Math.log(t / aeS)) > 0.004) aeS *= Math.exp(Math.log(t / aeS) * (1 - Math.exp(-dt / (ae?.live?.tau ?? ae?.tau ?? 0.4))));
  if (!aeD || Math.abs(Math.log(aeS / aeD)) > 0.0005) aeD = aeS;
  const { frames } = ctx, here = inAe(ae, cellNow), g0 = aeD * unitOf(ae, cellNow);
  const white = here && on ? pathW : 0; if (Math.abs(white - curveW) > 1e-3 * curveW) { curveW = white; frames.invalidate(); }
  showCurve(here ? curveOf(ae, cellNow) ?? null : null, g0, ae?.disp?.cells?.includes(cellNow) ? ae.disp : null);
  if (sky) { const g = here && curveOf(ae, cellNow) ? g0 : 1, u = sky.material.uniforms.gain; if (u.value !== g) { u.value = g; frames.invalidate(); } }
  if (ae) {      // all parts at once, so that their ratios stay exact (vis.js then only scales the picture it has)
    const now = parts.filter((q) => q.mesh).map((q) => [q.mesh, inAe(ae, q.cell) ? aeD * unitOf(ae, q.cell) : 1]);
    if (now.some(([m, g]) => Math.abs(m.recolor.r - g) > 1e-6)) { for (const [m, g] of now) m.recolor.setRGB(g, g, g, GREY); frames.invalidate(); }
  }
}

// ---- passes on the finished picture ----
const quadVs = "varying vec2 u; void main() { u = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }";
// The picture's value v (brightness factor g still in it) back to linear light: sRGB decoded, training curve inverted.
// hi: the largest colour value kept (1; more for a model trained on photos in their own exposure, whose colours go beyond 1: curve {plain: true, hi} = no training curve).
const toLinear = `uniform float hi; vec3 toLinear(vec3 p) { vec3 v = min(p / g, hi), y = mix(v / 12.92, pow((v + 0.055) / 1.055, vec3(2.4)), step(0.04045, v));
  return mix(y, c.x + (exp((y - c.x) / (1.0 - c.x) * L) - 1.0) / c.y, step(c.x, y)); }`;
function pass(uniforms, fragmentShader) {
  const mat = new THREE.ShaderMaterial({ depthTest: false, depthWrite: false, toneMapped: false, vertexShader: quadVs, fragmentShader, uniforms });
  const m = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mat); m.frustumCulled = false;
  return { mat, scene: new THREE.Scene().add(m), cam: new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1) };
}
const curveL = (c) => Math.log(1 + c.k * (c.xm - c.a));

// The buffer the splats are blended in, before the picture is written to the canvas. In an 8-bit buffer (the canvas) every
// one of the tens of splats behind a pixel is rounded when it is blended, and a faint one (alpha x colour difference under
// half a step) is lost altogether: plain walls got pink and green speckle, which the curve pass below stretches 2-3 times.
// So desktops blend in 16-bit float (chroma noise on a plain wall 1.04 -> 0.60; 7.7 -> 13 ms a frame at 1080p on an L4).
// Touch devices still draw on the canvas itself with Spark, because blending is what limits a phone (vis.js blends in its own buffer,
// so there this one costs nothing measurable). ?buf=16|10|8 chooses; 8 = the
// canvas, which is copied for the curve pass. 10 = 10 bits a channel, to be tested on phones: as large as the canvas, half of
// the float buffer, and it should remove three quarters of the rounding noise (simulated: 0.64 -> 0.17 steps, float 0.08).
// isXRRenderTarget makes three.js and Spark write display-encoded (sRGB) colours into the buffer, as they do on the canvas:
// the splats were trained to be blended in that space, not in linear light.
let bits = 0, target = null, copyTex = null, copied = false;
const size = new THREE.Vector2();
function bufferBits() {
  const { renderer, params, touch, frames } = ctx, q = parseInt(params.get("buf") ?? "", 10), b = [8, 10, 16].includes(q) ? q : touch && !frames.vis ? 8 : 16;
  return b === 16 && !renderer.extensions.get("EXT_color_buffer_float") && !renderer.extensions.get("EXT_color_buffer_half_float") ? 10 : b;
}
export function drawTarget() {   // where to draw the scene; null: on the canvas
  copied = false; const b = bufferBits(); if (b !== bits) { bits = b; target?.dispose(); target = null; }   // another scene may use the other renderer
  if (bits === 8) return null;
  ctx.renderer.getDrawingBufferSize(size);   // follows the resolution changes of frames.js
  if (!target) {
    target = new THREE.WebGLRenderTarget(size.x, size.y, { depthBuffer: ctx.params.get("depth") === "1", stencilBuffer: false, generateMipmaps: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter,
      colorSpace: THREE.SRGBColorSpace, ...(bits === 16 ? { type: THREE.HalfFloatType } : { type: "UNSIGNED_INT_2_10_10_10_REV", internalFormat: "RGB10_A2" }) });   // three.js has no name for that type and takes WebGL's
    target.isXRRenderTarget = true;
  } else if (target.width !== size.x || target.height !== size.y) target.setSize(size.x, size.y);
  return target;
}
function picture() {   // the finished picture as a texture
  if (target) return target.texture;
  ctx.renderer.getDrawingBufferSize(size);
  if (!copyTex || copyTex.image.width !== size.x || copyTex.image.height !== size.y) { copyTex?.dispose(); copyTex = new THREE.FramebufferTexture(size.x, size.y); copied = false; }
  if (!copied) { ctx.renderer.copyFramebufferToTexture(copyTex); copied = true; }   // once a frame, for both passes
  return copyTex;
}
export function finishFrame(on) { meterFrame(on); drawPicture(); }   // right after the scene was drawn, with the canvas as the target again

// Live light meter (scene.autoexp.live = {key, tau, range, mix}): like a camera's auto ISO, measured on the finished picture
// instead of taken from the walked path's camera. Every 0.2 s of rendering, the picture (before the curve pass) is shrunk to
// 32 x 18 cells of 4 x 4 samples; each sample is decoded back to linear light of the current cell's model, the cells' mean log
// luminance is read back, and the factor becomes key / its middle (common units): the mean of the middle half. It hardly sees a bright sky or
// window that fills less than a quarter of the view, and unlike the median it does not jump where sun and shade share the picture. mix (0..1, default 1): only that share of the difference (in stops) to the path
// points' factor is applied; with range r (stops) the result stays within r of theirs. The factor eases over live.tau seconds.
// The values come back a frame or two later (frames.js reads them at the start of a tick):
// reading them at once made the page wait for the GPU five times a second. ?meter=sync does that.
const MW = 32, MH = 18;
let meter = null, meterT = 1, liveF = null, meterGen = 0, meterBusy = false;
function meterFrame(on) {
  const ae = cur?.autoexp;
  const curve = curveOf(ae, cellNow);
  if (!ae?.live || !on || !curve || !inAe(ae, cellNow)) { if (liveF) { liveF = null; } meterGen++; return; }
  if (meterT < 0.2 || meterBusy) return; meterT = 0;
  const unitNow = ae.unit?.[cellNow] ?? 1, { renderer } = ctx;
  meter ??= { ...pass({ t: { value: null }, g: { value: 1 }, c: { value: new THREE.Vector3() }, L: { value: 1 }, hi: { value: 1 }, px: { value: new THREE.Vector2(1 / (4 * MW), 1 / (4 * MH)) } },
    `varying vec2 u; uniform sampler2D t; uniform float g, L; uniform vec3 c; uniform vec2 px; ${toLinear}
      void main() {
        float acc = 0.0;
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++)
          acc += log(max(dot(toLinear(texture2D(t, u + (vec2(float(i), float(j)) - 1.5) * px).rgb), vec3(0.2126, 0.7152, 0.0722)), 1e-4));
        float e = floor(clamp((acc / 16.0 + 12.0) / 16.0, 0.0, 1.0) * 65535.0);
        gl_FragColor = vec4(floor(e / 256.0) / 255.0, mod(e, 256.0) / 255.0, 0.0, 1.0);
      }`), rt: new THREE.WebGLRenderTarget(MW, MH, { depthBuffer: false }), buf: new Uint8Array(MW * MH * 4), v: new Float32Array(MW * MH) };
  const U = meter.mat.uniforms;
  U.t.value = picture(); U.g.value = aeD * unitNow ** (1 / 2.4); U.c.value.set(curve.a, curve.k, curve.xm); U.L.value = curveL(curve); U.hi.value = curve.hi ?? 1;
  const rt0 = renderer.getRenderTarget(); renderer.setRenderTarget(meter.rt); renderer.render(meter.scene, meter.cam); renderer.setRenderTarget(rt0);
  const gen = meterGen, use = () => {
    meterBusy = false; if (gen !== meterGen) return;   // switched off, or another scene
    const { buf, v } = meter; for (let i = 0; i < v.length; i++) v[i] = (buf[i * 4] * 256 + buf[i * 4 + 1]) / 65535 * 16 - 12;
    const q = v.length >> 2, mid = v.sort().subarray(q, v.length - q).reduce((x, y) => x + y, 0) / (v.length - 2 * q);
    const f = Math.pow(ae.live.key / (Math.exp(mid) * unitNow), 1 / 2.4);
    if (!liveF || Math.abs(Math.log(f / liveF)) > 0.01) { liveF = f; ctx.frames.invalidate(); }
  };
  if (ctx.params.get("meter") === "sync") { renderer.readRenderTargetPixels(meter.rt, 0, 0, MW, MH, meter.buf); use(); }
  else { meterBusy = true; renderer.readRenderTargetPixelsAsync(meter.rt, 0, 0, MW, MH, meter.buf).then(use, () => { meterBusy = false; }); }
}

// The model was trained on photos whose highlights were compressed (scene.autoexp.curve: linear below a, logarithmic up to xm).
// Undo that on the finished picture, together with the brightness factor g that is already in it. It stays on
// for every g, also where the curve itself no longer matters (above about 1.5): the pass applies g in linear light, the plain picture to sRGB
// values, and going from one to the other was a jump of 7 levels. Cells with autoexp.disp: models trained on photos linearised
// with the camera's own response (not sRGB) are encoded back through that response (disp.lut: camera value per channel at
// log-linear steps disp.l0..l1), so the picture keeps the camera's contrast. Cells in autoexp.shoulder.cells {a, k, xm}: what is
// brighter than the screen is rolled off instead of cut, all channels together, so sunlit walls keep detail and get no colour fringes.
let curveD = null, curvePass = null;
function showCurve(c, g, d) {
  const on = c, dd = on ? d : null;
  if (on !== curveC || dd !== curveD || (on && g !== curveG)) { curveC = on; curveG = g; curveD = dd; ctx.frames.invalidate(); }
}
function drawPicture() {   // picture -> canvas, through the curve if there is one; the last step to 8 bits gets +-0.5 step of ordered noise, so that smooth walls do not band
  if (!curveC && !target) return;
  const { renderer } = ctx;
  const P = curvePass ??= pass({ t: { value: null }, g: { value: 1 }, c: { value: new THREE.Vector3() }, L: { value: 1 }, hi: { value: 1 }, lut: { value: null }, lr: { value: new THREE.Vector3() }, sh: { value: new THREE.Vector3() }, wl: { value: 0 }, on: { value: 1 }, dith: { value: 0 } },
    `varying vec2 u; uniform sampler2D t; uniform float g, L, on, dith, wl; uniform vec3 c; uniform sampler2D lut; uniform vec3 lr, sh; ${toLinear}
      float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
      void main() {
        vec3 n = dith * (vec3(ign(gl_FragCoord.xy), ign(gl_FragCoord.xy + 47.0), ign(gl_FragCoord.xy + 113.0)) - 0.5) / 255.0;
        if (on < 0.5) { gl_FragColor = vec4(texture2D(t, u).rgb + n, 1.0); return; }
        vec3 o = toLinear(texture2D(t, u).rgb); float blown = wl > 0.0 ? smoothstep(0.62 * wl, 0.8 * wl, min(o.r, min(o.g, o.b))) : 0.0; o *= pow(g, 2.4);
        if (lr.z > 0.5) {  // camera response: LUT texel centres at (i + 0.5) / n, n = lr.z
          vec3 s = (clamp((log(max(o, 1e-7)) - lr.x) / (lr.y - lr.x), 0.0, 1.0) * (lr.z - 1.0) + 0.5) / lr.z;
          gl_FragColor = vec4(texture2D(lut, vec2(s.r, 0.5)).r, texture2D(lut, vec2(s.g, 0.5)).g, texture2D(lut, vec2(s.b, 0.5)).b, 1.0);
        } else {
          if (sh.y > 0.0) {  // soft highlights: the brightest channel follows a logarithmic shoulder (linear below sh.x, 1 at sh.z), the others keep their ratio to it and fade to white near the end
            float m = max(o.r, max(o.g, o.b));
            if (m > sh.x) { float w = min(sh.x + log(1.0 + sh.y * (m - sh.x)) / sh.y, 1.0); o = mix(o * (w / m), vec3(w), smoothstep(0.8, 1.0, w)); }
          }
          o = min(o, 1.0); gl_FragColor = vec4(mix(o * 12.92, 1.055 * pow(max(o, 1e-6), vec3(1.0 / 2.4)) - 0.055, step(0.0031308, o)), 1.0); }
        gl_FragColor.rgb = mix(gl_FragColor.rgb, vec3(1.0), blown) + n;
      }`);
  if (curveD && P.lutSrc !== curveD) {
    P.lutTex?.dispose(); const n = curveD.lut.length, b = new Uint8Array(n * 4); curveD.lut.forEach((q, i) => { b.set(q, i * 4); b[i * 4 + 3] = 255; });
    P.lutTex = new THREE.DataTexture(b, n, 1, THREE.RGBAFormat); P.lutTex.magFilter = P.lutTex.minFilter = THREE.LinearFilter; P.lutTex.needsUpdate = true; P.lutSrc = curveD;
  }
  const U = P.mat.uniforms;
  U.lut.value = curveD ? P.lutTex : null; U.lr.value.set(curveD?.l0 ?? 0, curveD?.l1 ?? 1, curveD ? curveD.lut.length : 0);
  const hi = curveC && cur?.autoexp?.shoulder, own = hi && hi.cells.includes(cellNow); U.sh.value.set(own ? hi.a : 0, own ? hi.k : 0, own ? hi.xm : 0);
  U.t.value = picture(); U.wl.value = curveW; U.on.value = curveC ? 1 : 0; U.dith.value = target ? 1 : 0;
  if (curveC) { U.g.value = curveG; U.c.value.set(curveC.a, curveC.k, curveC.xm); U.L.value = curveL(curveC); U.hi.value = curveC.hi ?? 1; }
  const ac = renderer.autoClear; renderer.autoClear = false; renderer.render(P.scene, P.cam); renderer.autoClear = ac;
}
