// Worker of vis.js: loads SOG parts and visibility lists, and picks and sorts the splats that the camera needs.
// A model ("cell") is a set of parts whose splats are ordered in clusters of G; a list file (TAG.vis) says for sample points in space
// which clusters matter there: level 1, those that fill some pixels of the picture together (6; toyosato outdoors 8) (in older files: that have a splat of >= 1 px), level 0, all that are not hidden (a splat of >= 0.03 px); pixels at a focal length of 1000 px. Older files have a level 2, >= 3 px, instead of 0.
const cells = new Map();      // cell -> { list, parts: [{ id, first, n, pos, sph, size, reach }] }
const SD = Math.sqrt(8);      // a splat is drawn out to this many standard deviations (vis.js)
let gen = 0;

// ---- files ----
async function get(url, onBytes) {
  const r = await fetch(url); if (!r.ok) throw new Error(`${r.status} ${url}`);
  const total = +r.headers.get("content-length") || 0, rd = r.body.getReader(), chunks = []; let got = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; chunks.push(value); got += value.length; onBytes?.(got, total); }
  const b = new Uint8Array(got); let o = 0; for (const c of chunks) { b.set(c, o); o += c.length; }
  return b;
}
function unzip(b) {      // entries of a ZIP without compression, which is what a .sog is
  const d = new DataView(b.buffer), out = {}; let e = b.length - 22;
  while (e >= 0 && d.getUint32(e, true) !== 0x06054b50) e--;
  let p = d.getUint32(e + 16, true);
  for (let i = d.getUint16(e + 10, true); i > 0; i--) {
    const nl = d.getUint16(p + 28, true), name = new TextDecoder().decode(b.subarray(p + 46, p + 46 + nl)), at = d.getUint32(p + 42, true), size = d.getUint32(p + 24, true);
    if (d.getUint16(p + 10, true)) throw new Error("compressed ZIP entry");
    const o = at + 30 + d.getUint16(at + 26, true) + d.getUint16(at + 28, true); out[name] = b.subarray(o, o + size);
    p += 46 + nl + d.getUint16(p + 30, true) + d.getUint16(p + 32, true);
  }
  return out;
}
const bitmap = (b) => createImageBitmap(new Blob([b], { type: "image/webp" }), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
function pixels(bm) { const c = new OffscreenCanvas(bm.width, bm.height), x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(bm, 0, 0); return x.getImageData(0, 0, bm.width, bm.height).data; }
// A browser that resists fingerprinting (Tor, LibreWolf, Firefox with resistFingerprinting) hands out random values instead of the canvas'
// pixels: the positions would be noise. Spark decodes the files without a canvas. (Flipped lowest bits here and there do no harm.)
{ const c = new OffscreenCanvas(32, 32), x = c.getContext("2d", { willReadFrequently: true }), a = x.createImageData(32, 32); let bad = 0;
  for (let i = 0; i < 4096; i++) a.data[i] = i % 4 === 3 ? 255 : (i * 37) & 255;
  x.putImageData(a, 0, 0); const b = x.getImageData(0, 0, 32, 32).data; for (let i = 0; i < 4096; i++) if (Math.abs(a.data[i] - b[i]) > 3) bad++;
  if (bad > 40) postMessage({ t: "unfit", why: "the browser does not give out canvas pixels" }); }

async function loadPart({ id, url, cell, first, m, G }) {
  const g = gen, file = await get(url, (got, tot) => postMessage({ t: "progress", id, got, tot }));
  try { await decodePart(g, file, { id, cell, first, m, G }); } catch (e) { throw new Error(`${e}`, { cause: "decode" }); }
}
async function decodePart(g, file, { id, cell, first, m, G }) {
  const z = unzip(file), meta = JSON.parse(new TextDecoder().decode(z["meta.json"]));
  const names = ["means_l", "means_u", "quats", "scales", "sh0", ...(meta.shN ? ["shN_labels", "shN_centroids"] : [])];
  const bm = Object.fromEntries(await Promise.all(names.map(async (k) => [k, await bitmap(z[`${k}.webp`])])));
  if (g !== gen) return;
  const n = meta.count, lo = pixels(bm.means_l), hi = pixels(bm.means_u), pos = new Float32Array(n * 3), { mins, maxs } = meta.means;
  for (let i = 0; i < n; i++) {
    const v = [0, 0, 0];
    for (let a = 0; a < 3; a++) { const q = mins[a] + ((lo[4 * i + a] + 256 * hi[4 * i + a]) / 65535) * (maxs[a] - mins[a]); v[a] = Math.sign(q) * Math.expm1(Math.abs(q)); }
    for (let a = 0; a < 3; a++) pos[3 * i + a] = m[a] * v[0] + m[4 + a] * v[1] + m[8 + a] * v[2] + m[12 + a];
  }
  const book = meta.scales.codebook, sc = pixels(bm.scales), mm = Math.hypot(m[0], m[1], m[2]), reach = Float32Array.from(book, (x) => SD * Math.exp(x) * mm), size = new Uint8Array(n);      // reach[size[i]]: how far splat i extends (its longest axis)
  for (let i = 0; i < n; i++) { let b = sc[4 * i]; for (let a = 1; a < 3; a++) if (book[sc[4 * i + a]] > book[b]) b = sc[4 * i + a]; size[i] = b; }
  const k = Math.ceil(n / G), sph = new Float32Array(k * 4), far = new Float32Array(k);      // bounding sphere of every cluster's centres; the reach of its largest splat
  for (let c = 0; c < k; c++) {
    const a = c * G, b = Math.min(n, a + G); let x = 0, y = 0, w = 0, r = 0;
    for (let i = a; i < b; i++) { x += pos[3 * i]; y += pos[3 * i + 1]; w += pos[3 * i + 2]; }
    x /= b - a; y /= b - a; w /= b - a;
    for (let i = a; i < b; i++) far[c] = Math.max(far[c], reach[size[i]]);
    for (let i = a; i < b; i++) r = Math.max(r, (pos[3 * i] - x) ** 2 + (pos[3 * i + 1] - y) ** 2 + (pos[3 * i + 2] - w) ** 2);
    sph.set([x, y, w, Math.sqrt(r)], 4 * c);
  }
  cellOf(cell).parts.push({ id, first, n, k, pos, sph, size, reach, far, w: new Float32Array(k), on: new Uint8Array(k) });
  postMessage({ t: "part", id, n, meta: { mins, maxs, scales: meta.scales.codebook, sh0: meta.sh0.codebook, shN: meta.shN?.codebook, bands: meta.shN?.bands ?? 0 }, bm }, Object.values(bm));
}
const cellOf = (c) => { if (!cells.has(c)) cells.set(c, { list: null, parts: [] }); return cells.get(c); };

// TAG.vis: uint32 length of the JSON header, the header {g, clusters, points, step: [fine, coarse]}, then deflated: points x 4 int16 (i, j, k, step index),
// then two bit planes a point (px: level 1 and level 0; files without px: level 1 and level 2), each XORed with what the neighbours one step back in k, j and i say (majority of three, else the first).
async function loadList({ cell, url }) {
  const g = gen, b = await get(url), hl = new DataView(b.buffer).getUint32(0, true), h = JSON.parse(new TextDecoder().decode(b.subarray(4, 4 + hl)));
  const raw = new Uint8Array(await new Response(new Blob([b.subarray(4 + hl)]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer());
  if (g !== gen) return;
  const P = new Int16Array(raw.buffer.slice(0, h.points * 8)), row = 2 * Math.ceil(h.clusters / 8), bits = raw.subarray(h.points * 8), at = new Map(), key = (i, j, k, s) => `${i},${j},${k},${s}`;
  for (let p = 0; p < h.points; p++) {
    const q = [P[4 * p], P[4 * p + 1], P[4 * p + 2], P[4 * p + 3]];
    const nb = []; for (let d = 2; d >= 0; d--) { q[d]--; const o = at.get(key(...q)); q[d]++; if (o !== undefined) nb.push(o * row); }
    const o = p * row, [x, y, w] = nb;
    if (nb.length === 3) for (let i = 0; i < row; i++) { const a = bits[x + i], b = bits[y + i], c = bits[w + i]; bits[o + i] ^= (a & b) | (a & c) | (b & c); }
    else if (nb.length) for (let i = 0; i < row; i++) bits[o + i] ^= bits[x + i];
    at.set(key(...q), p);
  }
  cellOf(cell).list = { ...h, P, row, bits, at, key };
  postMessage({ t: "list", cell });
}

// ---- which clusters the camera's place needs ----
// The sample points around the camera: the corners of the fine grid cell, else of the coarse one, else the nearest ones.
function corners(L, b) {
  const r = [];
  for (let s = 0; s < 2 && r.length < 4; s++) {
    const f = b.map((x) => Math.floor(x / L.step[s]));
    for (let c = 0; c < 8; c++) { const p = L.at.get(L.key(f[0] + (c & 1), f[1] + ((c >> 1) & 1), f[2] + (c >> 2), s)); if (p !== undefined) r.push(p); }
  }
  if (r.length >= 2) return r;
  const near = [];
  for (let p = 0; p < L.points; p++) { const s = L.step[L.P[4 * p + 3]]; near.push([(L.P[4 * p] * s - b[0]) ** 2 + (L.P[4 * p + 1] * s - b[1]) ** 2 + (L.P[4 * p + 2] * s - b[2]) ** 2, p]); }
  return r.concat(near.sort((x, y) => x[0] - y[0]).slice(0, 4).map((q) => q[1]));
}
const union = (u, bits, o, h) => { for (let i = 0; i < h; i++) u[i] |= bits[o + i]; };
function active(C, b, level) {      // cluster numbers, cached until the camera reaches another set of sample points
  const L = C.list, r = corners(L, b), id = `${r.join()}|${level}|${C.parts.length}`;
  if (C.id === id) return C.act;
  const h = L.row / 2, u = new Uint8Array(h);
  for (const p of r) { const o = p * L.row; union(u, L.bits, o + ((L.px ? level < 1 : level > 1) ? h : 0), h); }
  C.act = C.parts.map((p) => { const a = []; for (let c = 0; c < p.k; c++) { const q = p.first + c; if (u[q >> 3] & (128 >> (q & 7))) a.push(c); } return a; });
  C.id = id; return C.act;
}

const all = (C) => { if (C.allN !== C.parts.length) { C.allN = C.parts.length; C.allA = C.parts.map((p) => Array.from({ length: p.k }, (_, i) => i)); } return C.allA; };      // from outside a locked cell

// ---- cull and sort ----
let cap = 0, idx, dist, bitsOf; const count = new Uint32Array(65536), pool = [];
// Clusters come and go gradually: another set of sample points or another level would otherwise change patches of the picture at once.
// w: a cluster's opacity, on its way to 1 (wanted) or 0 during FADE seconds. now: no fading (first picture, another place, a new part).
const FADE = 0.3;
function weigh(C, A, step, now) {      // -> per part the clusters to draw; C.fading: not finished yet
  C.fading = false;
  return C.parts.map((p, i) => {
    const { w, on } = p, r = []; on.fill(0); for (const c of A[i]) on[c] = 1;
    for (let c = 0; c < p.k; c++) {
      const t = on[c]; let x = w[c];
      if (x !== t) { x = now ? t : t ? Math.min(1, x + step) : Math.max(0, x - step); w[c] = x; if (x !== t) C.fading = true; }
      if (x > 0) r.push(c);
    }
    return r;
  });
}
let last = { t: 0, pos: [NaN, NaN, NaN], seq: -1, soft: false };
function reserve(n) { if (n <= cap) return; cap = Math.ceil(n * 1.3); idx = new Uint32Array(cap); dist = new Float32Array(cap); bitsOf = new Uint32Array(dist.buffer); }

function sort(v) {      // v: { cells, pos, fwd, right, up, tx, ty (view with room for turning), vx, vy (the view itself), lx, ly (beyond this no splat reaches in), b (building axes), level, max, G, seq, all (every splat), soft (that because of the zoom: then at most max, and gone at once when the camera moves on) }
  const t0 = performance.now(), [cx, cy, cz] = v.pos, [fx, fy, fz] = v.fwd, [rx, ry, rz] = v.right, [ux, uy, uz] = v.up, { tx, ty, vx, vy, lx, ly, G } = v, sx = Math.hypot(1, tx), sy = Math.hypot(1, ty), qx = Math.hypot(1, vx), qy = Math.hypot(1, vy), zx = Math.hypot(1, lx), zy = Math.hypot(1, ly);
  const far = (last.soft && !v.soft) || !(Math.hypot(cx - last.pos[0], cy - last.pos[1], cz - last.pos[2]) < 3), step = Math.min(0.06, (t0 - last.t) / 1000) / FADE, prev = last.seq; last = { t: t0, pos: v.pos, seq: v.seq, soft: v.soft };
  let n = 0, level = v.level;
  for (;; level++) {
    n = 0; let need = 0; const work = [];
    for (const c of v.cells) { const C = cells.get(c); if (!C || !(C.list || v.all)) continue; const A = weigh(C, v.all ? all(C) : active(C, v.b, level), level === v.level ? step : 0, far || C.seq !== prev || C.count !== C.parts.length); C.count = C.parts.length; C.parts.forEach((p, i) => { work.push([p, A[i]]); need += A[i].length * G; }); }
    for (const c of v.cells) { const C = cells.get(c); if (C) C.seq = v.seq; }
    reserve(need);
    for (const [p, A] of work) {
      const { pos, sph, size, reach, w } = p;
      for (const c of A) {
        const tag = p.id * 0x8000000 + Math.max(1, Math.round(w[c] * 63)) * 0x200000;      // part 5 bits, opacity 6 bits, splat 21 bits
        const x = sph[4 * c] - cx, y = sph[4 * c + 1] - cy, z = sph[4 * c + 2] - cz, r = sph[4 * c + 3], f = x * fx + y * fy + z * fz;
        if (f < -r) continue;
        const h = Math.abs(x * rx + y * ry + z * rz), g = Math.abs(x * ux + y * uy + z * uz), dh = (h - f * tx) / sx, dw = (g - f * ty) / sy, R = p.far[c];
        if ((dh > r && (h - f * vx) / qx > r + R * zx / qx) || (dw > r && (g - f * vy) / qy > r + R * zy / qy) || (h - f * lx) / zx > r || (g - f * ly) / zy > r) continue;
        const a = c * G, e = Math.min(p.n, a + G);
        if (dh < -r && dw < -r && f > r) for (let i = a; i < e; i++) { const X = pos[3 * i] - cx, Y = pos[3 * i + 1] - cy, Z = pos[3 * i + 2] - cz; idx[n] = tag + i; dist[n++] = X * X + Y * Y + Z * Z; }
        else for (let i = a; i < e; i++) {
          const X = pos[3 * i] - cx, Y = pos[3 * i + 1] - cy, Z = pos[3 * i + 2] - cz, F = X * fx + Y * fy + Z * fz;
          if (F <= 0) continue;
          const H = Math.abs(X * rx + Y * ry + Z * rz), V = Math.abs(X * ux + Y * uy + Z * uz);      // outside the widened view only splats that are large enough to reach into the view
          if (H > F * tx && (H > F * lx || H - F * vx > reach[size[i]] * Math.hypot(1, H / F))) continue;
          if (V > F * ty && (V > F * ly || V - F * vy > reach[size[i]] * Math.hypot(1, V / F))) continue;
          idx[n] = tag + i; dist[n++] = X * X + Y * Y + Z * Z;
        }
      }
    }
    if (n > v.max && v.soft && v.all) { v.all = false; level--; continue; }
    if (n <= v.max || level >= 2 || v.all) break;
  }
  // Counting sort, farthest first. The key is the squared distance's float32 pattern: 2048 steps for every doubling, from 2^-12 to 2^20 m2.
  count.fill(0); const base = (127 - 12) << 11, key = (q) => { const k = (q >>> 12) - base; return 65535 - (k < 0 ? 0 : k > 65535 ? 65535 : k); };
  for (let i = 0; i < n; i++) count[key(bitsOf[i])]++;
  for (let i = 0, s = 0; i < 65536; i++) { const c = count[i]; count[i] = s; s += c; }
  const rows = Math.max(1, Math.ceil(n / 1024)), size = rows * 1024; let out = pool.pop();
  if (!out || out.length < size) out = new Uint32Array(Math.ceil(size * 1.25 / 1024) * 1024);
  for (let i = 0; i < n; i++) out[count[key(bitsOf[i])]++] = idx[i];
  let probe;      // for vis.js, _prove: the middle row of the order, and how many of its centres are in the view
  if (v.probe && n >= 1024) {
    const row = (n >> 10) >> 1, by = new Map(v.cells.flatMap((c) => (cells.get(c)?.parts ?? []).map((p) => [p.id, p]))); let inside = 0;
    for (let i = row << 10; i < (row + 1) << 10; i++) { const { pos } = by.get(out[i] >>> 27), k = 3 * (out[i] & 0x1fffff), X = pos[k] - cx, Y = pos[k + 1] - cy, Z = pos[k + 2] - cz, F = X * fx + Y * fy + Z * fz;
      if (F > 0.1 && Math.abs(X * rx + Y * ry + Z * rz) < F * vx && Math.abs(X * ux + Y * uy + Z * uz) < F * vy) inside++; }
    probe = { row, inside };
  }
  postMessage({ t: "order", seq: v.seq, n, level, probe, fading: v.cells.some((c) => cells.get(c)?.fading), cells: v.cells, out, ms: performance.now() - t0 }, [out.buffer]);
}
onmessage = ({ data: d }) => {
  const fail = (e) => postMessage({ t: "failed", id: d.id, cell: d.cell, why: String(e), unfit: e?.cause === "decode" });
  if (d.t === "view") sort(d);
  else if (d.t === "back") { if (pool.length < 3) pool.push(d.out); }
  else if (d.t === "part") loadPart(d).catch(fail);
  else if (d.t === "list") loadList(d).catch(fail);
  else if (d.t === "clear") { gen++; cells.clear(); }
};
