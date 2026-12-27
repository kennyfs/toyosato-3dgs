// Gives back memory that Spark keeps after it no longer needs it. No effect on the picture (except shDegree, below).
//
// 1. Decode workers. Spark decodes a file and builds its LoD tree in a pool of up to four workers that it never ends, and
//    a worker's WebAssembly memory never shrinks. Measured with Spark 2.4's worker code (one 0.86M part, SH degree 3):
//    381 MB after the first part and 200-290 MB more for each further one, because the decoded splats are only freed when
//    the garbage collector happens to run (1.6 GB after six parts in one worker). So each worker is ended as soon as its
//    result has arrived and started again for the next file. ?wfree=0 keeps them.
// 2. CPU copies. The splat data (32 bytes a splat, 96 with SH degree 3) stays in JS arrays after its upload to the GPU;
//    only raycasts and exports read it, which the viewer does not use. Free it once every texture is uploaded, and the
//    LoD tree once the LoD worker has its copy. ?free=0 keeps them. After a lost WebGL context there is nothing left to
//    upload again: the page reloads (index.html).
// 3. shDegree: highest band of view-dependent colour that is kept (?sh=0..3). The third takes a third of a splat's
//    memory; touch devices leave it out, a small change in highlights.

const DECODE = /^(load|tinyLod|qualityLod)/;   // the pool's calls; the sort and LoD workers get others and are never ended

// Stands in for a Worker of Spark: passes everything through, ends the real one when a decode call has finished and
// starts a new one from the same code for the next call. Spark's blob URL is revoked by the worker itself at its start,
// so the code is read once, before the first start.
let code = null, codeReady = null;
export function installWorkers(on, Native = self.Worker) {
  if (!on || !Native || self.Worker.isEndable) return;
  self.Worker = class EndableWorker {
    static isEndable = true;
    constructor(url, options) {
      this.options = options; this.errors = []; this.onmessage = null; this.init = null; this.open = new Set(); this.decoder = false;
      codeReady ??= fetch(url).then((r) => r.blob()).then((b) => { code = b; }, () => { codeReady = null; });   // no code: no worker is ended; the next one tries again
      this._start(url);
    }
    _start(url) {
      const w = new Native(url, this.options); this.real = w;
      w.onmessage = (e) => {
        if (w !== this.real) return;
        this.onmessage?.(e);
        const { id, status } = e.data ?? {};
        if (status !== undefined || !this.open.delete(id)) return;
        if (this.decoder && !this.open.size && code && this.init) { w.terminate(); this.real = null; }
      };
      for (const f of this.errors) w.addEventListener("error", f);
    }
    addEventListener(type, f) { if (type === "error") this.errors.push(f); this.real?.addEventListener(type, f); }
    postMessage(msg, options) {
      if (msg?.name === "init-wasm") this.init = msg;   // holds the compiled module, which can be sent any number of times
      if (!this.real) {
        const url = URL.createObjectURL(code);
        this._start(url);
        this.real.postMessage(this.init);
      }
      if (msg?.id !== undefined) { this.open.add(msg.id); this.decoder ||= DECODE.test(msg.name); }
      this.real.postMessage(msg, options);
    }
    terminate() { this.real?.terminate(); this.real = null; this.init = null; }
  };
}

export const lodOf = (mesh) => mesh?.extSplats?.lodSplats ?? mesh?.packedSplats?.lodSplats ?? null;   // null: no LoD tree
const splatsOf = (mesh) => lodOf(mesh) ?? mesh?.extSplats ?? mesh?.packedSplats;

// Call after the mesh has loaded and before it is added to the scene: Spark uploads every band that is there, whatever
// its own maxSh says.
export function limitSh(mesh, degree) {
  if (!(degree < 3)) return;
  const x = splatsOf(mesh)?.extra; if (!x) return;
  delete x.sh3; delete x.sh3a; delete x.sh3b;
  if (degree < 2) delete x.sh2;
  if (degree < 1) delete x.sh1;
}

function texturesOf(s) {
  const base = s.textures ?? [s.getTexture()];   // ExtSplats has two, PackedSplats one
  return [...base, ...Object.values(s.ensureShTextures()).map((d) => d.value)];
}
const uploaded = (renderer, t) => renderer.properties.get(t)?.__version === t.version;

// Uploads one texture of a part that has not been drawn yet, so that walking into its building does not upload all of
// them in one frame. Returns false when there is nothing left to upload.
export function uploadOne(renderer, mesh) {
  const s = splatsOf(mesh); if (!s) return false;
  const t = texturesOf(s).find((q) => !uploaded(renderer, q));
  if (t) renderer.initTexture(t);
  return !!t;
}

// Frees the CPU copies of a part whose textures are all on the GPU; tree: also its LoD tree, which the page may do only when
// the LoD worker keeps its copy for good. Returns true when done (or nothing to do).
export function freeCopies(renderer, spark, mesh, tree) {
  const s = splatsOf(mesh); if (!s) return true;
  const ts = texturesOf(s);
  if (!ts.every((t) => uploaded(renderer, t))) return false;
  if (tree && s.extra.lodTree && !spark.lodIds.has(s)) return false;
  for (const t of ts) t.image.data = null;
  if (s.extArrays) s.extArrays = [new Uint32Array(0), new Uint32Array(0)];
  if (s.packedArray) s.packedArray = new Uint32Array(0);
  for (const k of ["sh1", "sh2", "sh3", "sh3a", "sh3b"]) if (s.extra[k]) s.extra[k] = new Uint32Array(0);   // Spark reads "is it there" from these
  if (tree) delete s.extra.lodTree;
  return true;
}

// The LoD worker drops the tree of a mesh that was not drawn for lodCleanupTimeoutMs and has to build it again when the
// mesh comes back. The page keeps the trees (view cells hide parts for longer than that), so a mesh that goes for good
// has to be marked: Spark then drops its tree at the next LoD pass.
export function dropTree(spark, mesh) {
  const r = spark.lodIds.get(lodOf(mesh));
  if (r) r.lastTouched = -Infinity;
}

// Hands the LoD worker the tree of a part that is not drawn yet (once; Spark tries again itself when the part is drawn).
// Spark skips a LoD pass while the worker is busy and does not ask for a new one, so do that here.
const asked = new WeakSet();
export function initTree(spark, mesh) {
  const s = lodOf(mesh); if (!s || asked.has(s) || spark.lodIds.has(s)) return;
  spark.ensureLodWorker().tryExclusive(async (w) => {
    asked.add(s);
    try { if (!spark.lodIds.has(s) && s.extra.lodTree) await spark.initLodTree(w, s); } catch (e) { console.warn("initLodTree", e); }
    if (spark.lodDirty || spark.lodInitQueue.length) spark.setDirty();
  });
}
