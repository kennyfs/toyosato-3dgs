"""On the VM: a Spirula checkpoint with its splats sorted along a Morton curve, to measure what the order is worth: spfast_reorder.py IN.tar OUT_DIR [BITS per axis, 10] (OUT_DIR gets the .tar and copies of the run's json files). Split path only (per-splat SH layout, 256 cells a bound)."""
import io, json, os, shutil, sys, tarfile, numpy as np
src, out = sys.argv[1:3]; B = int((sys.argv + ["10"])[3]); os.makedirs(out, exist_ok=True); t = tarfile.open(src); A = {m.name: (np.load(io.BytesIO(t.extractfile(m).read())) if m.name.endswith(".npy") else t.extractfile(m).read()) for m in t.getmembers()}
s = json.loads(A["state.json"]); n, N = s["cur_num_splats"], s["max_num_splats"]; assert not s["use_fused_proj_bwd_optim"], "fused layout"
x = A["world.means.npy"].reshape(-1, 3)[:n].astype("f8"); lo, hi = np.percentile(x, [.5, 99.5], axis=0); q = np.clip((x - lo) / (hi - lo).max() * (1 << B), 0, (1 << B) - 1).astype(np.uint64); key = np.zeros(n, np.uint64)
for b in range(B):
    for a in range(3): key |= ((q[:, a] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + a)
p = np.argsort(key, kind="stable"); P = np.r_[p, np.arange(n, N)]; print("splats", n, "of", N, "mean jump between neighbours before %.3f after %.3f" % (np.linalg.norm(np.diff(x, axis=0), axis=1).mean(), np.linalg.norm(np.diff(x[p], axis=0), axis=1).mean()), flush=True)
def codec(name, dt, two, per_splat, block):       # block = cells a bound; linear between the bound's two ends
    q = A[name + ".q.npy"]; b = A[name + ".qb.npy"]; v = np.frombuffer(q.tobytes(), dt).astype("f4").reshape(-1, two); bb = np.frombuffer(b.tobytes(), "f4").reshape(-1, 2 * two); m = np.iinfo(dt).max; k = np.minimum(np.arange(len(v)) // block, len(bb) - 1)
    f = np.stack([bb[k, 2 * i] + v[:, i] / m * (bb[k, 2 * i + 1] - bb[k, 2 * i]) for i in range(two)], 1); f = f.reshape(-1, per_splat, two); f = f[P[:len(f)]].reshape(-1, two); e = np.arange(0, len(f), block); nb = bb.copy(); r = np.zeros_like(f)
    for i in range(two):
        l, h = np.minimum.reduceat(f[:, i], e), np.maximum.reduceat(f[:, i], e); nb[:len(e), 2 * i], nb[:len(e), 2 * i + 1] = l, h; r[:, i] = np.round((f[:, i] - l[k]) / np.maximum(h - l, 1e-30)[k] * m)
    A[name + ".q.npy"] = np.frombuffer(r.astype(dt).tobytes(), q.dtype).reshape(q.shape); A[name + ".qb.npy"] = np.frombuffer(nb.astype("f4").tobytes(), b.dtype).reshape(b.shape)
done = set()
for a, d in (("means", 3), ("quats", 4), ("scales", 3), ("opacities", 1), ("features_dc", 3)): codec(f"eng.{a}_qfpbo", np.uint16, 2, d, 256 * d); done |= {f"eng.{a}_qfpbo.q.npy", f"eng.{a}_qfpbo.qb.npy"}
K = 3 * s["num_sh"]; codec("eng.sh_quant", np.uint8 if s["sh_optim_bits"] == 8 else np.uint16, 2, K, 256); codec("eng.world.sh_vq16", np.uint16, 1, K, 256); done |= {f"{a}.{b}.npy" for a in ("eng.sh_quant", "eng.world.sh_vq16") for b in ("q", "qb")}
for k, v in A.items():
    if k in done or not k.endswith(".npy") or k.startswith(("eng.bg", "eng.ppisp", "eng.calib")): continue
    if v.shape[0] in (n, N): A[k] = v[P[:v.shape[0]]]
    elif v.size % N == 0: A[k] = v.reshape(N, -1)[P].reshape(v.shape)
    else: print("left as it is:", k, v.shape)
o = tarfile.open(out + "/" + os.path.basename(src), "w")
for m in t.getmembers():
    v = A[m.name]; f = io.BytesIO(); np.save(f, v) if m.name.endswith(".npy") else f.write(v); i = tarfile.TarInfo(m.name); i.size = f.tell(); f.seek(0); o.addfile(i, f)
o.close(); [shutil.copy(os.path.dirname(src) + "/" + f, out) for f in ("config.json", "run.json", "scene_transform.json")]; print("REORDER_DONE", os.path.getsize(out + "/" + os.path.basename(src)))
