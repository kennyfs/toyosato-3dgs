"""On the VM: checkpoint copies for timing the order of the splats in memory: spfast_sortck.py CKPT.tar OUT_DIR ORDER   ORDER: same | morton. Both start with an empty Adam state."""
import io, os, shutil, sys, tarfile, numpy as np
src, out, order = sys.argv[1:]; os.makedirs(out, exist_ok=True); shutil.copy(os.path.dirname(src) + "/config.json", out); t = tarfile.open(src); A, names = {}, []
for m in t.getmembers():
    b = t.extractfile(m).read(); names.append(m.name); A[m.name] = np.load(io.BytesIO(b)) if m.name.endswith(".npy") else b
N = len(A["world.opacities.npy"]); X = A["world.means.npy"].reshape(N, 3); p = np.arange(N)
if order == "morton":
    lo, hi = np.percentile(X, 1, 0), np.percentile(X, 99, 0); q = np.clip((X - lo) / (hi - lo).max() * 1023, 0, 1023).astype(np.uint64); k = np.zeros(N, np.uint64)
    for b in range(10):
        for a in range(3): k |= (q[:, a] >> np.uint64(b) & np.uint64(1)) << np.uint64(3 * b + a)
    p = np.argsort(k, kind="stable")
for k in names:
    a = A[k]
    if k.startswith("world.") or k in ("eng.radii.npy", "eng.accum_buffer.npy", "eng.visit_counters.npy", "eng.projective_state.npy", "eng.projective_information.npy"): A[k] = a.reshape(N, -1)[p].reshape(-1)
    elif "qfpbo" in k or k.startswith("eng.sh_quant") or k == "eng.bias_correction_steps.npy": A[k] = np.zeros_like(a)
v = np.frombuffer(A["eng.world.sh_vq16.q.npy"].tobytes(), "<u2"); b = A["eng.world.sh_vq16.qb.npy"].reshape(-1, 2); i = np.arange(len(v)) >> 8; f = b[i, 0] + (b[i, 1] - b[i, 0]) * (v / np.float32(65535)); f = f.reshape(N, -1)[p].reshape(-1)
print("SH range", f.min(), f.max()); g = np.pad(f, (0, -len(f) % 256), mode="edge").reshape(-1, 256); lo, hi = g.min(1), g.max(1)
A["eng.world.sh_vq16.q.npy"] = np.frombuffer(np.round((f - lo[i]) / np.maximum(hi - lo, 1e-12)[i] * 65535).astype("<u2").tobytes(), np.uint8); A["eng.world.sh_vq16.qb.npy"] = np.stack([lo, hi], 1).reshape(-1).astype(np.float32)
with tarfile.open(out + "/A.tar", "w") as o:
    for k in names:
        if k.endswith(".npy"): w = io.BytesIO(); np.save(w, A[k]); b = w.getvalue()
        else: b = A[k]
        m = tarfile.TarInfo(k); m.size = len(b); o.addfile(m, io.BytesIO(b))
print("written", out)
