"""On the VM: two settings of one image kernel in one build (image_loss_bench): spfast_abcmp.py TAG ENVNAME VALUES MODES [W H ITERS]; the first value is the reference. Prints times and the differences of each output."""
import os, subprocess as sp, sys, numpy as np
t, name, vals, modes = sys.argv[1:5]; w, h, n = (sys.argv[5:8] + ["1440", "1440", "200"][len(sys.argv) - 5:])[:3]; d = f"/content/spfast/{t}"; k = 3 * int(w) * int(h)
for m in modes.split():
    ref = None
    for s in vals.split():
        f = f"/tmp/ab_{s}.bin"; os.path.exists(f) and os.remove(f)
        r = sp.run([d + "/image_loss_bench", m, w, h, n, f], env=dict(os.environ, **{name: s}, LD_LIBRARY_PATH=f"{d}:/usr/lib64-nvidia"), capture_output=True, text=True); print(f"{name}={s}", r.stdout.strip(), r.stderr.strip()[-300:], "rc", r.returncode)
        x = np.fromfile(f, "f4").astype("f8") if os.path.exists(f) else None
        if ref is None: ref = x; continue
        if x is None: continue
        for q, a, b in (("image", ref[:k], x[:k]), ("rest", ref[k:], x[k:])): print(f"   {q}: rms {np.sqrt((a ** 2).mean()):.3e}  rms of difference {np.sqrt(((a - b) ** 2).mean()):.3e}  largest {np.abs(a - b).max():.3e}  nan {int(np.isnan(b).sum())}")
