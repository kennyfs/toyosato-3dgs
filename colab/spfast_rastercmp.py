"""On the VM: the colour-only raster kernels against the general ones (raster_bench): spfast_rastercmp.py TAG [N ITERS MACRO SCENES CUT]. Times, and the differences of every output."""
import os, re, subprocess as sp, sys, numpy as np
a = sys.argv[1:] + ["1000000", "30", "2", "mixed", "4"][len(sys.argv) - 2:]; t, n, it, mac, scenes, cut = a[:6]; d = f"/content/spfast/{t}"; W = H = int(os.environ.get("SIZE", 1440)); N = int(n)
for sc in scenes.split(","):
    o = {}
    for s in "01":
        f = f"/tmp/rb_{s}.bin"; os.path.exists(f) and os.remove(f); r = sp.run([d + "/raster_bench", n, it, mac, cut, sc, "2d", str(W), str(H), "0", f, "0"], env=dict(os.environ, SS_RASTER_COLOR=s, LD_LIBRARY_PATH=f"{d}:/usr/lib64-nvidia"), capture_output=True, text=True); x = r.stdout
        s == "0" and print(sc, x.split("\n")[0], "|", x.split("\n")[1] if r.returncode == 0 else r.stderr[-300:]); print("  new" if s == "1" else "  old", " ".join(re.findall(r"(?:fwd|bwd|wt|isect): +[\d.]+", x)), "rc", r.returncode, r.stderr[-200:]); o[s] = np.fromfile(f, "f4") if os.path.exists(f) else None
    if o["0"] is None or o["1"] is None: continue
    P = W * H; V = len(o["0"]) - 2 * N - 5 * P; at = 0
    for k, m in (("screen gradients", V), ("densify weight", N), ("largest weight", N), ("colour", 3 * P), ("transmittance", P), ("last splat", P)):
        x, y = o["0"][at:at + m], o["1"][at:at + m]; at += m
        if k == "last splat": x, y = x.view("i4"), y.view("i4"); print(f"    {k}: different in {(x != y).sum()} of {m}"); continue
        x, y = x.astype("f8"), y.astype("f8"); print(f"    {k}: rms {np.sqrt((x ** 2).mean()):.3e}  rms of difference {np.sqrt(((x - y) ** 2).mean()):.3e}  largest {np.abs(x - y).max():.3e}  nan {int(np.isnan(y).sum())}")
        if k == "screen gradients":
            x, y = x.reshape(-1, 10), y.reshape(-1, 10); print("      per column, relative:", " ".join(f"{np.sqrt(((x[:, c] - y[:, c]) ** 2).mean() / max(1e-30, (x[:, c] ** 2).mean())):.1e}" for c in range(10)))
