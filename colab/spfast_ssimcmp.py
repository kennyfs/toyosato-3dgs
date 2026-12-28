"""On the VM: the strip and the tile kernels of blur-tolerant SSIM in one build: spfast_ssimcmp.py TAG [W H ITERS]. Prints times and the differences of gradient and loss map."""
import os, subprocess as sp, sys, numpy as np
t = sys.argv[1]; w, h, n = (sys.argv[2:5] + ["1440", "1440", "50"][len(sys.argv) - 2:])[:3]; d = f"/content/spfast/{t}"; o = {}
for m in os.environ.get("MODES", "ssim_bt ssim_bt_u8 ssim_bt_f16_u8 ssim_bt_f16_u8_mask ssim_bt_f16_u8_sat ssim_bt_f16_u8_mask_sat").split():
    for s in os.environ.get("STRIPS", "0 120").split():
        f = f"/tmp/ssim_{m}_{s}.bin"; r = sp.run([d + "/image_loss_bench", m, w, h, n, f], env=dict(os.environ, SS_SSIM_STRIP=s, LD_LIBRARY_PATH=f"{d}:/usr/lib64-nvidia"), capture_output=True, text=True); print("strip", s, r.stdout.strip(), r.stderr.strip()[-300:], "rc", r.returncode); o[s] = np.fromfile(f, "f4") if os.path.exists(f) else None
        if s != "0" and o["0"] is not None and o[s] is not None:
            k = 3 * int(w) * int(h)
            for q, a, b in (("grad", o["0"][:k], o[s][:k]), ("map", o["0"][k:], o[s][k:])): print(f"   {q}: rms {np.sqrt((a.astype('f8') ** 2).mean()):.3e}  rms of difference {np.sqrt(((a.astype('f8') - b) ** 2).mean()):.3e}  largest {np.abs(a - b).max():.3e}  nan {int(np.isnan(b).sum())}")
