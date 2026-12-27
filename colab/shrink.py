#!/usr/bin/env python3
"""Remove the Gaussians that hardly draw anything, without training.
shrink.py PLY CAMS_JSON OUT_DIR [--thr 0.5,1,2,4,8] [--write 2]
CAMS_JSON: {"score": [c2w...], "test": [[name, c2w]...]} (OpenCV camera-to-world). For every score view (720 x 720, 90 deg) the weight each Gaussian has in the
picture, summed over the pixels, is read from the gradient of a constant colour; its score is the largest sum over all views (pixels). Below the threshold it goes.
Each threshold is judged on the test views (1280 x 960), new picture against old: PSNR, share of pixels that change by more than 4 and 8 of 255, loss of opacity.
Writes score.npy, result.json, worst views as pictures, and PLY_t{THR}.ply for --write."""
import argparse, json, os, re, time, numpy as np, torch
from PIL import Image
from gsplat import rasterization
ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("cams"); ap.add_argument("out"); ap.add_argument("--thr", default="0.5,1,2,4,8"); ap.add_argument("--write", default=""); a = ap.parse_args(); dev = "cuda"; os.makedirs(a.out, exist_ok=True)
f = open(a.ply, "rb"); h = b""
while not h.endswith(b"end_header\n"): h += f.readline()
n = int(h.decode().split("element vertex ")[1].split()[0]); names = [l.split()[-1] for l in h.decode().splitlines() if l.startswith("property")]; A = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names)); col = {k: i for i, k in enumerate(names)}
g = lambda *ks: torch.tensor(A[:, [col[k] for k in ks]], device=dev)
P, Q, S, O = g("x", "y", "z"), g("rot_0", "rot_1", "rot_2", "rot_3"), torch.exp(g("scale_0", "scale_1", "scale_2")), torch.sigmoid(g("opacity")[:, 0]); nr = len([k for k in names if k.startswith("f_rest_")]); SH = torch.cat([g("f_dc_0", "f_dc_1", "f_dc_2")[:, None], g(*[f"f_rest_{i}" for i in range(nr)]).reshape(n, 3, nr // 3).transpose(1, 2)], 1) if nr else g("f_dc_0", "f_dc_1", "f_dc_2")[:, None]; deg = int(round(np.sqrt(nr // 3 + 1))) - 1
def cam(M, w, hh, fov=90.0): fx = w / 2 / np.tan(np.radians(fov) / 2); return torch.tensor(np.linalg.inv(np.array(M)), dtype=torch.float32, device=dev)[None], torch.tensor([[fx, 0, w / 2], [0, fx, hh / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
C = json.load(open(a.cams)); sp = a.out + "/score.npy"
if os.path.exists(sp): score = torch.tensor(np.load(sp), device=dev)
else:
    score = torch.zeros(n, device=dev); t0 = time.time()
    for i, M in enumerate(C["score"]):
        V, K = cam(M, 720, 720); one = torch.ones(n, 1, device=dev, requires_grad=True); r, _, _ = rasterization(P, Q, S, O, one, V, K, 720, 720, sh_degree=None); r.sum().backward(); score = torch.maximum(score, one.grad[:, 0])
        if i % 1000 == 0: print(i, "/", len(C["score"]), round(time.time() - t0), "s", flush=True)
    np.save(sp, score.cpu().numpy())
print("score percentiles 10..90", np.percentile(score.cpu().numpy(), range(10, 100, 10)).round(2).tolist())
def draw(k, M):
    V, K = cam(M, 1280, 960)
    with torch.no_grad(): r, al, _ = rasterization(P[k], Q[k], S[k], O[k], SH[k], V, K, 1280, 960, sh_degree=deg)
    return r[0].clamp(0, 1), al[0, ..., 0]
allk = torch.ones(n, dtype=torch.bool, device=dev); base = []
for name, M in C["test"]: r, al = draw(allk, M); base.append(((r * 255).byte().cpu(), al.half().cpu()))
res = {}
for t in [float(x) for x in a.thr.split(",")]:
    k = score >= t; R = []
    for (name, M), (b, ba) in zip(C["test"], base):
        r, al = draw(k, M); b = b.to(dev).float() / 255; d = (r - b).abs().amax(-1); R.append((name, float(-10 * torch.log10(((r - b) ** 2).mean() + 1e-9)), float((d > 4 / 255).float().mean()), float((d > 8 / 255).float().mean()), float((ba.to(dev).float() - al).clamp(min=0).mean()), float(((ba.to(dev).float() - al) > .1).float().mean())))
    v = np.array([x[1:] for x in R]); s = {"kept": int(k.sum()), "share": round(float(k.float().mean()), 4), "psnr_mean": round(v[:, 0].mean(), 2), "psnr_p5": round(float(np.percentile(v[:, 0], 5)), 2), "gt4": round(v[:, 1].mean(), 5), "gt8": round(v[:, 2].mean(), 5), "gt8_p95": round(float(np.percentile(v[:, 2], 95)), 5), "alpha_loss": round(v[:, 3].mean(), 5), "holes": round(v[:, 4].mean(), 6)}; res[t] = s; print(t, s, flush=True)
    for name, *_ in sorted(R, key=lambda x: x[1])[:4]:
        M = dict((x[0], x[1]) for x in C["test"])[name]; Image.fromarray((torch.cat([draw(allk, M)[0], draw(k, M)[0]], 1) * 255).byte().cpu().numpy()).save(f"{a.out}/worst_t{t:g}_{name}.jpg", quality=92)
    if f"{t:g}" in a.write.split(","):
        with open(a.ply[:-4] + f"_t{t:g}.ply", "wb") as o: o.write(re.sub(rb"element vertex +\d+", b"element vertex " + str(int(k.sum())).encode(), h)); o.write(A[k.cpu().numpy()].tobytes())
json.dump(res, open(a.out + "/result.json", "w"), indent=1)
