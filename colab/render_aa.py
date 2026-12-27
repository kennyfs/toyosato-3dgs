#!/usr/bin/env python3
"""Render one model at one pose with gsplat's classic and antialiased rasterization (and their difference), to tell whether
a viewer artefact comes from rendering a model in the other mode than it was trained in. Spark's blurAmount (default 0.3)
is the antialiased mode (screen blur with opacity compensation), its preBlurAmount the classic one (blur, no compensation).
Usage: render_aa.py PLY POSE_JSON OUT_DIR [--tag NAME]   POSE_JSON {c2w (OpenCV, 4x4), w, h, hfov (deg)}.
Writes OUT_DIR/NAME_classic.jpg, NAME_antialiased.jpg, NAME_absdiff_x4.jpg."""
import argparse, json, math, os
import numpy as np, torch
from PIL import Image
from gsplat import rasterization
ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("pose"); ap.add_argument("out"); ap.add_argument("--tag", default="m")
a = ap.parse_args(); dev = "cuda"; os.makedirs(a.out, exist_ok=True)
f = open(a.ply, "rb"); h = b""
while not h.endswith(b"end_header\n"): h += f.readline()
hd = h.decode(); n = int(hd.split("element vertex ")[1].split()[0])
names = [l.split()[-1] for l in hd.splitlines() if l.startswith("property")]
A = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names)); col = {k: i for i, k in enumerate(names)}
g = lambda *ks: torch.tensor(A[:, [col[k] for k in ks]], device=dev)
means = g("x", "y", "z"); quats = g("rot_0", "rot_1", "rot_2", "rot_3"); scales = torch.exp(g("scale_0", "scale_1", "scale_2"))
opac = torch.sigmoid(g("opacity")[:, 0]); dc = g("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :]
nrest = len([k for k in names if k.startswith("f_rest_")]); K_sh = nrest // 3
sh = torch.cat([dc, g(*[f"f_rest_{i}" for i in range(nrest)]).reshape(n, 3, K_sh).transpose(1, 2)], 1); deg = int(round(math.sqrt(K_sh + 1))) - 1
del A
P = json.load(open(a.pose)); W, H = P["w"], P["h"]; fx = W / 2 / math.tan(math.radians(P["hfov"]) / 2)
K = torch.tensor([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
w2c = torch.tensor(np.linalg.inv(np.array(P["c2w"])), dtype=torch.float32, device=dev)[None]
img = {}
with torch.no_grad():
    for mode in ("classic", "antialiased"):
        out, al, _ = rasterization(means, quats, scales, opac, sh, w2c, K, W, H, sh_degree=deg, rasterize_mode=mode)
        img[mode] = out[0, ..., :3].clamp(0, 1).cpu().numpy()
        Image.fromarray((img[mode] * 255).astype(np.uint8)).save(os.path.join(a.out, f"{a.tag}_{mode}.jpg"), quality=92)
        print(mode, "mean", img[mode].mean().round(4), "alpha mean", float(al.mean()))
d = np.abs(img["classic"] - img["antialiased"]); print("mean |classic - antialiased|", d.mean().round(4), "p99", np.percentile(d, 99).round(4))
Image.fromarray((np.clip(d * 4, 0, 1) * 255).astype(np.uint8)).save(os.path.join(a.out, f"{a.tag}_absdiff_x4.jpg"), quality=92)
