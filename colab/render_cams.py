#!/usr/bin/env python3
"""Render a trained model from an explicit list of cameras (for off-path review; no ground truth).
Usage: render_cams.py PLY CAMS_JSON OUT_DIR [--w 1280] [--h 960] [--fov 90 (horizontal, degrees)] [--bg 1,0,1]
CAMS_JSON: list of {"name": ..., "c2w": 4x4 OpenCV camera-to-world (x right, y down, z forward)}.
Writes OUT_DIR/<name>.jpg and alpha.json (mean alpha and share of pixels with alpha < 0.5 per camera). The background
colour (default magenta) shows where nothing is rendered.
Optional per camera: "gain" (see --use_gain) and "beyond": ["below"|"above", z] = also report which share of each opaque pixel is made by
Gaussians on the far side of that height (a floor drawn by the storey below; alpha.json "beyond_mean", "beyond_gt05")."""
import argparse, json, os
import numpy as np, torch
from PIL import Image
from gsplat import rasterization

ap = argparse.ArgumentParser()
ap.add_argument("ply"); ap.add_argument("cams"); ap.add_argument("out")
ap.add_argument("--w", type=int, default=1280); ap.add_argument("--h", type=int, default=960); ap.add_argument("--fov", type=float, default=90.0)
ap.add_argument("--bg", default="1,0,1")
ap.add_argument("--sh0", type=int, default=0, help="1: base colour only (SH degree 0), to see what the view-dependent terms add")
ap.add_argument("--use_gain", type=int, default=0, help="multiply colours by the camera's \"gain\" (models trained on exposure-normalised photos)")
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
rest = g(*[f"f_rest_{i}" for i in range(nrest)]).reshape(n, 3, K_sh).transpose(1, 2)
sh = torch.cat([dc, rest], 1); deg = int(round(np.sqrt(K_sh + 1))) - 1
if a.sh0: sh, deg = dc, 0
fx = a.w / 2 / np.tan(np.radians(a.fov) / 2); K = torch.tensor([[fx, 0, a.w / 2], [0, fx, a.h / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
bg = torch.tensor([[float(x) for x in a.bg.split(",")]], dtype=torch.float32, device=dev); stats = {}
for c in json.load(open(a.cams)):
    w2c = torch.tensor(np.linalg.inv(np.array(c["c2w"])), dtype=torch.float32, device=dev)[None]
    with torch.no_grad():
        out, al, _ = rasterization(means, quats, scales, opac, sh, w2c, K, a.w, a.h, sh_degree=deg)
        out = out[..., :3] * (c.get("gain", 1.0) if a.use_gain else 1.0) + (1 - al) * bg[0]
        if c.get("beyond"):
            side, z = c["beyond"]; far = ((means[:, 2] < z) if side == "below" else (means[:, 2] > z)).float()[:, None]
            sh_, _, _ = rasterization(means, quats, scales, opac, far.repeat(1, 3), w2c, K, a.w, a.h, sh_degree=None)
            ok = al[0, ..., 0] > 0.5; q = sh_[0, ..., 0][ok] / al[0, ..., 0][ok]; share = (float(q.mean()), float((q > 0.5).float().mean())) if ok.any() else (None, None)
    Image.fromarray((out[0, ..., :3].clamp(0, 1) * 255).byte().cpu().numpy()).save(os.path.join(a.out, c["name"] + ".jpg"), quality=90)
    stats[c["name"]] = {"alpha_mean": float(al.mean()), "alpha_lt05": float((al < 0.5).float().mean())}
    if c.get("beyond"): stats[c["name"]].update(beyond_mean=share[0], beyond_gt05=share[1])
json.dump(stats, open(os.path.join(a.out, "alpha.json"), "w")); print(len(stats), "renders ->", a.out)
