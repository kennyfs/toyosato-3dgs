#!/usr/bin/env python3
"""Render held-out views with their accumulated alpha (no background), so a background (e.g. a Spirula skybox) can be
composited later on the workstation. Same camera handling as eval_ply2.py.
Usage: render_rgba.py PLY HOLDOUT_JSON OUT_DIR [--every 5]  -> OUT_DIR/<index>.png (RGBA: colour over black, alpha)"""
import argparse, json, os
import numpy as np, torch
from PIL import Image
from gsplat import rasterization
ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("holdout"); ap.add_argument("out"); ap.add_argument("--every", type=int, default=5)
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
H = json.load(open(a.holdout)); k = 0
for i, fr in enumerate(H["frames"]):
    if i % a.every: continue
    c2w = np.array(fr["transform_matrix"]) @ np.diag([1, -1, -1, 1.0])
    w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=dev)[None]
    K = torch.tensor([[fr["fl_x"], 0, fr["cx"]], [0, fr["fl_y"], fr["cy"]], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
    with torch.no_grad():
        rgb, al, _ = rasterization(means, quats, scales, opac, sh, w2c, K, fr["w"], fr["h"], sh_degree=deg)
    im = torch.cat([rgb[0].clamp(0, 1), al[0].clamp(0, 1)], -1)
    Image.fromarray((im * 255 + 0.5).byte().cpu().numpy(), "RGBA").save(os.path.join(a.out, f"{i:04d}.png")); k += 1
print("rendered", k, "views to", a.out)
