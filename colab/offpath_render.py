#!/usr/bin/env python3
"""Renders of a trained model from cameras moved OFF the recorded path (no ground truth: for side-by-side judging of
arms by eye). For each chosen held-out view: an upright camera at its position looking along its horizontal heading,
then the same camera moved sideways, down, ... Scene is z-up.
Usage: offpath_render.py PLY HOLDOUT_JSON OUT_DIR --views 3,40,77 [--unit 2.2 (scene units per metre)] [--size 1440]
       [--offsets on:0,0,0;left06:-0.6,0,0;right06:0.6,0,0;down05:0,-0.5,0  (name:right,up,forward in metres)]
Writes OUT_DIR/p<NN>_<name>.jpg (90 degree field of view) and cams.json.
"""
import argparse, json, os
import numpy as np, torch
from PIL import Image
from gsplat import rasterization

ap = argparse.ArgumentParser()
ap.add_argument("ply"); ap.add_argument("holdout"); ap.add_argument("out"); ap.add_argument("--views", required=True)
ap.add_argument("--unit", type=float, default=1.0); ap.add_argument("--size", type=int, default=1440)
ap.add_argument("--offsets", default="on:0,0,0;left06:-0.6,0,0;right06:0.6,0,0;down05:0,-0.5,0")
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
H = json.load(open(a.holdout))["frames"]; S = a.size; K = torch.tensor([[S / 2, 0, S / 2], [0, S / 2, S / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
offs = [(o.split(":")[0], [float(x) for x in o.split(":")[1].split(",")]) for o in a.offsets.split(";")]; up = np.array([0, 0, 1.0]); cams = {}
for k, i in enumerate(int(x) for x in a.views.split(",")):
    m = np.array(H[i]["transform_matrix"]); p = m[:3, 3]; fw = -m[:3, 2]; fh = fw - (fw @ up) * up; fh /= np.linalg.norm(fh); r = np.cross(fh, up)
    for name, (dr, du, df) in offs:
        c2w = np.eye(4); c2w[:3, 0] = r; c2w[:3, 1] = -up; c2w[:3, 2] = fh; c2w[:3, 3] = p + a.unit * (dr * r + du * up + df * fh)
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=dev)[None]
        with torch.no_grad():
            out, al, _ = rasterization(means, quats, scales, opac, sh, w2c, K, S, S, sh_degree=deg)
        Image.fromarray((out[0, ..., :3].clamp(0, 1) * 255).byte().cpu().numpy()).save(os.path.join(a.out, f"p{k:02d}_{name}.jpg"), quality=92)
        cams[f"p{k:02d}_{name}"] = {"src": H[i]["file_path"], "c2w": c2w.tolist(), "alpha": float(al.mean())}
json.dump(cams, open(os.path.join(a.out, "cams.json"), "w")); print(len(cams), "renders ->", a.out)
