#!/usr/bin/env python3
"""Float renders of a PLY for measuring small colour differences. float_views.py PLY CAMS_JSON OUT.npz [--w 960 --h 600 --fov 90]   CAMS_JSON: [{"name", "c2w"}] (OpenCV).
Saves for every camera NAME (all SH degrees) and NAME__0 (base colour only), values as trained (display-encoded), float16, over black; NAME__a the opacity."""
import argparse, json, numpy as np, torch
from gsplat import rasterization
ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("cams"); ap.add_argument("out"); ap.add_argument("--w", type=int, default=960); ap.add_argument("--h", type=int, default=600); ap.add_argument("--fov", type=float, default=90.0); a = ap.parse_args(); dev = "cuda"
f = open(a.ply, "rb"); h = b""
while not h.endswith(b"end_header\n"): h += f.readline()
n = int(h.decode().split("element vertex ")[1].split()[0]); names = [l.split()[-1] for l in h.decode().splitlines() if l.startswith("property")]; A = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names)); col = {k: i for i, k in enumerate(names)}
g = lambda *ks: torch.tensor(A[:, [col[k] for k in ks]], device=dev); nr = len([k for k in names if k.startswith("f_rest_")]); dc = g("f_dc_0", "f_dc_1", "f_dc_2")[:, None]
P, Q, S, O, SH = g("x", "y", "z"), g("rot_0", "rot_1", "rot_2", "rot_3"), torch.exp(g("scale_0", "scale_1", "scale_2")), torch.sigmoid(g("opacity")[:, 0]), torch.cat([dc, g(*[f"f_rest_{i}" for i in range(nr)]).reshape(n, 3, nr // 3).transpose(1, 2)], 1); deg = int(round(np.sqrt(nr // 3 + 1))) - 1
fx = a.w / 2 / np.tan(np.radians(a.fov) / 2); K = torch.tensor([[fx, 0, a.w / 2], [0, fx, a.h / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]; R = {}
for c in json.load(open(a.cams)):
    V = torch.tensor(np.linalg.inv(np.array(c["c2w"])), dtype=torch.float32, device=dev)[None]
    with torch.no_grad():
        for t, s, d in (("", SH, deg), ("__0", dc, 0)): r, al, _ = rasterization(P, Q, S, O, s, V, K, a.w, a.h, sh_degree=d); R[c["name"] + t] = r[0].cpu().numpy().astype(np.float16)
    R[c["name"] + "__a"] = al[0, ..., 0].cpu().numpy().astype(np.float16)
np.savez(a.out, **R); print(len(R), "arrays")
