#!/usr/bin/env python3
"""Light meter from a trained model: for each camera of CAMS_JSON (list of {name, c2w}, OpenCV), render a small square
view and report the log-mean luminance of what is there, in the model's linear light. Used with the six cube faces of a
point to measure how bright a place is in every direction (viewer auto exposure from the model instead of the camera).
Colours are tone-mapped photo values (S recipe / plan B: linear light x gain -> shoulder curve [a 0.4, xm 2.7] -> sRGB):
decoded back to linear light. Pixels with alpha < 0.5 (sky, nothing there) are left out; pixels are weighted by solid angle.
Writes OUT_JSON {name: {"w": weight of covered pixels, "slog": sum of weight * ln(Y), "cover": covered share}}.
Usage: meter_cams.py PLY CAMS_JSON OUT_JSON [--w 48] [--fov 90]"""
import argparse, json, math
import numpy as np, torch
from gsplat import rasterization

ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("cams"); ap.add_argument("out")
ap.add_argument("--w", type=int, default=48); ap.add_argument("--fov", type=float, default=90.0)
a = ap.parse_args(); dev = "cuda"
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
W = a.w; fx = W / 2 / math.tan(math.radians(a.fov) / 2)
K = torch.tensor([[fx, 0, W / 2], [0, fx, W / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
yy, xx = torch.meshgrid(torch.arange(W, device=dev) + 0.5 - W / 2, torch.arange(W, device=dev) + 0.5 - W / 2, indexing="ij")
SA = (fx / torch.sqrt(xx ** 2 + yy ** 2 + fx ** 2)) ** 3   # solid angle per pixel (relative)
A0, XM = 0.4, 2.7; kk = 3.0
for _ in range(200): kk = math.log(1 + kk * (XM - A0)) / (1 - A0)
def lin(v):  # tone-mapped photo value -> linear light
    d = torch.where(v <= 0.04045, v / 12.92, ((v.clamp(min=0) + 0.055) / 1.055) ** 2.4)
    return torch.where(d <= A0, d, A0 + (torch.exp((d.clamp(min=A0) - A0) / (1 - A0) * math.log1p(kk * (XM - A0))) - 1) / kk)
res = {}
with torch.no_grad():
    for c in json.load(open(a.cams)):
        w2c = torch.tensor(np.linalg.inv(np.array(c["c2w"])), dtype=torch.float32, device=dev)[None]
        out, al, _ = rasterization(means, quats, scales, opac, sh, w2c, K, W, W, sh_degree=deg)
        al = al[0, ..., 0]; rgb = (out[0, ..., :3] / al.clamp(min=1e-4)[..., None]).clamp(0, 1)   # colour of what is there
        L = lin(rgb); Y = 0.2126 * L[..., 0] + 0.7152 * L[..., 1] + 0.0722 * L[..., 2]
        m = (al >= 0.5).float() * SA
        res[c["name"]] = {"w": float(m.sum()), "slog": float((m * torch.log(Y.clamp(min=1e-4))).sum()), "cover": float((al >= 0.5).float().mean())}
json.dump(res, open(a.out, "w")); print(len(res), "views ->", a.out)
