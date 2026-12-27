#!/usr/bin/env python3
"""Top-down picture of a trained scene (a floor-plan-like map): everything above --zcut is removed (roofs, ceilings,
tree crowns), the rest is rendered straight down from far above with a long lens (= orthographic), in tiles.
Usage: top_view.py PLY OUT.jpg --cams transforms.json [--margin 12] [--cell 0.05] [--zcut 0.6] [--tile 2048]
The box is the bounding box of the camera positions in transforms.json plus --margin (scene units, z up).
Writes OUT.jpg (north = +y up, x to the right) and OUT.json {"box": [x0, y0, x1, y1], "cell": units per pixel}.
"""
import argparse, json
import numpy as np, torch
from PIL import Image
from gsplat import rasterization

ap = argparse.ArgumentParser()
ap.add_argument("ply"); ap.add_argument("out"); ap.add_argument("--cams", required=True)
ap.add_argument("--margin", type=float, default=12.0); ap.add_argument("--cell", type=float, default=0.05)
ap.add_argument("--zcut", type=float, default=0.6); ap.add_argument("--tile", type=int, default=2048)
ap.add_argument("--min_opacity", type=float, default=0.0)
a = ap.parse_args()
dev = "cuda"
f = open(a.ply, "rb"); h = b""
while not h.endswith(b"end_header\n"): h += f.readline()
hd = h.decode(); n = int(hd.split("element vertex ")[1].split()[0])
names = [l.split()[-1] for l in hd.splitlines() if l.startswith("property")]
A = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names)); col = {k: i for i, k in enumerate(names)}
g = lambda *ks: torch.tensor(A[:, [col[k] for k in ks]], device=dev)
means = g("x", "y", "z"); quats = g("rot_0", "rot_1", "rot_2", "rot_3"); scales = torch.exp(g("scale_0", "scale_1", "scale_2"))
opac = torch.sigmoid(g("opacity")[:, 0]); dc = g("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :]
nrest = len([k for k in names if k.startswith("f_rest_")]); K_sh = nrest // 3
sh = torch.cat([dc, g(*[f"f_rest_{i}" for i in range(nrest)]).reshape(n, 3, K_sh).transpose(1, 2)], 1); deg = int(round(np.sqrt(K_sh + 1))) - 1
C = np.array([np.array(fr["transform_matrix"])[:3, 3] for fr in json.load(open(a.cams))["frames"]])
x0, y0 = C[:, :2].min(0) - a.margin; x1, y1 = C[:, :2].max(0) + a.margin
keep = (means[:, 2] < a.zcut) & (opac > a.min_opacity) & (means[:, 0] > x0 - 5) & (means[:, 0] < x1 + 5) & (means[:, 1] > y0 - 5) & (means[:, 1] < y1 + 5)
means, quats, scales, opac, sh = means[keep], quats[keep], scales[keep], opac[keep], sh[keep]
W = int(np.ceil((x1 - x0) / a.cell)); H = int(np.ceil((y1 - y0) / a.cell)); print(f"box {x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}  {W}x{H} px, {int(keep.sum())} of {n} splats")
out = np.zeros((H, W, 3), np.uint8); Z = 3000.0; F = Z / a.cell            # camera Z units above: rays are parallel to < 0.02 deg per tile
R = np.array([[1., 0, 0], [0, -1, 0], [0, 0, -1]])                          # camera x = east, y = south (image down), looking down
for ty in range(0, H, a.tile):
    for tx in range(0, W, a.tile):
        w = min(a.tile, W - tx); hh = min(a.tile, H - ty)
        cx = x0 + (tx + w / 2) * a.cell; cy = y1 - (ty + hh / 2) * a.cell
        c2w = np.eye(4); c2w[:3, :3] = R; c2w[:3, 3] = [cx, cy, a.zcut + Z]
        Km = torch.tensor([[F, 0, w / 2], [0, F, hh / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
        with torch.no_grad():
            o, al, _ = rasterization(means, quats, scales, opac, sh, torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=dev)[None], Km, w, hh,
                                     sh_degree=deg, near_plane=1.0, far_plane=Z + 1e4)
        out[ty:ty + hh, tx:tx + w] = ((o[0, ..., :3] + (1 - al[0])).clamp(0, 1) * 255).byte().cpu().numpy()   # on white
Image.fromarray(out).save(a.out, quality=90)
json.dump({"box": [float(x0), float(y0), float(x1), float(y1)], "cell": a.cell, "zcut": a.zcut}, open(a.out.rsplit(".", 1)[0] + ".json", "w"))
print("saved", a.out)
