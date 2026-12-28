#!/usr/bin/env python3
"""How much of a wall's colour comes from behind it. leak_views.py PLY CAMS_JSON OUT.npz [--gap .3]   CAMS_JSON: [{"name", "c2w"}] (OpenCV).
A pixel's splats are sorted into depth bins; the surface is the bin where half of the weight is reached. NAME__leak: weight of everything more than GAP metres behind the
surface; NAME__front: weight more than GAP before it (haze); NAME__depth: the surface's depth; NAME__lit: the colour (as trained) that the part behind adds, summed over the channels."""
import argparse, json, numpy as np, torch
from gsplat import rasterization
ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("cams"); ap.add_argument("out"); ap.add_argument("--w", type=int, default=960); ap.add_argument("--h", type=int, default=600)
ap.add_argument("--fov", type=float, default=90.0); ap.add_argument("--gap", type=float, default=.3); a = ap.parse_args(); dev = "cuda"
f = open(a.ply, "rb"); h = b""
while not h.endswith(b"end_header\n"): h += f.readline()
n = int(h.decode().split("element vertex ")[1].split()[0]); names = [l.split()[-1] for l in h.decode().splitlines() if l.startswith("property")]
A = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, -1); col = {k: i for i, k in enumerate(names)}; g = lambda *ks: torch.tensor(A[:, [col[k] for k in ks]], device=dev)
P, Q, S, O = g("x", "y", "z"), g("rot_0", "rot_1", "rot_2", "rot_3"), torch.exp(g("scale_0", "scale_1", "scale_2")), torch.sigmoid(g("opacity")[:, 0]); C = (.5 + .28209479 * g("f_dc_0", "f_dc_1", "f_dc_2")).clamp(min=0).sum(1)
fx = a.w / 2 / np.tan(np.radians(a.fov) / 2); K = torch.tensor([[fx, 0, a.w / 2], [0, fx, a.h / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]; R = {}
E = torch.tensor(np.r_[0, np.geomspace(.3, 60, 63), 1e9], dtype=torch.float32, device=dev); nb = len(E) - 1          # bins about 9 % deep
for c in json.load(open(a.cams)):
    V = torch.tensor(np.linalg.inv(np.array(c["c2w"])), dtype=torch.float32, device=dev)[None]; z = P @ V[0, 2, :3] + V[0, 2, 3]; b = (torch.bucketize(z, E) - 1).clamp(0, nb - 1)
    with torch.no_grad():
        W, L = [], []
        for i in range(0, nb, 16):
            on = torch.nn.functional.one_hot(b, nb)[:, i:i + 16].float()
            W.append(rasterization(P, Q, S, O, on, V, K, a.w, a.h)[0][0]); L.append(rasterization(P, Q, S, O, on * C[:, None], V, K, a.w, a.h)[0][0])
        W, L = torch.cat(W, -1), torch.cat(L, -1); cum = W.cumsum(-1); s = (cum < .5 * cum[..., -1:]).sum(-1).clamp(max=nb - 1); d = E[s + 1].clamp(max=60)
        lo = E[:-1][None, None]; far = lo > (d + a.gap)[..., None]; near = E[1:][None, None] < (E[s] - a.gap)[..., None]
        R[c["name"] + "__leak"], R[c["name"] + "__front"], R[c["name"] + "__lit"], R[c["name"] + "__depth"] = [x.cpu().numpy().astype(np.float16) for x in ((W * far).sum(-1), (W * near).sum(-1), (L * far).sum(-1), d)]
np.savez(a.out, **R); print(len(R), "arrays; leak median", round(float(np.median([np.median(R[k]) for k in R if k.endswith("__leak")])), 4))
