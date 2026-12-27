#!/usr/bin/env python3
"""Delete the Gaussians whose centre is inside a box in building axes (the viewer's ?edit=1 tool gives it as box=u0,u1,v0,v1,z0,z1).
box_cut.py IN.ply OUT.ply BOX [BOX ...] [--angle 24] [--reach A]   --reach A: also those outside whose A-sigma extent along an axis reaches into the box while their opacity is above 0.1"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gs_xform import read_ply, write_ply  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("box", nargs="+"); ap.add_argument("--angle", type=float, default=24); ap.add_argument("--reach", type=float, default=0)
a = ap.parse_args([" " + x if x.startswith("-") and "," in x else x for x in sys.argv[1:]])
hd, names, X = read_ply(a.src); c = {n: i for i, n in enumerate(names)}; t = np.radians(a.angle); R = np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1]])
P = X[:, [c["x"], c["y"], c["z"]]].astype(float) @ R.T; ext = np.zeros_like(P)
if a.reach:
    w, x, y, z = (X[:, [c[f"rot_{i}"] for i in range(4)]].astype(float) / np.linalg.norm(X[:, [c[f"rot_{i}"] for i in range(4)]], axis=1, keepdims=True)).T; S = np.exp(X[:, [c[f"scale_{i}"] for i in range(3)]].astype(float))
    Q = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    ext = a.reach * np.sqrt((((R @ Q) * S[:, None]) ** 2).sum(2)) * (X[:, c["opacity"]] > np.log(.1 / .9))[:, None]
drop = np.zeros(len(P), bool)
for b in a.box:
    lo, hi = np.array([float(v) for v in b.split(",")]).reshape(3, 2).T; assert (lo < hi).all(), b
    k = np.all((P + ext > lo) & (P - ext < hi), 1); print(b.strip(), "centre inside", int(np.all((P > lo) & (P < hi), 1).sum()), "deleted", int(k.sum())); drop |= k
write_ply(a.dst, hd, X[~drop]); print(f"{len(X)} -> {int((~drop).sum())}")
