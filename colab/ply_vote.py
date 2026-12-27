"""Remove static people from a trained PLY by multi-view voting (person_vote.py's count rule, for nerfstudio-style
transforms and PLY models such as Spirula's run.ply).

A visitor who sits still is seen in hundreds of views; the 2D masks cover them only where the detector found them, so the
views that missed them teach the model a person. Per view, a constant render is backpropagated through
  channel 0 x keep pixels   (vote png == 255)
  channel 1 x person pixels (vote png == 128: dilated real-person instances; the photographer and huge boxes excluded)
so each Gaussian gets its weight on clean and on person pixels. A view votes "person" for a Gaussian when most of its
weight there lies on person pixels; Gaussians that most of their seeing views call a person are deleted.
No photos needed: only poses and vote masks.

usage: python ply_vote.py PLY TRANSFORMS VOTE_DIR OUT_PLY [--scale 2] [--frac 0.5] [--min_seen 3] [--seen_px 1.0]
  VOTE_DIR/<view>/<key>.jpg.png for each frame's file_path .../<view>/<key>.jpg. Writes OUT_PLY and OUT_PLY.vote.json.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from gsplat import rasterization

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, write_ply  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ply"); ap.add_argument("transforms"); ap.add_argument("vote_dir"); ap.add_argument("out_ply")
ap.add_argument("--scale", type=int, default=2, help="render at 1/scale resolution")
ap.add_argument("--frac", type=float, default=0.5, help="delete when person votes / seeing views >= this")
ap.add_argument("--min_seen", type=int, default=3, help="and at least this many person votes")
ap.add_argument("--seen_px", type=float, default=1.0, help="a view sees a Gaussian when its summed weight there is >= this (pixels)")
a = ap.parse_args()
cv2.setNumThreads(4); dev = "cuda"
hd, _, X = read_ply(a.ply); N = len(X)
T = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
means, quats = T(X[:, 0:3]), torch.nn.functional.normalize(T(X[:, 55:59]), dim=1)
scales, opac = torch.exp(T(X[:, 52:55])), torch.sigmoid(T(X[:, 51]))
D = json.load(open(a.transforms)); fr = D["frames"]
seen = torch.zeros(N, dtype=torch.int32, device=dev); pv = torch.zeros(N, dtype=torch.int32, device=dev); used = 0
FLIP = np.diag([1.0, -1.0, -1.0])
for i, f in enumerate(fr):
    v, key = f["file_path"].split("/")[-2:]
    m = cv2.imread(os.path.join(a.vote_dir, v, key + ".png"), 0)
    if m is None: continue
    if not (m == 128).any(): continue  # person-free views are counted in the second pass, for candidates only
    w, h = int(f.get("w", D.get("w"))), int(f.get("h", D.get("h")))
    fx, fy, cx, cy = (float(f.get(k, D.get(k))) / a.scale for k in ("fl_x", "fl_y", "cx", "cy"))
    M = np.array(f["transform_matrix"], float); R = M[:3, :3] @ FLIP; C = M[:3, 3]
    W = np.eye(4); W[:3, :3] = R.T; W[:3, 3] = -R.T @ C
    ww, hh = w // a.scale, h // a.scale
    m = cv2.resize(m, (ww, hh), interpolation=cv2.INTER_NEAREST)
    keep, per = T(m == 255), T(m == 128)
    col = torch.zeros(N, 3, device=dev, requires_grad=True)
    Km = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
    img, _, _ = rasterization(means, quats, scales, opac, col, T(W)[None], Km, ww, hh, sh_degree=None, packed=False)
    ((img[0, ..., 0] * keep).sum() + (img[0, ..., 1] * per).sum()).backward()
    g = col.grad; wk, wp = g[:, 0], g[:, 1]
    s = (wk + wp) >= a.seen_px; seen += s.int(); pv += (s & (wp > wk)).int(); used += 1
    if i % 1000 == 0: print(f"view {i}/{len(fr)} used {used} person-voted Gaussians so far {int((pv > 0).sum())}", flush=True)
# views without any person pixels still see Gaussians: count them too, so the ratio is over all seeing views
for i, f in enumerate(fr):
    v, key = f["file_path"].split("/")[-2:]
    m = cv2.imread(os.path.join(a.vote_dir, v, key + ".png"), 0)
    if m is None or (m == 128).any(): continue
    w, h = int(f.get("w", D.get("w"))), int(f.get("h", D.get("h")))
    fx, fy, cx, cy = (float(f.get(k, D.get(k))) / a.scale for k in ("fl_x", "fl_y", "cx", "cy"))
    M = np.array(f["transform_matrix"], float); R = M[:3, :3] @ FLIP; C = M[:3, 3]
    W = np.eye(4); W[:3, :3] = R.T; W[:3, 3] = -R.T @ C
    ww, hh = w // a.scale, h // a.scale
    cand = pv > 0  # only Gaussians that some view called a person matter
    if not cand.any(): break
    m = cv2.resize(m, (ww, hh), interpolation=cv2.INTER_NEAREST); keep = T(m == 255)
    col = torch.zeros(N, 3, device=dev, requires_grad=True)
    Km = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
    img, _, _ = rasterization(means, quats, scales, opac, col, T(W)[None], Km, ww, hh, sh_degree=None, packed=False)
    (img[0, ..., 0] * keep).sum().backward()
    seen += ((col.grad[:, 0] >= a.seen_px) & cand).int()
    if i % 2000 == 0: print(f"clean view {i}/{len(fr)}", flush=True)
drop = (pv >= a.min_seen) & (pv.float() >= a.frac * seen.clamp(min=1).float())
dc = drop.cpu().numpy()
np.savez_compressed(a.out_ply + ".votes.npz", seen=seen.cpu().numpy(), person=pv.cpu().numpy())  # to choose another threshold, or a place, without voting again
write_ply(a.out_ply, hd, X[~dc])
st = {"n": N, "dropped": int(dc.sum()), "views_with_people": used, "frac": a.frac, "min_seen": a.min_seen,
      "person_voted_any": int((pv > 0).sum()), "hist_ratio": np.histogram((pv.float() / seen.clamp(min=1).float())[pv > 0].cpu().numpy(),
                                                                           bins=10, range=(0, 1))[0].tolist()}
json.dump(st, open(a.out_ply + ".vote.json", "w"), indent=1); print("VOTE_DONE", st)
