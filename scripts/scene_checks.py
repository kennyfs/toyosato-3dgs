#!/usr/bin/env python3
"""Acceptance checks on the camera path of an exported scene (scene.json in metres, z up, e.g. after plan alignment).
The recorder walks at a steady pace and never jumps, so the reconstructed path of each clip must be smooth:

  speed    horizontal speed per 5 s window: above --vmax m/s, or above --rel x the clip median (flat clips only;
           stair clips are slow on the steps and normal in corridors, so a relative limit flags normal walking)
  jump     height change between consecutive registered frames above --dz m and --dzdt m/s (a stretch put on
           another floor; the horizontal speed check misses it)
  gap      no registered frame for more than --gap s (the mapper dropped or split the clip there); raise it to ~4.5
           for frame selections made with sparse bins when stationary (select_frames --dt_still 2)
  flat     clips listed in --flat: p5-p95 height spread above --flat_tol m (corridor tilted or split across floors)
  loop     clips listed in --loops (start and end at the same spot): start-end distance above --loop_tol m

Usage: scene_checks.py SCENE_DIR [--flat 026,027] [--loops 026,027] [--ref L1C] [--fps 30]
Prints one line per problem and a final line CHECKS n (n = number of problems).
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("scene")
ap.add_argument("--ref", default="L1C")
ap.add_argument("--fps", type=float, default=30.0)
ap.add_argument("--flat", default="")
ap.add_argument("--loops", default="")
ap.add_argument("--win", type=float, default=5.0)
ap.add_argument("--vmax", type=float, default=1.4)
ap.add_argument("--rel", type=float, default=1.6)
ap.add_argument("--dz", type=float, default=0.8)
ap.add_argument("--dzdt", type=float, default=0.6)
ap.add_argument("--gap", type=float, default=2.0)
ap.add_argument("--flat_tol", type=float, default=0.3)
ap.add_argument("--loop_tol", type=float, default=1.0)
a = ap.parse_args()
flat, loops = set(filter(None, a.flat.split(","))), set(filter(None, a.loops.split(",")))
sc = json.load(open(a.scene + "/scene.json"))
S = {}
for f in sc["frames"]:
    if f["view"] == a.ref:
        w = np.array(f["w2c"])
        seg, fr = f["frame_key"].rsplit("_", 1)
        S.setdefault(seg, []).append((int(fr), -w[:3, :3].T @ w[:3, 3]))
problems = []


def bad(kind, seg, msg):
    problems.append(kind)
    print(f"  {kind:5s} {seg}: {msg}")


for seg in sorted(S):
    P = sorted(S[seg], key=lambda t: t[0])
    t = np.array([p[0] for p in P]) / a.fps
    X = np.array([p[1] for p in P])
    step = np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1)
    v, lab = [], []
    for w0 in np.arange(t[0], t[-1], a.win):
        i = np.where((t >= w0) & (t < w0 + a.win))[0]
        if len(i) >= 3 and t[i[-1]] > t[i[0]]:
            v.append(step[i[0]:i[-1]].sum() / (t[i[-1]] - t[i[0]]))
            lab.append(w0)
    v = np.array(v)
    med = float(np.median(v[v > 0.3])) if (v > 0.3).any() else 0.0
    z = X[:, 2]
    print(f"{seg}: frames {len(t)}, {t[0]:.0f}-{t[-1]:.0f} s, path {step.sum():.0f} m, speed median {med:.2f} m/s, "
          f"height p5/p50/p95 {np.percentile(z, 5):.2f}/{np.median(z):.2f}/{np.percentile(z, 95):.2f}")
    fast = [(round(lab[k]), round(float(v[k]), 2)) for k in range(len(v))
            if v[k] > a.vmax or (seg in flat and v[k] > a.rel * med)]
    if fast:
        bad("speed", seg, f"{len(fast)}/{len(v)} windows too fast (start s, m/s) {fast}")
    dt, dz = np.diff(t), np.diff(z)
    jumps = [(round(float(t[i]), 1), round(float(dz[i]), 2)) for i in range(len(dz))
             if abs(dz[i]) > a.dz and abs(dz[i]) / max(dt[i], 1e-6) > a.dzdt]
    if jumps:
        bad("jump", seg, f"{len(jumps)} height jumps (t s, dz m) {jumps}")
    gaps = [(round(float(t[i]), 1), round(float(dt[i]), 1)) for i in range(len(dt)) if dt[i] > a.gap]
    if gaps:
        bad("gap", seg, f"{len(gaps)} gaps (t s, length s) {gaps}")
    if seg in flat:
        spread = float(np.percentile(z, 95) - np.percentile(z, 5))
        if spread > a.flat_tol:
            bad("flat", seg, f"height spread p5-p95 {spread:.2f} m")
    if seg in loops:
        d = float(np.linalg.norm(X[0] - X[-1]))
        if d > a.loop_tol:
            bad("loop", seg, f"start-end distance {d:.2f} m")
missing = (flat | loops) - set(S)
for seg in sorted(missing):
    bad("miss", seg, "listed but not in the scene")
print("CHECKS", len(problems))
