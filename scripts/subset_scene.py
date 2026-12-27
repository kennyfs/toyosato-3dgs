#!/usr/bin/env python3
"""Cut a training scene (scene.json + points.npy) into an experiment arm: chosen frame ranges for training, a FIXED
set of test frames as holdout (so arms with different training sets are scored on the same views).
Ranges: comma list of SEG or SEG:FROM-TO (source frame numbers, inclusive).
Usage: subset_scene.py SCENE_DIR OUT_DIR --train 014:0-1500,015 --test 014:1501-2700 [--test_views L1C,L1L,...]
       [--test_every 3] [--keep_rest] [--train_views all] [--box x0,y0,x1,y1[,z0,z1] (keep points inside; z unlimited unless given)]
       [--train_list FILE] [--test_list FILE]
--train_list: JSON {SEG: [frame numbers]}; of the clips named in it only the listed frames are trained on (arms that differ
in frame choice). --test_list: JSON {SEG: [frame numbers]} = exactly these test frames (instead of --test and --test_every).
Train frames inside the test ranges are dropped from training (also the ones --test_every skips, so the test views
have no neighbours 1/30 s away), unless --keep_rest is given (smoke runs: sparse frames, every k-th one held out).
"""
import argparse, json, os, shutil
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("scene"); ap.add_argument("out")
ap.add_argument("--train", required=True); ap.add_argument("--test", default="")
ap.add_argument("--train_list", default=""); ap.add_argument("--test_list", default="")
ap.add_argument("--test_views", default="L1C,L1L,L1R,L0L,L0R,L1U,L1D")
ap.add_argument("--test_every", type=int, default=3, help="keep every k-th test frame (by frame order)")
ap.add_argument("--train_views", default="all")
ap.add_argument("--box", default="")
ap.add_argument("--keep_rest", action="store_true", help="frames inside the test ranges that --test_every skips stay in training")
a = ap.parse_args()

def parse(spec):
    r = []
    for t in spec.split(","):
        if ":" in t:
            s, rg = t.split(":"); lo, hi = map(int, rg.split("-")); r.append((s, lo, hi))
        else:
            r.append((t, 0, 10 ** 9))
    return r
def inside(key, rr):
    s, f = key.split("_"); f = int(f)
    return any(s == s0 and lo <= f <= hi for s0, lo, hi in rr)

sc = json.load(open(os.path.join(a.scene, "scene.json")))
assert bool(a.test) != bool(a.test_list), "give --test or --test_list"
TR, TE = parse(a.train), parse(a.test) if a.test else []
if a.test_list:
    test_keys = {f"{s}_{i:06d}" for s, v in json.load(open(a.test_list)).items() for i in v}
    test_keys &= {f["frame_key"] for f in sc["frames"]}
else:
    test_keys = sorted({f["frame_key"] for f in sc["frames"] if inside(f["frame_key"], TE)})
    test_keys = set(test_keys[::a.test_every])
TL = {s: set(v) for s, v in json.load(open(a.train_list)).items()} if a.train_list else {}
def listed(key):
    s, f = key.split("_"); return s not in TL or int(f) in TL[s]
tv = set(a.test_views.split(",")); trv = None if a.train_views == "all" else set(a.train_views.split(","))
out = []
for f in sc["frames"]:
    k = f["frame_key"]
    if k in test_keys:
        if f["view"] in tv:
            g = dict(f); g["holdout"] = True; out.append(g)
    elif inside(k, TR) and listed(k) and (a.keep_rest or not inside(k, TE)) and (trv is None or f["view"] in trv):
        g = dict(f); g["holdout"] = False; out.append(g)
os.makedirs(a.out, exist_ok=True)
sc2 = dict(sc); sc2["frames"] = out
P = np.load(os.path.join(a.scene, "points.npy"))
if a.box:
    b = list(map(float, a.box.split(",")))
    x0, y0, x1, y1 = b[:4]
    keep = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)
    if len(b) == 6: keep &= (P[:, 2] > b[4]) & (P[:, 2] < b[5])                  # one storey of a multi-floor building
    P = P[keep]
np.save(os.path.join(a.out, "points.npy"), P)
json.dump(sc2, open(os.path.join(a.out, "scene.json"), "w"))
ntr = sum(not f["holdout"] for f in out); nte = sum(f["holdout"] for f in out)
print(f"{a.out}: train {ntr} views ({len({f['frame_key'] for f in out if not f['holdout']})} frames), "
      f"test {nte} views ({len(test_keys)} frames), points {len(P)}")
