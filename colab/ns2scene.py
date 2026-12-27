#!/usr/bin/env python3
"""Write a merge-pipeline scene.json (merge2.py, m2_tune.py) for a part trained by Spirula from nerfstudio transforms.

scene.json frames: image (relative to DATA/images), mask (relative to DATA/MASK_DIR), w, h, K [fx, fy, cx, cy], w2c (OpenCV),
holdout, frame_key, view. Paths in the transforms are relative to DATA; '..' steps keep them valid (DATA/images and
DATA/MASK_DIR are created if missing, so the joined paths resolve).
Usage: ns2scene.py DATA TRAIN.json [--holdout HOLD.json] [--mask_dir masks_train] [--clip CLIP.json]
(--clip: per-frame clip level of the photos, copied into the frames as "clip" for m2_tune --hdr)"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("train"); ap.add_argument("--holdout", default="")
ap.add_argument("--mask_dir", default="masks_train"); ap.add_argument("--clip", default="")
a = ap.parse_args()
for d in ("images", a.mask_dir): os.makedirs(os.path.join(a.data, d), exist_ok=True)
clip = json.load(open(a.clip)) if a.clip else {}
out = []
for src, hold in ((a.train, False), (a.holdout, True)):
    if not src: continue
    J = json.load(open(src))
    for f in J["frames"]:
        g = lambda k, d=None: f.get(k, J.get(k, d))
        M = np.array(f["transform_matrix"], float) @ np.diag([1, -1, -1, 1.0]); W = np.linalg.inv(M)
        fp, mp = f["file_path"], f["mask_path"]; view, key = fp.split("/")[-2], os.path.basename(fp)[:-4]
        if a.mask_dir == "masks_seg" and not hold: mp = "masks_seg/" + mp.split("/", 1)[1]
        e = {"image": os.path.relpath(fp, "images"), "mask": os.path.relpath(mp, a.mask_dir), "w": int(g("w")), "h": int(g("h")),
             "K": [float(g("fl_x")), float(g("fl_y")), float(g("cx")), float(g("cy"))], "w2c": W.tolist(), "holdout": hold, "frame_key": key, "view": view}
        if key in clip: e["clip"] = clip[key]
        out.append(e)
json.dump({"frames": out}, open(os.path.join(a.data, "scene.json"), "w"))
print(f"{a.data}: {sum(not e['holdout'] for e in out)} train, {sum(e['holdout'] for e in out)} holdout frames")
