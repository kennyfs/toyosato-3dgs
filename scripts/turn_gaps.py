#!/usr/bin/env python3
"""Were photos dropped where the camera turned? turn_gaps.py transforms.json [holdout.json] [--fps 30] [--max 20] [--share 0.1]
Photos are picked every 0.1 m or 8 degrees, so neighbours of one view are about 10 degrees apart, also in fast turns. If the blurred ones were thrown
out, the fast turns (> 35 degrees a second) have wide gaps. Leaving them out makes the model worse (sites/toyosato/details/P-11.md).
Gaps beside a held-out photo are meant to be there and are not counted. Exit 1 when more than SHARE of the fast turning (in degrees) lies in gaps
wider than MAX degrees. File names: CLIP_FRAME.jpg in one folder per view."""
import argparse, collections, json, re, sys
import numpy as np
a = argparse.ArgumentParser(); a.add_argument("file"); a.add_argument("holdout", nargs="?"); a.add_argument("--fps", type=float, default=30)
a.add_argument("--max", type=float, default=20); a.add_argument("--share", type=float, default=.1); a = a.parse_args()
def key(p):
    m = re.search(r"([0-9A-Za-z]+)_(\d{4,})", p.split("/")[-1])
    return (m[1], int(m[2]), p.replace(m[0], "")) if m else sys.exit(f"cannot read clip and frame from {p}")
V, held = collections.defaultdict(dict), collections.defaultdict(set)
for f in json.load(open(a.file))["frames"]: c, n, v = key(f["file_path"]); V[c, v][n] = np.array(f["transform_matrix"])[:3, :3]
for f in json.load(open(a.holdout))["frames"] if a.holdout else []: c, n, _ = key(f["file_path"]); held[c].add(n)
C = collections.defaultdict(lambda: [0., 0., []])
for (clip, _), F in V.items():
    n = sorted(F)
    for i, j in zip(n, n[1:]):
        ang = np.degrees(np.arccos(np.clip((np.trace(F[i].T @ F[j]) - 1) / 2, -1, 1))); s = (j - i) / a.fps
        if s < 3 and ang / s > 35 and not any(i < h < j for h in held[clip]):
            c = C[clip]; c[0] += ang
            if ang > a.max: c[1] += ang; c[2].append((round(ang), i, j))
if not C: sys.exit("no fast turns found: wrong --fps, or all of them were dropped")
for k, (t, w, g) in sorted(C.items()): print(f"{k}: {t / 360:.1f} rounds of fast turning over all views, {100 * w / t:.1f} % in wide gaps" + (f", widest {max(g)[0]} degrees at frames {max(g)[1]}-{max(g)[2]}" if g else ""))
t, w = sum(c[0] for c in C.values()), sum(c[1] for c in C.values()); bad = bool(w > a.share * t)
print(f"all: {100 * w / t:.1f} % in wide gaps:", "HOLD, photos are missing in the turns (dropped because of blur?)" if bad else "ok"); sys.exit(int(bad))
