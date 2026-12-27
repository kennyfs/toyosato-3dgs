"""Apply per-key-frame pose corrections (pose_ba_run.py corr.json) to every camera of nerfstudio-style lists: rotation and shift interpolated linearly in
frame number between the key frames of the same clip (nearest key frame outside their range). Camera: R' = Q R, C' = C + t.
Usage: pose_apply.py CORR.json IN.json OUT.json [IN.json OUT.json ...]"""
import json, sys, numpy as np
from scipy.spatial.transform import Rotation as Ro
K = json.load(open(sys.argv[1])); by = {}
for n, (rv, t, *_) in K.items(): by.setdefault(n[:3], []).append((int(n[4:]), np.r_[rv, t]))
by = {c: (np.array([f for f, _ in sorted(v, key=lambda q: q[0])]), np.array([x for _, x in sorted(v, key=lambda q: q[0])])) for c, v in by.items()}
def corr(key):
    c, f = key[:3], int(key[4:])
    if c not in by: return None
    F, X = by[c]; return np.array([np.interp(f, F, X[:, j]) for j in range(6)])
for i in range(2, len(sys.argv), 2):
    J = json.load(open(sys.argv[i])); miss = 0; big = 0
    for fr in J["frames"]:
        key = fr["file_path"].split("/")[-1][:-4]; x = corr(key)
        if x is None: miss += 1; continue
        M = np.array(fr["transform_matrix"]); Q = Ro.from_rotvec(x[:3]).as_matrix(); M[:3, :3] = Q @ M[:3, :3]; M[:3, 3] = M[:3, 3] + x[3:]; fr["transform_matrix"] = M.tolist(); big += np.linalg.norm(x[3:]) > .05
    json.dump(J, open(sys.argv[i + 1], "w")); print(f"{sys.argv[i]} -> {sys.argv[i + 1]}: {len(J['frames'])} cameras, {miss} without a correction, {big} moved more than 5 cm")
