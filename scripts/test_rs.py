#!/usr/bin/env python3
"""Test of the rolling-shutter option (render_views.py --rs) without pictures.
Usage: test_rs.py CALIB_JSON [FILE.OSV FRAME ...]
1. Synthetic: a shaking camera looks at fixed far directions. The raw pixel of each direction is found by brute force (the
   camera is stepped row by row until the direction falls on the row being read) and compared with ViewRig.rs_maps.
2. With a file: the rotation of the listed frames, and the largest shift it makes in the views."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from toyo.osmo import RollingShutter  # noqa: E402
from toyo.views import ViewRig  # noqa: E402

vr = ViewRig(calib_json=sys.argv[1])


def rotvec(w):
    a = np.linalg.norm(w)
    k = np.asarray(w) / max(a, 1e-12)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def attitude(ms):  # rig(ms) from rig(0): 100 deg/s turn plus a 12 Hz shake
    return rotvec(np.deg2rad([1.0 * np.sin(ms / 13.0), 0.1 * ms, 0.5 * np.sin(ms / 9.0)]))


row_ms, H = 18.3 / 3840, 3840
rows = np.arange(0, H + 16, 16.0)
R = np.array([attitude((v - H / 2) * row_ms) for v in rows])
rng = np.random.default_rng(0)
worst = moved = 0.0
every = np.array([attitude((v - H / 2) * row_ms) for v in range(H)])
for name in vr.defs:
    mx, my = vr.rs_maps(name, rows, R)
    lens = vr.lenses[vr.defs[name][0]]
    ij = rng.integers(0, vr.size, (400, 2))
    ij = ij[vr.valid[name][ij[:, 1], ij[:, 0]]][:60]
    d = np.c_[(ij + 0.5 - vr.c) / vr.f, np.ones(len(ij))] @ vr.R_rv[name].T
    uv = lens.project(np.einsum("rij,nj->rni", every, d) @ lens.R)[0]  # every direction at every row's time
    gap = uv[..., 1] - np.arange(H)[:, None]
    for n in range(len(ij)):
        k = np.where(gap[:-1, n] * gap[1:, n] <= 0)[0]
        if len(k) != 1:
            continue
        k = k[0]
        w = gap[k, n] / (gap[k, n] - gap[k + 1, n])
        true = uv[k, n] * (1 - w) + uv[k + 1, n] * w
        got = np.array([mx[ij[n, 1], ij[n, 0]], my[ij[n, 1], ij[n, 0]]])
        plain = np.array([m[ij[n, 1], ij[n, 0]] for m in vr.maps[name]])
        worst, moved = max(worst, np.abs(true - got).max()), max(moved, np.abs(true - plain).max())
print(f"synthetic: rolling shutter moves pixels by up to {moved:.1f} px, rs_maps is within {worst:.4f} px")
assert moved > 10 and worst < 0.02
still = max(np.abs(a - b).max() for n in vr.defs for a, b in zip(vr.rs_maps(n, rows, np.tile(np.eye(3), (len(rows), 1, 1))), vr.maps[n]))
print(f"no rotation: largest change {still:.6f} px")
assert still < 1e-3

if len(sys.argv) > 2:
    rs = RollingShutter(sys.argv[2])
    print(f"readout {rs.readout_ms:.2f} ms")
    for n in map(int, sys.argv[3:]):
        v, Rn = rs.rows(n)
        d = max(np.hypot(*(a - b for a, b in zip(vr.rs_maps(k, v, Rn), vr.maps[k])))[vr.valid[k]].max() for k in vr.defs)
        print(f"frame {n}: {rs.speed(n):.1f} deg/s, largest shift {d:.1f} raw px")
