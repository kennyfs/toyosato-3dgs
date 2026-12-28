#!/usr/bin/env python3
"""How flat and how thick the walls of a corridor are in several models: looks straight at the wall (parallel projection), and from the opacity along every ray takes the surface's mean depth and spread.
wall_flat.py CONFIG.json NAME=PLY ...   CONFIG {"angle", "u": [from, to, step], "z": [lo, hi], "v": rough wall position, "dir": 1 or -1 (which way one looks), "reach": .7}
Patches (.8 m wide) count where at least one model shows a flat wall. Printed per model, cm: bumps (rms of the surface against its own plane), thickness (spread of the opacity along a ray),
the share of the picture made more than 5 cm in front of the plane and more than 10 cm behind it."""
import json, sys, numpy as np, torch
from gsplat import rasterization
c = json.load(open(sys.argv[1])); an = np.radians(c["angle"]); Ru = np.array([[np.cos(an), np.sin(an), 0], [-np.sin(an), np.cos(an), 0], [0, 0, 1.]]); PX = 100; w, h = 80, int(round((c["z"][1] - c["z"][0]) * PX)); D = c["dir"]; U = np.arange(*c["u"]); zc = sum(c["z"]) / 2; OUT = {}
for spec in sys.argv[2:]:
    name, ply = spec.split("=", 1); f = open(ply, "rb"); H = b""
    while not H.endswith(b"end_header\n"): H += f.readline()
    n = int(H.decode().split("element vertex ")[1].split()[0]); nm = [l.split()[-1] for l in H.decode().splitlines() if l.startswith("property")]; A = np.frombuffer(f.read(n * len(nm) * 4), np.float32).reshape(n, len(nm)); ci = {k: i for i, k in enumerate(nm)}; uvz = A[:, :3].astype(float) @ Ru.T
    big = np.exp(A[:, [ci["scale_0"], ci["scale_1"], ci["scale_2"]]]).max(1); sel = (np.abs(uvz[:, 1] - c["v"]) < 1.2) & (uvz[:, 2] > c["z"][0] - 1) & (uvz[:, 2] < c["z"][1] + 1) & (big < 3); B = A[sel]; uvz = uvz[sel]; g = lambda *k: torch.tensor(B[:, [ci[q] for q in k]], device="cuda")
    P, Q, S, O = g("x", "y", "z"), g("rot_0", "rot_1", "rot_2", "rot_3"), g("scale_0", "scale_1", "scale_2").exp(), g("opacity")[:, 0].sigmoid(); d = torch.tensor((uvz[:, 1] - c["v"]) * D, dtype=torch.float32, device="cuda")      # depth along the look, 0 = rough wall
    X, Z, Y = np.array([D, 0, 0.]), np.array([0, D, 0.]), np.array([0, 0, -1.]); Rwc = np.stack([X, Y, Z]) @ Ru; K = torch.tensor([[PX, 0, w / 2], [0, PX, h / 2], [0, 0, 1.]], dtype=torch.float32, device="cuda")[None]
    def draw(u, keep):
        C = Ru.T @ np.array([u, c["v"] - 3 * D, zc]); V = np.eye(4); V[:3, :3] = Rwc; V[:3, 3] = -Rwc @ C; col = torch.stack([d, d * d, torch.ones_like(d)], 1)[keep]
        with torch.no_grad(): r, a, _ = rasterization(P[keep], Q[keep], S[keep], O[keep], col, torch.tensor(V, dtype=torch.float32, device="cuda")[None], K, w, h, camera_model="ortho", sh_degree=None, near_plane=.01)
        return r[0].cpu().numpy(), a[0, ..., 0].cpu().numpy()
    yy, xx = np.mgrid[:h, :w] / PX; G = np.stack([xx.ravel(), yy.ravel(), np.ones(w * h)], 1); rows = []
    for u in U:
        r, a = draw(u, d.abs() < c.get("reach", .7)); m = r[..., 0] / np.maximum(a, 1e-3); s = np.sqrt(np.maximum(r[..., 1] / np.maximum(a, 1e-3) - m * m, 0)); k = np.linalg.lstsq(G, m.ravel(), rcond=None)[0]; res = m.ravel() - G @ k; pl = float(np.median(m)); fr = draw(u, (d > pl - .7) & (d < pl - .05))[1].mean(); full = draw(u, d < pl + .1)[1].mean(); rows.append((float(np.sqrt((res ** 2).mean())) * 100, float(np.median(s)) * 100, float(fr), 1 - float(full), pl, float(a.mean())))
    OUT[name] = np.array(rows)
ok = (np.min([o[:, 0] for o in OUT.values()], 0) < c.get("flat", 3.5)) & (np.min([o[:, 5] for o in OUT.values()], 0) > .9)      # one model showing a flat wall is enough: leaving out where another one is rough would flatter it; print("plain wall patches", int(ok.sum()), "of", len(U), "at u", U[ok].round(1).tolist())
for n, o in OUT.items(): q = o[ok]; print("%-6s bumps %.2f cm (worst fifth %.2f, over 5 cm on %.0f%% of the patches) | thickness %.2f cm | in front %.1f%% | through to behind %.1f%%" % (n, np.median(q[:, 0]), np.percentile(q[:, 0], 80), 100 * (q[:, 0] > 5).mean(), np.median(q[:, 1]), 100 * q[:, 2].mean(), 100 * q[:, 3].mean()))
if "at" in c and ok.any():
    for u in c["at"]: i = int(np.argmin(np.abs(U - u))); print("  at u %.1f:" % U[i], {n: "bumps %.1f thick %.1f front %.0f%%" % (o[i, 0], o[i, 1], 100 * o[i, 2]) for n, o in OUT.items()})
