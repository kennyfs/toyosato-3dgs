#!/usr/bin/env python3
"""Fewer Gaussians, the same pictures: keep the SHARE that draws most (score.npy of shrink.py), then let them learn the pictures of the full model.
distill.py PLY CAMS_JSON DIR SHARE [--steps 6000]
Targets are renders of PLY itself from the "score" views (1280 x 960, 90 deg), over a random background colour in both, so opacity is kept too: no photos, masks or exposures.
Judged on the "test" views like shrink.py. Writes PLY_s{SHARE}.ply, DIR/distill_{SHARE}.json, DIR/s{SHARE}_{view}.jpg (left: full, right: reduced; the 4 worst views)."""
import argparse, json, os, re, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from gsplat import rasterization
ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("cams"); ap.add_argument("out"); ap.add_argument("share", type=float); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--lr", type=float, default=1.0, help="factor on all learning rates"); a = ap.parse_args(); dev = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0)
J = f"{a.out}/distill_{a.share:g}.json"
if os.path.exists(J) and json.load(open(J))["steps"] == a.steps: print("already done:", J); raise SystemExit      # written last, so the PLY is complete
f = open(a.ply, "rb"); h = b""
while not h.endswith(b"end_header\n"): h += f.readline()
n = int(h.decode().split("element vertex ")[1].split()[0]); names = [l.split()[-1] for l in h.decode().splitlines() if l.startswith("property")]; A = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names)); col = {k: i for i, k in enumerate(names)}; nr = len([k for k in names if k.startswith("f_rest_")]); W, H = 1280, 960
G = {"p": ["x", "y", "z"], "q": [f"rot_{i}" for i in range(4)], "s": [f"scale_{i}" for i in range(3)], "o": ["opacity"], "c": [f"f_dc_{i}" for i in range(3)], "r": [f"f_rest_{i}" for i in range(nr)]}
T = {k: torch.tensor(A[:, [col[c] for c in v]], device=dev) for k, v in G.items()}; deg = int(round(np.sqrt(nr // 3 + 1))) - 1
score = np.load(a.out + "/score.npy"); assert len(score) == n; keep = np.sort(np.argsort(-score, kind="stable")[:int(n * a.share)]); S = {k: torch.nn.Parameter(v[torch.tensor(keep, device=dev)].clone()) for k, v in T.items()}
K = torch.tensor([[W / 2, 0, W / 2], [0, W / 2, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
def draw(M, D):
    V = torch.tensor(np.linalg.inv(np.array(M)), dtype=torch.float32, device=dev)[None]; sh = torch.cat([D["c"][:, None], D["r"].reshape(len(D["r"]), 3, nr // 3).transpose(1, 2)], 1); r, al, _ = rasterization(D["p"], D["q"], torch.exp(D["s"]), torch.sigmoid(D["o"][:, 0]), sh, V, K, W, H, sh_degree=deg); return r[0], al[0]
g = torch.exp(-(torch.arange(11, device=dev) - 5.) ** 2 / 4.5); g = g / g.sum(); w1, w2 = g.view(1, 1, 11, 1).repeat(3, 1, 1, 1), g.view(1, 1, 1, 11).repeat(3, 1, 1, 1); bl = lambda x: F.conv2d(F.conv2d(x, w1, groups=3), w2, groups=3)
def ssim(x, y): x, y = x.permute(2, 0, 1)[None], y.permute(2, 0, 1)[None]; mx, my = bl(x), bl(y); vx, vy, c = bl(x * x) - mx * mx, bl(y * y) - my * my, bl(x * y) - mx * my; return (((2 * mx * my + 1e-4) * (2 * c + 9e-4)) / ((mx * mx + my * my + 1e-4) * (vx + vy + 9e-4))).mean()
C = json.load(open(a.cams)); allC = np.array(C["score"])[:, :3, 3]
def judge(save):
    R = []
    with torch.no_grad():
        for name, M in C["test"]:
            (r0, a0), (r1, a1) = draw(M, T), draw(M, S); x, y = r0.clamp(0, 1), r1.clamp(0, 1); d = (x - y).abs().amax(-1); R.append((name, float(-10 * torch.log10(((x - y) ** 2).mean() + 1e-9)), float((d > 4 / 255).float().mean()), float((d > 8 / 255).float().mean()), float(((a0 - a1) > .1).float().mean())))
        if save:
            by = dict((q[0], q[1]) for q in C["test"])
            for name, *_ in sorted(R, key=lambda q: q[1])[:4]: Image.fromarray((torch.cat([draw(by[name], T)[0], draw(by[name], S)[0]], 1).clamp(0, 1) * 255).byte().cpu().numpy()).save(f"{a.out}/s{a.share:g}_{name}.jpg", quality=92)
    v = np.array([q[1:] for q in R]); return {"kept": len(keep), "psnr_mean": round(v[:, 0].mean(), 2), "psnr_p5": round(float(np.percentile(v[:, 0], 5)), 2), "gt4": round(v[:, 1].mean(), 4), "gt8": round(v[:, 2].mean(), 4), "gt8_p95": round(float(np.percentile(v[:, 2], 95)), 4), "holes": round(v[:, 3].mean(), 6)}
res = {"before": judge(False)}; print("only removed", res["before"], flush=True)
LR = {"p": 1.6e-4, "q": 5e-4, "s": 2e-3, "o": 1e-2, "c": 1e-3, "r": 1e-4}; opt = torch.optim.Adam([{"params": [S[k]], "lr": v * a.lr, "base": v * a.lr} for k, v in LR.items()], eps=1e-15); t0 = time.time()
for i in range(a.steps):
    M = C["score"][rng.integers(len(C["score"]))]; u = i / a.steps
    for q in opt.param_groups: q["lr"] = q["base"] * min(1, (i + 1) / 100) * .05 ** u
    bg = torch.rand(3, device=dev)
    with torch.no_grad(): r0, a0 = draw(M, T); y = r0 + (1 - a0) * bg
    r1, a1 = draw(M, S); x = r1 + (1 - a1) * bg; loss = .8 * (x - y).abs().mean() + .2 * (1 - ssim(x, y)) + .1 * (a1 - a0).abs().mean(); loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    if (i + 1) % 1000 == 0: print(i + 1, "/", a.steps, "loss %.5f" % float(loss.detach()), round(time.time() - t0), "s", {k: v for k, v in judge(False).items() if k in ("psnr_mean", "psnr_p5", "gt8")} if (i + 1) % 2000 == 0 else "", flush=True)
res["after"] = judge(True); res["steps"] = a.steps; print("RESULT", a.share, res["after"], flush=True); B = A[keep].copy()
for k, v in G.items(): B[:, [col[c] for c in v]] = S[k].detach().cpu().numpy()
assert np.isfinite(B).all()
with open(a.ply[:-4] + f"_s{a.share:g}.ply", "wb") as o: o.write(re.sub(rb"element vertex +\d+", b"element vertex " + str(len(B)).encode(), h)); o.write(B.tobytes())
json.dump(res, open(J, "w"), indent=1)
