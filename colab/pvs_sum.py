"""Second pass of the visibility lists: how many pixels every cluster of pvs_build.py fills together, seen from every sample point (summed weight at a focal length of 1000 px).
A cluster's largest splat (pvs_build.py's levels) says little: the far end of a corridor is made of splats of under 1 px, 64 of which still fill 30 px. For the same number
of splats, choosing by the sum is 7-10 dB better there.
usage: pvs_sum.py TAG DIR [--px 768]    needs DIR/pvs_TAG.npz; writes DIR/sum_TAG.npz: sums (points x clusters, uint8: 60 + 10 log2 pixels; 0: under 0.02)"""
import argparse, json, os, sys, time
import numpy as np, torch
from gsplat import rasterization
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import sog_io  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("dir"); ap.add_argument("--px", type=int, default=768); ap.add_argument("--test", action="store_true"); a = ap.parse_args()
dev, G = "cuda", 64; T = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev); an = np.radians(24); B = np.array([[np.cos(an), np.sin(an), 0], [-np.sin(an), np.cos(an), 0], [0, 0, 1]])      # merged -> building axes, as in pvs_build.py
F = [np.stack([np.cross(f, u), -np.array(u, float), np.array(f, float)]) for f, u in (((1, 0, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1)), ((0, -1, 0), (0, 0, 1)), ((0, 0, 1), (-1, 0, 0)), ((0, 0, -1), (1, 0, 0)))]
z = np.load(f"{a.dir}/pvs_{a.tag}.npz"); X = []; order = []; base = 0
for e in json.load(open(f"{a.dir}/{a.tag}.json")):      # in the lists' order, so that a cluster is 64 splats in a row (-1: padding)
    n = e["file"][:-4]; x = sog_io.decode(*sog_io.read_raw(f"{a.dir}/{n}.sog")); X.append([x[0] + np.array(e["c"]), *x[1:4]]); od = z[f"order_{n}"][: int(z[f"nlive_{n}"])].astype(np.int64) + base; order.append(np.pad(od, (0, -len(od) % G), constant_values=-1)); base += len(x[0])
order = np.concatenate(order); live = order[order >= 0]; mu, q, s, o = (T(np.concatenate([x[i] for x in X])[live]) for i in range(4)); N = len(live); cl = torch.tensor(np.nonzero(order >= 0)[0] // G, device=dev); C = len(order) // G; assert C == z["levels"].shape[1]
L, st = z["points"].astype(int), z["step"]; pos = (L[:, :3] * st[L[:, 3], None]) @ B
def sums(p, P, ch=1):
    K = torch.tensor([[P / 2, 0, P / 2], [0, P / 2, P / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]; W = torch.zeros(N, device=dev)
    for R in F:
        V = np.eye(4); V[:3, :3] = R; V[:3, 3] = -R @ p; col = torch.zeros(N, 1, device=dev, requires_grad=True)
        rasterization(mu, q, s, o, col.expand(N, ch), T(V)[None], K, P, P, sh_degree=None, packed=True)[0][..., 0].sum().backward(); W += col.grad[:, 0]
    return torch.zeros(C, device=dev).index_add_(0, cl, W * (2000 / P) ** 2)
if a.test:
    P = pos[:: max(1, len(pos) // 12)]; ref = [sums(p, 1024, 3) for p in P]
    for px, ch in ((1024, 3), (1024, 1), (768, 1), (512, 1)): torch.cuda.synchronize(); t = time.time(); r = [sums(p, px, ch) for p in P]; torch.cuda.synchronize(); print(px, ch, f"{(time.time() - t) / len(P):.3f} s a point; clusters >= 4 px: {np.mean([float((x >= 4).sum()) for x in r]):.0f}, other choice than 1024: {np.mean([float(((x >= 4) != (y >= 4)).sum()) for x, y in zip(r, ref)]):.0f}", flush=True)
    sys.exit()
out = np.zeros((len(L), C), np.uint8); t0 = time.time()
for i, p in enumerate(pos):
    out[i] = (60 + 10 * torch.log2(sums(p, a.px).clamp(min=1e-3))).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    if i % 200 == 0: print(f"[{a.tag} point {i}/{len(L)} {time.time() - t0:.0f} s]", flush=True)
np.savez_compressed(f"{a.dir}/sum_{a.tag}.npz", sums=out); print("mean splats a point needs, by the sum of a cluster:", {t: int((out >= 60 + 10 * np.log2(t)).sum(1).mean() * G) for t in (2, 4, 8)}, f"[SUM_OK {a.tag} {time.time() - t0:.0f} s]", flush=True)
