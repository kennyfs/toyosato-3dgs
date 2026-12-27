"""How many splats does a viewpoint really need? For each model and some camera positions: six 90 degree faces, each splat's
summed weight on the picture (gradient of a constant colour), then renders with only the splats above a threshold, compared with the
full render. usage: pvs_probe.py OUT.json TAG=PLY=TRANSFORMS ... [--n 10] [--px 1024]"""
import argparse, json, os, sys, time
import numpy as np, torch
from gsplat import rasterization
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("models", nargs="+"); ap.add_argument("--n", type=int, default=10); ap.add_argument("--px", type=int, default=1024); a = ap.parse_args()
dev = "cuda"; T = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev); P = a.px
K = torch.tensor([[P / 2, 0, P / 2], [0, P / 2, P / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
def faces():      # world -> camera rotations of a cube, z up
    r = []
    for f, u in (((1, 0, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1)), ((0, -1, 0), (0, 0, 1)), ((0, 0, 1), (-1, 0, 0)), ((0, 0, -1), (1, 0, 0))):
        f, u = np.array(f, float), np.array(u, float); r.append(np.stack([np.cross(f, u), -u, f]))
    return r
F = faces(); out = {}
def psnr(x, y): return float(-10 * torch.log10(((x.clamp(0, 1) - y.clamp(0, 1)) ** 2).mean() + 1e-10))
for m in a.models:
    tag, ply, tf = m.split("="); _, _, X = read_ply(ply); N = len(X); out[tag] = dict(n=N, views=[])
    mu, q, s, o = T(X[:, :3]), torch.nn.functional.normalize(T(X[:, 55:59]), dim=1), torch.exp(T(X[:, 52:55])), torch.sigmoid(T(X[:, 51]))
    c = (T(X[:, 3:6]) * 0.28209479 + 0.5).clamp(0, 1)
    C = np.array([np.array(f["transform_matrix"])[:3, 3] for f in json.load(open(tf))["frames"]]); rng = np.random.default_rng(3)
    sel = [int(rng.integers(len(C)))]
    while len(sel) < a.n: d = np.min(np.linalg.norm(C[:, None] - C[sel][None], axis=2), 1); sel.append(int(d.argmax()))      # spread out
    for j, i in enumerate(sel):
        p = C[i] + (rng.uniform(-0.7, 0.7, 3) if j % 2 else 0); t0 = time.time(); W = torch.zeros(N, device=dev); full = []; Vs = []; per = []
        for R in F:
            V = np.eye(4); V[:3, :3] = R; V[:3, 3] = -R @ p; V = T(V)[None]; Vs.append(V)
            col = torch.zeros(N, 1, device=dev, requires_grad=True)
            img, _, info = rasterization(mu, q, s, o, col.expand(N, 3), V, K, P, P, sh_degree=None, packed=True); img[..., 0].sum().backward()
            per.append(col.grad[:, 0].detach()); W += per[-1]
            with torch.no_grad(): full.append(rasterization(mu, q, s, o, c, V, K, P, P, sh_degree=None, packed=True)[0])
        torch.cuda.synchronize(); dt = time.time() - t0; W *= (1000 / (P / 2)) ** 2; r = dict(pos=p.round(2).tolist(), sec=round(dt, 2), infrustum=[int((((mu - T(p)) @ T(R).T)[:, 2] > 0.05).logical_and((((mu - T(p)) @ T(R).T)[:, :2].abs() < ((mu - T(p)) @ T(R).T)[:, 2:]).all(1)).sum()) for R in F[:4]], th={})
        for th in (0.01, 0.1, 0.3, 1, 3, 10, 30):
            k = W >= th; e = []
            with torch.no_grad():
                for V, g in zip(Vs[:4], full[:4]): e.append(psnr(rasterization(mu[k], q[k], s[k], o[k], c[k], V, K, P, P, sh_degree=None, packed=True)[0], g))
            r["th"][th] = dict(keep=int(k.sum()), face=[int((x * (1000 / (P / 2)) ** 2 >= th).sum()) for x in per[:4]], psnr=[round(x, 1) for x in e])
        out[tag]["views"].append(r); print(tag, j, r["pos"], f"{dt:.1f}s frustum", max(r["infrustum"]), " ".join(f"{th}: {v['keep'] // 1000}k/{max(v['face']) // 1000}k {min(v['psnr'])}" for th, v in r["th"].items()), flush=True)
    json.dump(out, open(a.out, "w")); del mu, q, s, o, c; torch.cuda.empty_cache()
