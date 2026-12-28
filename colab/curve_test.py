"""On the VM: does a tone curve applied to every splat's colour give the same picture as the curve applied to the rendered picture?
curve_test.py PLY TRANSFORMS N OUT -> prints the error after the viewer's inverse, at several exposures; saves worst views."""
import sys, json, re, os, numpy as np, torch
from PIL import Image
from gsplat import rasterization
dev = "cuda"; ply, tf, N, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; os.makedirs(out, exist_ok=True); a_, xm = .4, float(os.environ.get("XM", 2.7)); k_ = 3.
for _ in range(300): k_ = np.log(1 + k_ * (xm - a_)) / (1 - a_)
L = np.log(1 + k_ * (xm - a_)); C0 = .28209479
dec = lambda v: torch.where(v > .04045, ((v.clamp(min=0) + .055) / 1.055) ** 2.4, v / 12.92); enc = lambda y: torch.where(y > .0031308, 1.055 * y.clamp(min=1e-9) ** (1 / 2.4) - .055, y * 12.92)
def fw(v): y = dec(v); return enc(torch.where(y > a_, a_ + torch.log(1 + k_ * (y - a_).clamp(min=0)) / k_, y))
def bw(v): y = dec(v.clamp(0, 1)); return torch.where(y > a_, a_ + (torch.exp((y - a_) / (1 - a_) * L) - 1) / k_, y)      # light
f = open(ply, "rb"); h = b""
while not h.endswith(b"end_header\n"): h += f.readline()
n = int(h.decode().split("element vertex ")[1].split()[0]); names = [l.split()[-1] for l in h.decode().splitlines() if l.startswith("property")]; A = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names)); col = {q: i for i, q in enumerate(names)}
g = lambda *ks: torch.tensor(A[:, [col[q] for q in ks]], device=dev)
P, Q, S, O = g("x", "y", "z"), g("rot_0", "rot_1", "rot_2", "rot_3"), torch.exp(g("scale_0", "scale_1", "scale_2")), torch.sigmoid(g("opacity")[:, 0]); nr = len([q for q in names if q.startswith("f_rest_")]); dc = g("f_dc_0", "f_dc_1", "f_dc_2"); R = g(*[f"f_rest_{i}" for i in range(nr)]).reshape(n, 3, nr // 3).transpose(1, 2); deg = int(round(np.sqrt(nr // 3 + 1))) - 1
s = .5 + C0 * dc; w = O; print("splats", n, "sh", deg, "| base colour p0.1 1 5 50 95 99 99.9", np.percentile(s.cpu().numpy(), [.1, 1, 5, 50, 95, 99, 99.9]).round(3))
d = 1e-3; slope = (fw(s + d) - fw(s - d)) / (2 * d); dc2 = (fw(s) - .5) / C0; R2 = R * slope[:, None]
F = json.load(open(tf))["frames"]; F = F[::max(1, len(F) // N)][:N]; E = []
for i, fr in enumerate(F):
    M = np.array(fr["transform_matrix"]) @ np.diag([1, -1, -1, 1.]); V = torch.tensor(np.linalg.inv(M), dtype=torch.float32, device=dev)[None]; W = 960; K = torch.tensor([[480., 0, 480], [0, 480., 480], [0, 0, 1]], device=dev)[None]
    with torch.no_grad(): p = rasterization(P, Q, S, O, torch.cat([dc[:, None], R], 1), V, K, W, W, sh_degree=deg)[0][0]; q = rasterization(P, Q, S, O, torch.cat([dc2[:, None], R2], 1), V, K, W, W, sh_degree=deg)[0][0]
    lp, lq = dec(p), bw(q); gain = .18 / float(lp.mean(-1).clamp(0, 5).median().clamp(min=1e-4))      # the camera would expose this view so
    u, v = enc((lp * gain).clamp(0, 1)), enc((lq * gain).clamp(0, 1)); e = (u - v).abs().amax(-1); E.append((float(e.mean()) * 255, float((e > 8 / 255).float().mean()), float((v - u).mean()) * 255, gain, float(lp.max()), i)); fr["im"] = (torch.cat([u, v], 1) * 255).byte().cpu().numpy()
X = np.array(E); print("xm %.1f views %d | after the viewer, levels of 255: mean abs %.2f, p95 of views %.2f | share over 8 levels: mean %.4f p95 %.4f | bias %.2f | light max p50 %.2f p95 %.2f | gain %.2f..%.2f" % (xm, len(X), X[:, 0].mean(), np.percentile(X[:, 0], 95), X[:, 1].mean(), np.percentile(X[:, 1], 95), X[:, 2].mean(), np.median(X[:, 4]), np.percentile(X[:, 4], 95), X[:, 3].min(), X[:, 3].max()))
for j in np.argsort(-X[:, 0])[:4]: Image.fromarray(F[int(X[j, 5])]["im"]).save(f"{out}/w{xm:g}_{j}.jpg", quality=90)
