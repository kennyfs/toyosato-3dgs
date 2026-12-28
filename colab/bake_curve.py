"""On the VM: a model trained on photos in their own exposure (colours in plain sRGB, light above 1 in the view-dependent part) -> the viewer's tone curve (light
linear below A, logarithmic up to XM; cells.js undoes it), without a new training. The curve goes on every splat's colour first; that is exact only where the splats of
a pixel agree, so the colours alone are then fitted to the curve of the original's own renders, from the training cameras and from places beside them.
bake_curve.py PLY TRANSFORMS OUT.ply [--steps 2500] [--xm 2.7] [--check 60] [--save DIR]   prints the error before and after on views that were not fitted."""
import argparse, json, os, time, numpy as np, torch
from PIL import Image
from gsplat import rasterization, spherical_harmonics, fully_fused_projection, isect_tiles, isect_offset_encode, rasterize_to_pixels
ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("tf"); ap.add_argument("out"); ap.add_argument("--steps", type=int, default=2500); ap.add_argument("--xm", type=float, default=2.7); ap.add_argument("--check", type=int, default=60)
ap.add_argument("--save", default=""); ap.add_argument("--size", type=int, default=960); ap.add_argument("--lr", type=float, default=.004); ap.add_argument("--jitter", type=float, default=.6); ap.add_argument("--gain", type=float, default=1., help="scales the light first, so that the brightest fits below XM; the scene's autoexp.unit is divided by it"); ap.add_argument("--floor", type=float, default=.05, help="smaller: dark places count more"); ap.add_argument("--slow", action="store_true", help="two full renders and Adam over all splats"); a = ap.parse_args(); dev = "cuda"; A_, C0, W = .4, .28209479, a.size; rng = np.random.default_rng(0)
k_ = 3.
for _ in range(300): k_ = np.log(1 + k_ * (a.xm - A_)) / (1 - A_)
L = np.log(1 + k_ * (a.xm - A_)); print("curve a %.2f k %.4f xm %.2f" % (A_, k_, a.xm))
dec = lambda v: torch.where(v > .04045, ((v.clamp(min=0) + .055) / 1.055) ** 2.4, v / 12.92)
enc = lambda y: torch.where(y > .0031308, 1.055 * y.clamp(min=1e-9) ** (1 / 2.4) - .055, y * 12.92)
def fw(v): y = dec(v) * a.gain; return enc(torch.where(y > A_, A_ + torch.log(1 + k_ * (y - A_).clamp(min=0)) / k_, y))
def bw(v): y = dec(v.clamp(0, 1)); return torch.where(y > A_, A_ + (torch.exp((y - A_) / (1 - A_) * L) - 1) / k_, y)      # light
f = open(a.ply, "rb"); h = b""
while not h.endswith(b"end_header\n"): h += f.readline()
n = int(h.decode().split("element vertex ")[1].split()[0]); names = [l.split()[-1] for l in h.decode().splitlines() if l.startswith("property")]; T = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names)).copy(); ci = {q: i for i, q in enumerate(names)}
g = lambda *ks: torch.tensor(T[:, [ci[q] for q in ks]], device=dev)
P, Q, S, O = g("x", "y", "z"), g("rot_0", "rot_1", "rot_2", "rot_3"), torch.exp(g("scale_0", "scale_1", "scale_2")), torch.sigmoid(g("opacity")[:, 0]); nr = len([q for q in names if q.startswith("f_rest_")])
rest = [f"f_rest_{i}" for i in range(nr)]; dc = g("f_dc_0", "f_dc_1", "f_dc_2"); R = g(*rest).reshape(n, 3, nr // 3).transpose(1, 2); deg = int(round(np.sqrt(nr // 3 + 1))) - 1; old = torch.cat([dc[:, None], R], 1)
s = .5 + C0 * dc; d = 1e-3; slope = (fw(s + d) - fw(s - d)) / (2 * d); new_dc = ((fw(s) - .5) / C0).requires_grad_(True); new_R = (R * slope[:, None]).requires_grad_(True)
K = torch.tensor([[W / 2, 0, W / 2], [0, W / 2, W / 2], [0, 0, 1.]], device=dev)[None]
def cam(fr, move=0.):
    M = np.array(fr["transform_matrix"]) @ np.diag([1, -1, -1, 1.])
    if move:      # beside the walked path, turned a little
        M = M.copy(); M[:3, 3] += rng.normal(0, move, 3) * [1, 1, .5]; w = rng.normal(0, .25, 3); t = np.linalg.norm(w); u = w / t; X = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]]); M[:3, :3] = M[:3, :3] @ (np.eye(3) + np.sin(t) * X + (1 - np.cos(t)) * X @ X)
    return torch.tensor(np.linalg.inv(M), dtype=torch.float32, device=dev)[None]
draw = lambda C, V: rasterization(P, Q, S, O, C, V, K, W, W, sh_degree=deg)[0][0]
F = json.load(open(a.tf))["frames"]; ck = F[::max(1, len(F) // a.check)][:a.check]; ids = {id(x) for x in ck}; tr = [x for x in F if id(x) not in ids]
def check(tag):
    E, over = [], []
    for i, fr in enumerate(ck):
        for off in (0., a.jitter):
            globals()["rng"] = np.random.default_rng(1000 + i); V = cam(fr, off)
            with torch.no_grad(): p, q = dec(draw(old, V)) * a.gain, bw(draw(torch.cat([new_dc[:, None], new_R], 1), V))
            gain = .18 / float(p.mean(-1).clamp(0, 5).median().clamp(min=2e-3)); u, v = enc((p * gain).clamp(0, 1)), enc((q * gain).clamp(0, 1)); e = (u - v).abs().amax(-1); over.append(float((p.amax(-1) > a.xm).float().mean())); E.append((off, float(e.mean()) * 255, float((e > 8 / 255).float().mean()), float((v - u).mean()) * 255))
            if a.save and i % 6 == 0: os.makedirs(a.save, exist_ok=True); Image.fromarray((torch.cat([u, v], 1) * 255).byte().cpu().numpy()).save(f"{a.save}/{tag}_{i:03d}_{'off' if off else 'on'}.jpg", quality=90)
    E = np.array(E); print("%-6s light above xm %.5f of the pixels" % (tag, np.mean(over)), flush=True)
    for off in (0., a.jitter): x = E[E[:, 0] == off]; print("%-6s %s views: levels of 255 mean abs %.2f, worst view %.2f | share over 8 levels mean %.4f worst %.4f | bias %.2f" % (tag, "path" if not off else "off  ", x[:, 1].mean(), x[:, 1].max(), x[:, 2].mean(), x[:, 2].max(), x[:, 3].mean()), flush=True)
check("mapped"); rng = np.random.default_rng(1); opt = torch.optim.Adam([{"params": [new_dc], "lr": a.lr}, {"params": [new_R], "lr": a.lr / 5}], eps=1e-15); t0 = time.time()
def say(i, loss):      # progress with the time left
    e = time.time() - t0; print("step %d/%d (%d%%) loss %.5f  %d s, %d s left" % (i, a.steps, 100 * i // a.steps, float(loss), e, e / max(i, 1) * (a.steps - i)), flush=True)
class Seen:      # what a camera sees: projected, sorted and binned once for both sets of colours
    def __init__(self, V):
        _, _, self.ids, rad, self.m2, dep, self.con, _ = fully_fused_projection(P, None, Q, S, V, K, W, W, packed=True, opacities=O); ti = (W + 15) // 16
        _, ii, self.flat = isect_tiles(self.m2, rad, dep, 16, ti, ti, packed=True, n_images=1, image_ids=torch.zeros_like(self.ids), gaussian_ids=self.ids); self.off = isect_offset_encode(ii, 1, ti, ti)
        self.dirs = P[self.ids] - torch.inverse(V)[0, :3, 3]; self.op = O[self.ids]
    def draw(self, sh): return rasterize_to_pixels(self.m2, self.con, (spherical_harmonics(deg, self.dirs, sh) + .5).clamp(min=0), self.op, W, W, 16, self.off, self.flat, packed=True)[0][0]
if not a.slow:      # Adam only on the splats in view, each with its own step count
    cur = torch.cat([new_dc.detach()[:, None], new_R.detach()], 1); m1, m2 = torch.zeros_like(cur), torch.zeros_like(cur); cnt = torch.zeros(n, device=dev); rate = torch.full((cur.shape[1], 1), .2, device=dev); rate[0] = 1
for i in range(a.steps):
    lr = a.lr * .05 ** (i / a.steps); V = cam(tr[rng.integers(len(tr))], a.jitter if i % 2 else 0.)
    if a.slow:
        for q, l in zip(opt.param_groups, (lr, lr / 5)): q["lr"] = l
        with torch.no_grad(): t = fw(draw(old, V)).clamp(max=1.)
        p = draw(torch.cat([new_dc[:, None], new_R], 1), V)
    else:
        with torch.no_grad(): v = Seen(V); t = fw(v.draw(old[v.ids])).clamp(max=1.)
        c = cur[v.ids].requires_grad_(True); p = v.draw(c)
    loss = ((p - t).abs() / (t.detach().clamp(min=0) + a.floor)).mean()
    if a.slow: opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    else:
        d_, = torch.autograd.grad(loss, c)
        with torch.no_grad():
            cnt[v.ids] += 1; q = cnt[v.ids][:, None, None]; x = torch.lerp(m1[v.ids], d_, .1); y = torch.lerp(m2[v.ids], d_ * d_, .001); m1[v.ids] = x; m2[v.ids] = y
            cur[v.ids] = c - lr * rate * (x / (1 - .9 ** q)) / ((y / (1 - .999 ** q)).sqrt() + 1e-15)
    if i % 100 == 0: say(i, loss)
if not a.slow:
    with torch.no_grad(): new_dc.copy_(cur[:, 0]); new_R.copy_(cur[:, 1:])
    del cur, m1, m2
check("fitted"); T[:, [ci[q] for q in ("f_dc_0", "f_dc_1", "f_dc_2")]] = new_dc.detach().cpu().numpy(); T[:, [ci[q] for q in rest]] = new_R.detach().transpose(1, 2).reshape(n, nr).cpu().numpy()
open(a.out, "wb").write(h + T.tobytes()); print("BAKED", a.out, n, "splats", round(time.time() - t0), "s")
