"""Visibility lists for the web viewer. From every sample point (lattice.npz) render the model's splats in six directions and take each splat's
summed weight in the picture (pixels at a focal length of 1000 px): level 3 >= 3 px, 2 >= 1 px, 1 >= 0.03 px, 0 = not needed there (hidden). Splats that are
seen from the same places are then put next to each other, in clusters of 64, so that a list per sample point costs 2 bits a cluster.
usage: pvs_build.py TAG DIR [--px 1024]   DIR: TAG_*.sog, TAG.json (parts with centre c), lattice.npz, lattice.json
Writes DIR/pvs_TAG.npz: order_<part> (new position -> old), nlive_<part>, levels (points x clusters, uint8), first_<part>, points; and prints a test at positions between the sample points."""
import argparse, glob, json, os, sys, time
import numpy as np, torch
from gsplat import rasterization
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import sog_io  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("dir"); ap.add_argument("--px", type=int, default=1024); ap.add_argument("--every", type=int, default=1); ap.add_argument("--tests", type=int, default=24); ap.add_argument("--group", type=int, default=64); ap.add_argument("--reuse", type=int, default=0, help="1: only group again, from the planes and signatures of the last run"); a = ap.parse_args()
dev = "cuda"; T = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev); P = a.px; G = a.group; TH = (0.03, 1.0, 3.0); FOC = (1000 / (P / 2)) ** 2
K = torch.tensor([[P / 2, 0, P / 2], [0, P / 2, P / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
F = [np.stack([np.cross(f, u), -np.array(u, float), np.array(f, float)]) for f, u in (((1, 0, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1)), ((0, -1, 0), (0, 0, 1)), ((0, 0, 1), (-1, 0, 0)), ((0, 0, -1), (1, 0, 0)))]
an = np.radians(24); B = np.array([[np.cos(an), np.sin(an), 0], [-np.sin(an), np.cos(an), 0], [0, 0, 1]])      # merged -> building axes
E = json.load(open(f"{a.dir}/{a.tag}.json")); parts = []; X = []
for e in E: n = e["file"][:-4]; x = sog_io.decode(*sog_io.read_raw(f"{a.dir}/{n}.sog")); assert len(x[0]) == e["n"]; parts.append((n, len(x[0]))); X.append([x[0] + np.array(e["c"]), x[1], x[2], x[3], x[4]])
mu, q, s, o, c = (T(np.concatenate([x[i] for x in X])) for i in range(5)); c = c.clamp(0, 1); N = len(mu); print(a.tag, N, "splats", parts, flush=True); del X
L = np.load(f"{a.dir}/lattice.npz")[a.tag][::a.every].astype(int); st = np.array(json.load(open(f"{a.dir}/lattice.json"))[a.tag]); pos = (L[:, :3] * st[L[:, 3], None]) @ B      # merged frame
def view(p, R): V = np.eye(4); V[:3, :3] = R; V[:3, 3] = -R @ p; return T(V)[None]
def render(k, V): return rasterization(mu[k], q[k], s[k], o[k], c[k], V, K, P, P, sh_degree=None, packed=True)[0].clamp(0, 1)
planes = np.zeros((len(L), 3, (N + 7) // 8), np.uint8); sig = torch.zeros(N, 48, device=dev); g = torch.Generator(device=dev).manual_seed(1); t0 = time.time(); peak = torch.zeros(N, device=dev)
if a.reuse: planes = np.load(f"{a.dir}/planes_{a.tag}.npy", mmap_mode="r"); z = torch.load(f"{a.dir}/sig_{a.tag}.pt"); sig, peak = z["sig"].to(dev), z["peak"].to(dev)
sh = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=dev); pad = (-N) % 8
def pack(b): return (torch.nn.functional.pad(b, (0, pad)).view(-1, 8).to(torch.uint8) * sh).sum(1).to(torch.uint8)
for i, p in enumerate([] if a.reuse else pos):
    W = torch.zeros(N, device=dev)
    for R in F:
        col = torch.zeros(N, 1, device=dev, requires_grad=True); img = rasterization(mu, q, s, o, col.expand(N, 3), view(p, R), K, P, P, sh_degree=None, packed=True)[0]
        img[..., 0].sum().backward(); W += col.grad[:, 0]
    W *= FOC; lv = sum((W >= t).float() for t in TH); sig += lv[:, None] * torch.randn(1, 48, device=dev, generator=g); peak = torch.maximum(peak, W)
    planes[i] = torch.stack([pack(W >= t) for t in TH]).cpu().numpy()
    if i % 200 == 0: print(f"[{a.tag} point {i}/{len(L)} {time.time() - t0:.0f} s, seen {int((lv > 0).sum())}, ever {float((peak >= TH[0]).float().mean()):.3f}]", flush=True)
if not a.reuse: np.save(f"{a.dir}/planes_{a.tag}.npy", planes); torch.save(dict(sig=sig.cpu(), peak=peak.cpu()), f"{a.dir}/sig_{a.tag}.pt")
def order_part(f, live):      # balanced splits along the main direction of the signatures, down to groups of G
    idx = torch.nonzero(live)[:, 0]; n = len(idx); node = torch.zeros(n, dtype=torch.long, device=dev); size = -(-n // G)      # in groups
    seg = [(0, size)]
    while max(z - y for y, z in seg) > 1:
        m = len(seg); Y = f[idx]; cnt = torch.zeros(m, device=dev).index_add_(0, node, torch.ones(n, device=dev)); mean = torch.zeros(m, Y.shape[1], device=dev).index_add_(0, node, Y) / cnt[:, None]; Y = Y - mean[node]
        v = torch.randn(m, Y.shape[1], device=dev, generator=g)
        for _ in range(8): v = v / (v.norm(dim=1, keepdim=True) + 1e-9); v = torch.zeros_like(v).index_add_(0, node, Y * (Y * v[node]).sum(1, keepdim=True))
        v = v / (v.norm(dim=1, keepdim=True) + 1e-9); pr = (Y * v[node]).sum(1); r = torch.argsort(pr); r = r[torch.argsort(node[r], stable=True)]; idx = idx[r]; new = []
        for y, z in seg: h = (y + z + 1) // 2; new += [(y, h), (h, z)] if z - y > 1 else [(y, z)]
        seg = new; b = torch.tensor([y * G for y, _ in seg], device=dev); node = torch.bucketize(torch.arange(n, device=dev), b, right=True) - 1
    return idx
out = {"points": L, "step": st}; first = 0; base = 0; order = []
for n, k in parts:
    sl = slice(base, base + k); f = sig[sl]; x = mu[sl]; f = torch.cat([f / (f.std() + 1e-9), 0.4 * (x - x.mean(0)) / (x.std() + 1e-9)], 1); live = peak[sl] >= TH[0]
    a1 = order_part(f, live); a2 = torch.nonzero(~live)[:, 0]; od = torch.cat([a1, a2]); out[f"order_{n}"] = od.cpu().numpy().astype(np.uint32); out[f"nlive_{n}"] = len(a1); order.append((base, od, len(a1))); base += k; print(n, "live", len(a1), "of", k, flush=True)
def unpack(pl): u = np.unpackbits(pl, axis=1)[:, :N]; return u.sum(0).astype(np.uint8)
def clus(lv):      # per-splat levels (GPU) -> per-cluster max, over the live splats of all parts
    r = []
    for b, od, nl in order: v = lv[b + od[:nl]]; v = torch.nn.functional.pad(v, (0, (-nl) % G)); r.append(v.view(-1, G).amax(1))
    return torch.cat(r)
bits = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8); lev = []; ns = [0, 0, 0]; nc = [0, 0, 0]
for i in range(len(L)):
    pl = torch.tensor(planes[i], device=dev); lv = ((pl[:, :, None] >> bits) & 1).view(3, -1)[:, :N].sum(0).to(torch.uint8); cl = clus(lv); lev.append(cl.cpu().numpy())
    for t in range(3): ns[t] += int((lv > t).sum()) / len(L); nc[t] += int((cl > t).sum()) * G / len(L)
lev = np.stack(lev); out["levels"] = lev; np.savez_compressed(f"{a.dir}/pvs_{a.tag}.npz", **out); print(f"mean splats a point needs (>= {TH} px)", [int(x) for x in ns], "in clusters", [int(x) for x in nc], flush=True)
import zlib      # what the lists would weigh: 2 bits a cluster, XOR with the neighbouring point
ix = {tuple(x): i for i, x in enumerate(L.tolist())}; pk = np.packbits(np.stack([lev & 1, lev >> 1], 1).astype(np.uint8), axis=2); dl = pk.copy()
for i, x in enumerate(L.tolist()):
    for d in range(2, -1, -1):
        y = list(x); y[d] -= 1
        if tuple(y) in ix: dl[i] ^= pk[ix[tuple(y)]]; break
print(f"group {G}: lists {len(zlib.compress(dl.tobytes(), 9)) / 1e6:.2f} MB deflated, {pk.nbytes / 1e6:.0f} MB raw", flush=True)
# test: positions between the sample points, near the path; what the viewer would draw against everything
keys = {tuple(x): i for i, x in enumerate(L.tolist())}; rng = np.random.default_rng(5); Lf = L[L[:, 3] == 0]
def active(b):      # b in building axes: the corners of the cell around it
    r = []
    for lv in (0, 1):
        f = np.floor(b / st[lv]).astype(int); r += [keys[t] for d in np.ndindex(2, 2, 2) if (t := tuple(f + d) + (lv,)) in keys]
        if len(r) >= 4: break
    return r or [int(np.argmin(np.linalg.norm(L[:, :3] * st[L[:, 3], None] - b, axis=1)))]
res = []
for i in range(a.tests):
    b = Lf[rng.integers(len(Lf)), :3] * st[0] + rng.uniform(0, 1, 3) * st[0]; p = b @ B; r = active(b); u = torch.tensor(lev[r].max(0), device=dev); row = []
    for t in range(3):
        k = torch.zeros(N, dtype=torch.bool, device=dev); j = 0
        for bb, od, nl in order: m = -(-nl // G); k[bb + od[:nl]] = (u[j:j + m] > t).repeat_interleave(G)[:nl]; j += m
        with torch.no_grad():
            e = []; fr = []
            for R in F[:4]:
                V = view(p, R); x = render(k, V); y = render(slice(None), V); e.append(float(-10 * torch.log10(((x - y) ** 2).mean() + 1e-10))); z = (mu[k] - T(p)) @ T(R).T; fr.append(int(((z[:, 2] > 0.05) & (z[:, 0].abs() < z[:, 2]) & (z[:, 1].abs() < z[:, 2])).sum()))
        row += [int(k.sum()) // 1000, max(fr) // 1000, round(min(e), 1)]
    res.append(row); print("test", b.round(1).tolist(), len(r), "corners;", " | ".join(f">={TH[t]}: {row[3 * t]}k set, {row[3 * t + 1]}k in view, {row[3 * t + 2]} dB" for t in range(3)), flush=True)
print("median", np.median(res, 0).round(1).tolist(), "worst dB", np.min(res, 0)[[2, 5, 8]].tolist()); print(f"[PVS_OK {a.tag} {time.time() - t0:.0f} s]", flush=True)
