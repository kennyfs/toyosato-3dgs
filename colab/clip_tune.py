#!/usr/bin/env python3
"""Short fine-tune of a finished 3DGS PLY with two losses the Spirula trainer does not have (GPU, gsplat):
  1. One-sided loss on clipped colours. In photos brought to one exposure, a channel that was blown in the original only
     says "at least this bright" (the frame's clip level). Masking such pixels leaves windows, yellow posters and sunlit
     walls without any evidence; training them as a value makes frames of different exposure contradict each other.
     Here a clipped channel costs something only where the render is darker than the clip level.
  2. --slab: a ray that meets a real floor slab (map of floor cells, stairwells left out) must get its colour from this
     side of the slab. Loss = share of the pixel made by Gaussians of the other storey.
No new Gaussians; small learning rates (as m2_tune.py) so the sharp start is kept.
Usage: clip_tune.py START.ply TRANSFORMS.json CLIP.json DATA_DIR OUT_DIR [--steps 24000] [--slab slab.npz]
  CLIP.json: {frame_key: clip level 0..1, encoded} (frame_key = image name without extension) or {VIEW/FRAME: [r, g, b]}; the mask is each frame's
  mask_path (255 keep). Writes OUT_DIR/run.ply and log lines; ends with CLIP_TUNE_DONE.
"""
import argparse, json, math, os, time
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization

ap = argparse.ArgumentParser()
for k in ("ply", "transforms", "clip", "data", "out"): ap.add_argument(k)
ap.add_argument("--steps", type=int, default=24000); ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--lr_means", type=float, default=2e-5); ap.add_argument("--lr_geo", type=float, default=0.2)
ap.add_argument("--lr_col", type=float, default=0.4); ap.add_argument("--lr_opac", type=float, default=2e-2)
ap.add_argument("--slab", default=""); ap.add_argument("--lam_slab", type=float, default=0.05)
ap.add_argument("--one_sided", type=int, default=1, help="0: clipped channels are ordinary targets (for comparison)")
ap.add_argument("--region", default="", help="x,y,z,r: only Gaussians inside this ball change (local repair); all others stay as they are")
ap.add_argument("--prune", type=float, default=0.005); ap.add_argument("--workers", type=int, default=10)
a = ap.parse_args(); dev = os.environ.get("CLIP_DEV", "cuda"); os.makedirs(a.out, exist_ok=True); torch.manual_seed(0)
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)

f = open(a.ply, "rb"); h = b""
while not h.endswith(b"end_header\n"): h += f.readline()
hd = h.decode(); n = int(hd.split("element vertex ")[1].split()[0]); names = [l.split()[-1] for l in hd.splitlines() if l.startswith("property")]
A = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names)).copy(); col = {k: i for i, k in enumerate(names)}
ix = lambda *ks: [col[k] for k in ks]; REST = ix(*[f"f_rest_{i}" for i in range(45)])
I = {"means": ix("x", "y", "z"), "scales": ix("scale_0", "scale_1", "scale_2"), "quats": ix("rot_0", "rot_1", "rot_2", "rot_3"),
     "opacities": ix("opacity"), "sh0": ix("f_dc_0", "f_dc_1", "f_dc_2")}
T = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
par = {k: T(A[:, v]) for k, v in I.items()}; par["opacities"] = par["opacities"][:, 0]; par["sh0"] = par["sh0"][:, None]
par["shN"] = T(A[:, REST]).reshape(-1, 3, 15).transpose(1, 2).contiguous(); par = {k: v.requires_grad_(True) for k, v in par.items()}
LR = {"means": a.lr_means, "scales": a.lr_geo * 5e-3, "quats": a.lr_geo * 1e-3, "opacities": a.lr_opac, "sh0": a.lr_col * 2.5e-3, "shN": a.lr_col * 2.5e-3 / 20}
opt = {k: torch.optim.Adam([par[k]], lr=LR[k], eps=1e-15) for k in par}; log("start Gaussians", n)
REG = None
if a.region: q = T([float(v) for v in a.region.split(",")]); REG = (par["means"].detach() - q[:3]).norm(dim=1) < q[3]; log("region Gaussians", int(REG.sum()))

J = json.load(open(a.transforms)); CL = json.load(open(a.clip)); FR = J["frames"]; flip = np.diag([1, -1, -1, 1.0]); log("views", len(FR))
W2C = [np.linalg.inv(np.array(x["transform_matrix"]) @ flip).astype(np.float32) for x in FR]; KEY = [os.path.basename(x["file_path"])[:-4] for x in FR]
if KEY[0] not in CL: KEY = [x["file_path"].split("/", 1)[1][:-4] for x in FR]      # levels per photo and channel: {VIEW/FRAME: [r, g, b]}
assert all(k in CL for k in KEY), "a frame has no clip level"
CL = {k: torch.tensor(CL[k], device=dev, dtype=torch.float32) for k in set(KEY)}

# floor slabs: (height of the lookup plane, storey camera height, side the other storey lies on, height that divides them)
SL = None
if a.slab:
    Z = np.load(a.slab); SL = [(0.25, 1.69, "below", 0.10, "F2"), (3.50, 4.96, "below", 3.25, "F3"), (0.12, -1.66, "above", 0.12, "F2")]
    lo = torch.tensor(Z["lo"], dtype=torch.float32, device=dev); cs = float(Z["cs"]); GR = {k: torch.tensor(Z[k], device=dev) > 0 for k in ("F2", "F3")}


def slab_px(W, K, w, h):
    """(pixels whose ray meets a floor cell of this storey's slab, far flag per Gaussian), or None for cameras between storeys."""
    if SL is None: return None
    R = W[:3, :3]; c = -R.T @ W[:3, 3]
    s = next((s for s in SL if abs(float(c[2]) - s[1]) < 0.35), None)
    if s is None: return None
    y, x = torch.meshgrid(torch.arange(h, device=dev) + 0.5, torch.arange(w, device=dev) + 0.5, indexing="ij")
    d = torch.stack([(x - K[2]) / K[0], (y - K[3]) / K[1], torch.ones_like(x)], -1) @ R          # camera to world: row vector times R
    t = (s[0] - c[2]) / torch.where(d[..., 2].abs() < 1e-4, torch.full_like(d[..., 2], 1e-4), d[..., 2])
    q = c[:2] + t[..., None] * d[..., :2]; i = torch.floor((q - lo) / cs).long(); G = GR[s[4]]
    ok = (t > 0) & (t < 40) & (i[..., 0] >= 0) & (i[..., 1] >= 0) & (i[..., 0] < G.shape[0]) & (i[..., 1] < G.shape[1])
    i = i.clamp(min=0); px = ok & G[i[..., 0].clamp(max=G.shape[0] - 1), i[..., 1].clamp(max=G.shape[1] - 1)]
    z = par["means"].detach()[:, 2]; return px, ((z < s[3]) if s[2] == "below" else (z > s[3])).float()


class DS(torch.utils.data.Dataset):
    def __len__(self): return a.steps * a.batch
    def __getitem__(self, i):
        j = int(ORDER[i % len(ORDER)]); x = FR[j]
        im = np.asarray(Image.open(os.path.join(a.data, x["file_path"])).convert("RGB")); m = np.asarray(Image.open(os.path.join(a.data, x["mask_path"])).convert("L"))
        return j, torch.from_numpy(im.copy()), torch.from_numpy(m.copy())


ORDER = np.concatenate([np.random.default_rng(s).permutation(len(FR)) for s in range(a.steps * a.batch // len(FR) + 1)])
dl = iter(torch.utils.data.DataLoader(DS(), batch_size=None, shuffle=False, num_workers=a.workers, prefetch_factor=4, persistent_workers=True))
g1 = torch.exp(-(torch.arange(11, device=dev) - 5) ** 2 / (2 * 1.5 ** 2)); g1 = g1 / g1.sum(); WIN = (g1[:, None] * g1[None]).expand(3, 1, 11, 11).contiguous()


def ssim_map(x, y):
    x, y = x[None], y[None]; c = lambda z: F.conv2d(z, WIN, padding=5, groups=3)
    mx, my = c(x), c(y); sxx = c(x * x) - mx ** 2; syy = c(y * y) - my ** 2; sxy = c(x * y) - mx * my
    return ((2 * mx * my + 1e-4) * (2 * sxy + 9e-4) / ((mx ** 2 + my ** 2 + 1e-4) * (sxx + syy + 9e-4)))[0].mean(0)


t0 = time.time(); run = {}
for step in range(1, a.steps + 1):
    fr = step / a.steps
    for q in opt["means"].param_groups: q["lr"] = LR["means"] * 0.01 ** fr
    for q in opt["opacities"].param_groups: q["lr"] = LR["opacities"] * 0.1 ** fr
    for _ in range(a.batch):
        j, im, m = next(dl); x = FR[j]; w, h = x["w"], x["h"]; K = (x["fl_x"], x["fl_y"], x["cx"], x["cy"])
        gt = im.to(dev, non_blocking=True).float() / 255; keep = m.to(dev) > 127; W = torch.tensor(W2C[j], device=dev)
        Km = torch.tensor([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
        op = torch.sigmoid(par["opacities"]); q_ = F.normalize(par["quats"], dim=1); sc = torch.exp(par["scales"])
        pr, al, _ = rasterization(par["means"], q_, sc, op, torch.cat([par["sh0"], par["shN"]], 1), W[None], Km, w, h, sh_degree=3, packed=False)
        pr = pr[0] + (1 - al[0]) * torch.rand(3, device=dev); L = CL[KEY[j]]; clipped = gt >= L - 1.5 / 255
        if a.one_sided: gt = torch.where(clipped, torch.maximum(pr.detach(), torch.minimum(gt, L)), gt)      # no cost above the clip level
        kf = keep.float()[..., None]; nk = kf.sum().clamp(min=1)
        l1 = ((pr - gt).abs() * kf).sum() / (3 * nk); ss = 1 - (ssim_map(pr.permute(2, 0, 1), gt.permute(2, 0, 1)) * kf[..., 0]).sum() / nk
        loss = 0.8 * l1 + 0.2 * ss; S = slab_px(W, K, w, h)
        if S is not None and S[0].any():
            fa, _, _ = rasterization(par["means"].detach(), q_.detach(), sc.detach(), op, S[1][:, None].expand(-1, 3), W[None], Km, w, h, sh_degree=None, packed=False)
            ls = fa[0, ..., 0][S[0]].mean(); loss = loss + a.lam_slab * ls * S[0].float().mean() * 4; run["slab"] = run.get("slab", 0) + float(ls.detach()); run["ns"] = run.get("ns", 0) + 1
        (loss / a.batch).backward()
        run["l1"] = run.get("l1", 0) + float(l1.detach()); run["n"] = run.get("n", 0) + 1; run["clip"] = run.get("clip", 0) + float(clipped[keep].float().mean()) if keep.any() else run.get("clip", 0)
    if REG is not None:
        for p in par.values(): p.grad[~REG] = 0            # Adam with a gradient that is always zero never moves
    for o in opt.values(): o.step(); o.zero_grad(set_to_none=True)
    if step % 500 == 0 or step in (50, a.steps):
        el = time.time() - t0; log(f"step {step}/{a.steps} l1 {run['l1'] / run['n']:.4f} clipped share {run['clip'] / run['n']:.3f} other-storey share {run.get('slab', 0) / max(1, run.get('ns', 0)):.3f} "
                                   f"{step / el:.2f} it/s eta {el / step * (a.steps - step) / 60:.0f} min mem {(torch.cuda.max_memory_allocated() if dev == 'cuda' else 0) / 2 ** 30:.1f} GB"); run = {}
        assert all(torch.isfinite(p).all() for p in par.values()), "non-finite parameter"

with torch.no_grad():
    keep = ((torch.sigmoid(par["opacities"]) > a.prune) | (~REG if REG is not None else False)).cpu().numpy()
    for k, v in I.items(): A[:, v] = {"opacities": par["opacities"][:, None], "sh0": par["sh0"][:, 0], "quats": F.normalize(par["quats"], dim=1)}.get(k, par[k]).detach().cpu().numpy()
    A[:, REST] = par["shN"].transpose(1, 2).reshape(-1, 45).cpu().numpy()
A = A[keep]; hd = hd.replace(hd.split("element vertex ")[1].split("\n")[0], str(len(A)), 1)
with open(os.path.join(a.out, "run.ply.tmp"), "wb") as fo: fo.write(hd.encode()); fo.write(A.tobytes())
os.replace(os.path.join(a.out, "run.ply.tmp"), os.path.join(a.out, "run.ply")); log("CLIP_TUNE_DONE", len(A))
