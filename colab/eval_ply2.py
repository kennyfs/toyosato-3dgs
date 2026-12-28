#!/usr/bin/env python3
"""eval_ply.py plus detail and geometry checks, for capture/route experiments.
Per held-out view: masked PSNR, PSNR after a per-image affine colour fit (psnr_cc), LPIPS (alex, on the colour-fitted
render, masked pixels set to GT), detail ratio = gradient energy of render / GT inside the mask (sigma-0.5 blur first;
1.0 = as sharp as the photo, lower = blurrier), and optionally the share of pixels whose rendered surface lies below a
floor plane and the floor's own opacity (floor_alpha), all on the GPU (reflections modelled as a mirrored scene under a glossy floor look like a see-through floor).
Usage: eval_ply2.py PLY HOLDOUT_JSON DATA_ROOT OUT_JSON [--xform 4x4.json] [--save_dir D] [--save_every 10]
       [--floor_z Z --box x0,y0,x1,y1 --below 0.2]   (scene coordinates of the holdout, z up; box limits the floor test)
"""
import argparse, json, os
import numpy as np, torch
from PIL import Image
from gsplat import rasterization

ap = argparse.ArgumentParser()
ap.add_argument("ply"); ap.add_argument("holdout"); ap.add_argument("root"); ap.add_argument("out")
ap.add_argument("--xform", default=""); ap.add_argument("--save_dir", default="")
ap.add_argument("--save_every", type=int, default=10)
ap.add_argument("--floor_z", type=float, default=None); ap.add_argument("--box", default="")
ap.add_argument("--below", type=float, default=0.2, help="a pixel counts as below the floor if its surface z < floor_z - this")
ap.add_argument("--no_lpips", action="store_true")
ap.add_argument("--light", default="", help="compare models trained on differently converted photos: the render is taken back to light (XM = shoulder "
                "range of its photos' tone curve, or lin = trained in linear light, or srgb = no tone curve), brought to the photo's exposure (one gain a channel) and coded in "
                "sRGB; pixels blown in the photo are left out. The holdout photos must be plain sRGB of light")
ap.add_argument("--tone", action="store_true", help="compare models whose photos were converted differently, whatever the conversion: before scoring, each render's channels "
                "go through the rising curve that fits them best to the photo (medians of 48 equal-count bins), so only structure and local colour count")
a = ap.parse_args()
dev = "cuda"
f = open(a.ply, "rb"); h = b""
while not h.endswith(b"end_header\n"): h += f.readline()
hd = h.decode(); n = int(hd.split("element vertex ")[1].split()[0])
names = [l.split()[-1] for l in hd.splitlines() if l.startswith("property")]
assert all(l.split()[1] == "float" for l in hd.splitlines() if l.startswith("property"))
A = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names))
col = {k: i for i, k in enumerate(names)}
g = lambda *ks: torch.tensor(A[:, [col[k] for k in ks]], device=dev)
means = g("x", "y", "z"); quats = g("rot_0", "rot_1", "rot_2", "rot_3"); scales = torch.exp(g("scale_0", "scale_1", "scale_2"))
opac = torch.sigmoid(g("opacity")[:, 0]); dc = g("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :]
nrest = len([k for k in names if k.startswith("f_rest_")]); K_sh = nrest // 3
rest = g(*[f"f_rest_{i}" for i in range(nrest)]).reshape(n, 3, K_sh).transpose(1, 2)
sh = torch.cat([dc, rest], 1); deg = int(round(np.sqrt(K_sh + 1))) - 1
X = np.eye(4)
if a.xform:
    J = json.load(open(a.xform)); X = np.array(J["T"] if isinstance(J, dict) and "T" in J else J)
Xinv = np.linalg.inv(X)
lp = None
if not a.no_lpips:
    import lpips
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev)
box = [float(t) for t in a.box.split(",")] if a.box else None
keep = means[:, 2] >= (a.floor_z - a.below) if a.floor_z is not None else None

import torch.nn.functional as tF
_g = torch.exp(-torch.arange(-2, 3, dtype=torch.float32) ** 2 / (2 * 0.5 ** 2)); _g = (_g / _g.sum()).to(dev)   # = cv2 sigma 0.5 (5 taps)
_sx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=dev)
def grad_energy(im, m):
    """im HxWx3 in [0,1] (torch, GPU), m HxW bool: mean Sobel gradient energy of the sigma-0.5 blurred grey image
    (same as cv2 GaussianBlur + Sobel with BORDER_REFLECT_101)."""
    gr = ((im * 255) @ torch.tensor([0.299, 0.587, 0.114], device=dev))[None, None]
    gr = tF.conv2d(tF.pad(gr, (2, 2, 0, 0), mode="reflect"), _g.view(1, 1, 1, 5))
    gr = tF.conv2d(tF.pad(gr, (0, 0, 2, 2), mode="reflect"), _g.view(1, 1, 5, 1))
    gp = tF.pad(gr, (1, 1, 1, 1), mode="reflect")
    gx = tF.conv2d(gp, _sx.view(1, 1, 3, 3)); gy = tF.conv2d(gp, _sx.t().contiguous().view(1, 1, 3, 3))
    return float((gx * gx + gy * gy)[0, 0][m].mean())

def to_light(v):
    if a.light == "lin": return v.clamp(min=0)
    if a.light == "srgb": v = v.clamp(min=0); return torch.where(v > .04045, ((v + .055) / 1.055) ** 2.4, v / 12.92)
    xm, a0 = float(a.light), .4; k = 3.0
    for _ in range(300): k = np.log(1 + k * (xm - a0)) / (1 - a0)
    v = v.clamp(0, 1); y = torch.where(v > .04045, ((v + .055) / 1.055) ** 2.4, v / 12.92)
    return torch.where(y > a0, a0 + (torch.exp((y - a0) / (1 - a0) * np.log1p(k * (xm - a0))) - 1) / k, y)
def coded(x): return torch.where(x > .0031308, 1.055 * x.clamp(min=1e-6) ** (1 / 2.4) - .055, x * 12.92).clamp(0, 1)
H = json.load(open(a.holdout)); res = []
if a.save_dir: os.makedirs(a.save_dir, exist_ok=True)
for i, fr in enumerate(H["frames"]):
    c2w0 = np.array(fr["transform_matrix"]) @ np.diag([1, -1, -1, 1.0])   # OpenGL -> OpenCV camera, holdout world
    c2w = X @ c2w0; s = np.cbrt(np.linalg.det(c2w[:3, :3])); c2w[:3, :3] /= s
    w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=dev)[None]
    Km = np.array([[fr["fl_x"], 0, fr["cx"]], [0, fr["fl_y"], fr["cy"]], [0, 0, 1]], np.float32)
    K = torch.tensor(Km, device=dev)[None]
    with torch.no_grad():
        out, _, _ = rasterization(means, quats, scales, opac, sh, w2c, K, fr["w"], fr["h"], sh_degree=deg, render_mode="RGB+ED")
        pr = out[0, ..., :3].clamp(0, 1); dep = out[0, ..., 3] / float(s)   # depth in holdout units
        gt = torch.tensor(np.asarray(Image.open(os.path.join(a.root, fr["file_path"])).convert("RGB")), device=dev).float() / 255
        mk = np.asarray(Image.open(os.path.join(a.root, fr["mask_path"])), np.uint8)
        # segment masks (sky 128-250, Spirula segment_and_ignore): the skybox is not drawn here, so score only the kept pixels
        m = torch.tensor(mk > 250 if ((mk > 127) & (mk < 251)).any() else mk > 127, device=dev)
        if a.light:
            m &= gt.max(-1).values < .98; l = to_light(out[0, ..., :3]); gl = torch.where(gt > .04045, ((gt + .055) / 1.055) ** 2.4, gt / 12.92)
            ok = m[..., None] & (gt > .1) & (gt < .95) & (l > 1e-4); gain = torch.stack([(gl[..., c] / l[..., c].clamp(min=1e-6))[ok[..., c]].median() if int(ok[..., c].sum()) > 500 else torch.tensor(1., device=dev) for c in range(3)]); pr = coded(l * gain)
        if a.tone and int(m.sum()) > 5000:
            raw = out[0, ..., :3].clamp(min=0); pr = torch.empty_like(raw)
            for c in range(3):
                x, y = raw[..., c][m], gt[..., c][m]; o = torch.argsort(x); nb = 48; q = len(o) // nb
                xb = x[o[:q * nb]].view(nb, q).median(1).values.double(); yb = torch.cummax(y[o[:q * nb]].view(nb, q).median(1).values.double(), 0).values
                xb = xb + torch.arange(nb, device=dev) * 1e-7; v = raw[..., c].double(); j = torch.searchsorted(xb, v.contiguous()).clamp(1, nb - 1)
                w = (v - xb[j - 1]) / (xb[j] - xb[j - 1]); pr[..., c] = (yb[j - 1] + w.clamp(-1, 2) * (yb[j] - yb[j - 1])).clamp(0, 1).float()
        if int(m.sum()) < 100: continue                                      # (almost) fully masked view
        mse = ((pr - gt) ** 2)[m].mean()
        P = torch.cat([pr[m], torch.ones(int(m.sum()), 1, device=dev)], 1).double(); G = gt[m].double()
        W = torch.linalg.solve(P.T @ P + 1e-9 * torch.eye(4, device=dev, dtype=P.dtype), P.T @ G)   # affine colour fit (ridge: never singular)
        pcc = pr.clone(); pcc[m] = (P @ W).clamp(0, 1).float()
        mse_cc = ((pcc[m] - gt[m]) ** 2).mean()
        r = {"file": fr["file_path"], "psnr": float(-10 * torch.log10(mse)), "psnr_cc": float(-10 * torch.log10(mse_cc)),
             "detail": grad_energy(pcc, m) / max(grad_energy(gt, m), 1e-6)}
        if lp is not None:
            x = torch.where(m[..., None], pcc, gt)
            t = lambda im: im.permute(2, 0, 1)[None] * 2 - 1
            r["lpips"] = float(lp(t(x), t(gt)))
        if a.floor_z is not None:
            hh, ww = dep.shape
            vv, uu = torch.meshgrid(torch.arange(hh, device=dev) + 0.5, torch.arange(ww, device=dev) + 0.5, indexing="ij")
            rays = torch.stack([(uu - float(Km[0, 2])) / float(Km[0, 0]), (vv - float(Km[1, 2])) / float(Km[1, 1]), torch.ones_like(uu)], -1)
            R0 = torch.tensor(c2w0[:3, :3], dtype=torch.float32, device=dev); t0 = torch.tensor(c2w0[:3, 3], dtype=torch.float32, device=dev)
            pw = (rays * dep[..., None]) @ R0.T + t0
            sel = m & (dep > 0)
            if box: sel &= (pw[..., 0] > box[0]) & (pw[..., 0] < box[2]) & (pw[..., 1] > box[1]) & (pw[..., 1] < box[3])
            down = sel & ((rays @ R0.T)[..., 2] < 0)
            r["below_floor"] = float((pw[..., 2][down] < a.floor_z - a.below).float().mean()) if bool(down.any()) else None
            r["n_down"] = int(down.sum())
            # floor opacity: render only splats above floor - below; on downward pixels whose surface then lies on the
            # floor (|z - floor| < 0.3), the accumulated alpha says how opaque the floor itself is (1 = solid; low =
            # see-through, the rest of the floor's look comes from splats under it, e.g. a mirrored world)
            o2, al2, _ = rasterization(means[keep], quats[keep], scales[keep], opac[keep], sh[keep], w2c, K, fr["w"], fr["h"],
                                       sh_degree=deg, render_mode="RGB+ED")
            pw2 = (rays * (o2[0, ..., 3] / float(s))[..., None]) @ R0.T + t0
            fl = m & ((rays @ R0.T)[..., 2] < 0) & ((pw2[..., 2] - a.floor_z).abs() < 0.3)
            if box: fl &= (pw2[..., 0] > box[0]) & (pw2[..., 0] < box[2]) & (pw2[..., 1] > box[1]) & (pw2[..., 1] < box[3])
            r["floor_alpha"] = float(al2[0, ..., 0][fl].mean()) if int(fl.sum()) > 500 else None
            r["n_floor"] = int(fl.sum())
    res.append(r)
    if a.save_dir and i % a.save_every == 0:
        Image.fromarray((torch.cat([gt, pr], 1) * 255).byte().cpu().numpy()).save(os.path.join(a.save_dir, f"{i:04d}.jpg"), quality=85)
def mean(k):
    v = [r[k] for r in res if r.get(k) is not None]
    return float(np.mean(v)) if v else None
out = {"n": len(res), "n_splats": n, **{k: mean(k) for k in ("psnr", "psnr_cc", "lpips", "detail", "below_floor", "floor_alpha")}, "frames": res}
json.dump(out, open(a.out, "w"), indent=1)
print(a.ply, {k: (round(out[k], 4) if isinstance(out[k], float) else out[k]) for k in ("n", "psnr", "psnr_cc", "lpips", "detail", "below_floor", "floor_alpha", "n_splats")})
