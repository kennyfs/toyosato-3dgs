#!/usr/bin/env python3
"""Merge 3DGS parts by fine-tuning their union on every part's training views (GPU, gsplat).

Rules that pick Gaussians from evidence (merge2.py carve) cannot tell a floater from a surface seen at a grazing angle,
and each part alone leaves holes that only its own views never showed. Training the union on all views at once fixes
exactly what is wrong in the merged scene: a Gaussian that spoils another part's view gets a gradient from that view.
  - Start: all parts moved into the merged frame, minus the carve rules given in --drop (merge2.py sweep's stats.pt).
  - Loss: 0.8 L1 + 0.2 D-SSIM on mask-kept pixels (masks_seg 255 / masks_train >127), random background so holes
    cannot hide behind a lucky background colour, and alpha -> 0 on sky pixels (masks_seg 192), which the viewer's sky
    sphere draws instead.
  - Holdout views are evaluated as rendered (psnr) and after a fitted colour affine (psnr_cc). (A per-image colour
    affine was left out: with ~84k training images each is seen less than once, so it could not learn.)
  - No densification; Gaussians whose opacity falls below --prune are dropped every --prune_every steps and at the end.
Usage: m2_tune.py CONFIG.json STATS_DIR OUT [--steps 30000] [--drop unseen,sky] [--scale 1]
"""
import argparse, json, os, sys, time, math
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from gs_xform import read_ply, write_ply, transform_gaussians, transform_w2c  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("stats"); ap.add_argument("out")
ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--drop", default="unseen", help="carve rules applied to the start (comma list; '' keeps everything)")
ap.add_argument("--scale", type=int, default=1, help="train at 1/scale resolution")
ap.add_argument("--lr_means", type=float, default=2e-5, help="metres; decays x0.01 over the run")
ap.add_argument("--lr_geo", type=float, default=0.2, help="scale and rotation rates, x 3DGS defaults")
ap.add_argument("--lr_col", type=float, default=0.4, help="colour rates, x 3DGS defaults")
ap.add_argument("--lr_opac", type=float, default=5e-2)
ap.add_argument("--opac_decay", type=float, default=1.0, help="opacity rate falls to this fraction over the run")
ap.add_argument("--batch", type=int, default=1, help="views per optimizer step")
ap.add_argument("--lam_sky", type=float, default=0.1)
ap.add_argument("--sat", type=float, default=0.96, help="interior views: ignore pixels brighter than this in all channels "
                "(blown-out windows say nothing about what is outside; the exterior part shows it); 0 = off")
ap.add_argument("--prune", type=float, default=0.005)
ap.add_argument("--prune_every", type=int, default=3000)
ap.add_argument("--eval_every", type=int, default=10000)
ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--zones", type=int, default=1, help="exterior views ignore pixels that look into the building (see ZONE)")
ap.add_argument("--freeze", type=int, default=0, help="also give exterior views no gradient on interior Gaussians (this also "
                "stops their sky loss from clearing interior parts' floaters just outside the windows, hence off)")
ap.add_argument("--asym", type=int, default=0)
ap.add_argument("--teacher", type=float, default=0.0, help="weight of: in each view, the viewed part's own Gaussians alone "
                "must still render as they did at the start (all pixels, windows included), so the tune removes other parts' "
                "Gaussians instead of thinning a part's own surfaces")
ap.add_argument("--binarize", type=float, default=0.0, help="at the end, Gaussians whose opacity fell below this fraction of "
                "their start opacity are dropped and all others get their start opacity back (no half-faded layers); "
                "writes scene_bin.ply next to scene.ply")
ap.add_argument("--parts", default="", help="merge only these parts (comma list of names; default all): the others are "
                "left out entirely and never carve the kept ones")
ap.add_argument("--densify", type=float, default=0.0, help="grow new Gaussians (gsplat DefaultStrategy: clone/split by view-space "
                "gradient) during this fraction of the run; 0 = off (opacity/colour/geometry tune of the start only)")
ap.add_argument("--grow_grad2d", type=float, default=0.0002)
ap.add_argument("--cap", type=float, default=0.0, help="largest Gaussian axis (m) after every step; 0 = off")
ap.add_argument("--init_ply", default="", help="start from this merged-frame PLY instead of the parts")
ap.add_argument("--hdr", type=int, default=0, help="2: each Gaussian keeps its own part's photo values; per view, the colours of Gaussians "
                "stored in other values are mapped into the view's values before compositing (no SH refit; layers written as stored). "
                "1: parts trained on tone-mapped photos (arm S recipe: linear light x gain, shoulder curve, sRGB): "
                "tune in linear light in common units. Part fields: lin_scale (common units per unit of the part's photos, default 1), "
                "curve [a, xm] (default [0.4, 2.7]). A frame's 'clip' (scene.json) is the photo level from which pixels were blown out: "
                "there only a too-dark render is penalised (the exterior part may show the bright outside). Writes scene_int.ply and "
                "scene_ext.ply, each layer coded with its own parts' curve and scale")
ap.add_argument("--own_box", default="", help="JSON {angle, band, own: {part name: [[u0,u1,v0,v1,z0,z1], ...]}} (building axes, "
                "merged frame): a listed part keeps only Gaussians inside its boxes (+band); exterior parts lose Gaussians deeper than band "
                "inside any listed box. Applied to the start and at every prune (densified strays)")
ap.add_argument("--sky", default="", help="--hdr 2: equirect sky image in the exterior part's photo values (Spirula background.webp, "
                "merged-frame directions); drawn behind the splats of every view instead of a random background")
ap.add_argument("--own_grad", type=int, default=0, help="--hdr 2: a view updates only Gaussians stored in its own photo values "
                "(exterior views cannot change interior Gaussians and back)")
ap.add_argument("--bin_gain", type=float, default=0.0, help="per time bin of this many seconds (every view of the frames in it), a learned "
                "RGB gain on the render, in training only: absorbs light that really changed during the walk (sun behind a cloud), which "
                "the model would otherwise fake with view-dependent fog. Log gains are kept at mean 0 (export = average light), L2 "
                "--lam_bin; written to bin_gain.json")
ap.add_argument("--lam_bin", type=float, default=0.01)
ap.add_argument("--sky_rim", type=int, default=0, help="exterior views: pixels within this many px of the sky mask are used again: "
                "composited over the sky colour next to them (see sky_rim), and alpha -> 0 where they look like that sky. Removes the "
                "light outline that the sky mask's safety margin left around roofs and trees. 0 = they are ignored (BAND)")
ap.add_argument("--lam_rim", type=float, default=0.1)
ap.add_argument("--bin_fps", default="087:25,088:25", help="clip:fps where not 30 (frame_key = CLIP_FRAME)")
a = ap.parse_args()
if a.hdr: a.sat = 0; assert a.teacher == 0, "--teacher is not supported with --hdr"
dev = "cuda"; os.makedirs(a.out, exist_ok=True)
cfg = json.load(open(a.config)); P = cfg["parts"]; K = len(P)
USE = [k for k, p in enumerate(P) if not a.parts or p["name"] in a.parts.split(",")]
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
torch.manual_seed(0)

# ------------------------------------------------------------------------------------------------------------ start
hd = None
if a.init_ply:
    hd, _, A = read_ply(a.init_ply); pid0 = np.zeros(len(A), int); zone0 = np.zeros(len(A), bool)
    if os.path.exists(a.init_ply + ".zone.npy"): zone0 = np.load(a.init_ply + ".zone.npy")
    if os.path.exists(a.init_ply + ".pid.npy"): pid0 = np.load(a.init_ply + ".pid.npy")
else:
    parts = []
    for p in P:
        hd, _, A = read_ply(p["ply"]); parts.append(transform_gaussians(A, p["sim3"]))
    n_k = [len(A) for A in parts]; N = sum(n_k); pid0 = np.concatenate([np.full(n, k) for k, n in enumerate(n_k)])
    A = np.concatenate(parts); del parts
    drop = np.zeros(N, bool)
    # ZONE: glass looks dark from outside and bright from inside, which no set of Gaussians can show. Exterior views would
    # keep dark blobs inside the corridors, so exterior views leave out pixels that look mostly at interior Gaussians
    # (their sky loss still applies everywhere).
    zone0 = np.zeros(N, bool)
    if a.zones:
        S = torch.load(os.path.join(a.stats, "stats.pt")); assert S["n_k"] == n_k
        vis, dvis = S["vis"].numpy(), S["d_vis"].numpy()
        pas_, agr_ = S["pass"].numpy(), S["agree"].numpy()
        ii = [k for k, p in enumerate(P) if not p.get("exterior")]; ee = [k for k, p in enumerate(P) if p.get("exterior")]
        # inside the building: interior cameras saw it and exterior cameras never did (it lies behind their surfaces).
        # (Closer-to-interior-cameras also took the interior parts' clutter just outside the windows, which only the
        # exterior views can clear.)
        if a.zones == 2:  # in the free space interior cameras looked through (corridor air), not merely seen by them
            zone0 = ((pas_[:, ii] >= 2) & (pas_[:, ii] >= 0.5 * (pas_[:, ii] + agr_[:, ii]))).any(1)
        else:
            zone0 = (vis[:, ii].sum(1) >= 2) & ((vis[:, ee].sum(1) == 0) if ee else True)
        log("interior zone", int(zone0.sum()), "of", N); del S, vis, dvis, pas_, agr_
    rules = [r for r in a.drop.split(",") if r]
    if rules:
        S = torch.load(os.path.join(a.stats, "stats.pt")); assert S["n_k"] == n_k
        vis, pas, agr, sky = (S[x].numpy() for x in ("vis", "pass", "agree", "sky"))
        dpas, dagr, dvis = (S[x].numpy() for x in ("d_pass", "d_agree", "d_vis"))
        own = lambda X: X[np.arange(N), pid0]
        own_vis, own_d = own(vis), own(dvis)
        other = np.ones((N, K), bool); other[np.arange(N), pid0] = False
        other[:, [k for k in range(K) if k not in USE]] = False
        # --asym: interior cameras never remove an exterior part's Gaussians (tried: it also kept the exterior part's
        # clutter inside the corridors; merge2.py sweep --sat, which ignores blown-out windows, is the better fix).
        if a.asym:
            ext = np.array([bool(p.get("exterior")) for p in P])
            other &= ~(ext[pid0][:, None] & ~ext[None, :])
        R = {"unseen": lambda: own_vis == 0,
             "sky": lambda: ((sky >= 2) & (sky >= 0.25 * np.maximum(vis, 1))).any(1),
             "through": lambda: (other & (pas >= 2) & (pas >= 0.5 * (pas + agr)) & (dpas < own_d[:, None])).any(1),
             "dup": lambda: (other & (agr >= 2) & (agr >= 0.5 * (pas + agr)) & (dagr < 0.7 * own_d[:, None])).any(1)}
        for r in rules:
            m = R[r](); log("drop", r, int((m & ~drop).sum())); drop |= m
        del S, vis, pas, agr, sky, dpas, dagr, dvis
    if a.own_box:
        OB = json.load(open(a.own_box)); _an = math.radians(OB["angle"]); _bd = OB["band"]
        U_ = np.c_[np.cos(_an) * A[:, 0] + np.sin(_an) * A[:, 1], -np.sin(_an) * A[:, 0] + np.cos(_an) * A[:, 1], A[:, 2]]
        def _inside(boxes, g):
            m = np.zeros(len(U_), bool)
            for b in boxes: m |= (U_[:, 0] > b[0] - g) & (U_[:, 0] < b[1] + g) & (U_[:, 1] > b[2] - g) & (U_[:, 1] < b[3] + g) & (U_[:, 2] > b[4] - g) & (U_[:, 2] < b[5] + g)
            return m
        allb = [b for bs in OB["own"].values() for b in bs]
        for k, p in enumerate(P):
            if p.get("exterior"): m = (pid0 == k) & _inside(allb, -_bd)
            elif p["name"] in OB["own"]: m = (pid0 == k) & ~_inside(OB["own"][p["name"]], _bd)
            else: continue
            log("drop box", p["name"], int((m & ~drop).sum())); drop |= m
        del U_
    drop |= ~np.isin(pid0, USE)
    A = A[~drop]; pid0 = pid0[~drop]; zone0 = zone0[~drop]
log("start Gaussians", len(A))
T = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)
params = torch.nn.ParameterDict({
    "means": T(A[:, 0:3]), "scales": T(A[:, 52:55]), "quats": T(A[:, 55:59]), "opacities": T(A[:, 51]),
    "sh0": T(A[:, 3:6])[:, None], "shN": T(A[:, 6:51]).reshape(-1, 3, 15).transpose(1, 2).contiguous()})
del A
PID = torch.tensor(pid0, device=dev); ZONE = torch.tensor(zone0, device=dev)
# ---------------------------------------------------------------------------------------------- linear light (--hdr)
LS = [float(p.get("lin_scale", 1.0)) for p in P]; CV = []
for p in P:
    a0, xm = p.get("curve", [0.4, 2.7]); kk = 3.0
    for _ in range(200): kk = math.log(1 + kk * (xm - a0)) / (1 - a0)
    CV.append((a0, xm, kk))
def t_fwd(x, a0, xm, kk):  # linear light -> curve value (linear light, <= 1)
    return torch.where(x <= a0, x, a0 + (1 - a0) * torch.log1p(kk * (x.clamp(min=a0) - a0)) / math.log1p(kk * (xm - a0))).clamp(max=1.0)
def t_inv(y, a0, xm, kk):
    return torch.where(y <= a0, y, a0 + (torch.exp((y.clamp(min=a0) - a0) / (1 - a0) * math.log1p(kk * (xm - a0))) - 1) / kk)
def dec(v): return torch.where(v <= 0.04045, v / 12.92, ((v.clamp(min=0) + 0.055) / 1.055) ** 2.4)
def enc(x): x = x.clamp(min=0); return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp(min=1e-6) ** (1 / 2.4) - 0.055)
def tone(img, k):  # rendered linear light (common units) -> part k's photo values
    return enc(t_fwd(img / LS[k], *CV[k]))
C0_, C1_ = 0.28209479177387814, 0.4886025119029199
C2_ = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
C3_ = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658, 1.445305721320277, -0.5900435899266435]
def sh_basis(d):  # (N, 3) unit directions -> (N, 16), the 3DGS / gsplat real SH basis
    x, y, z = d[:, 0], d[:, 1], d[:, 2]; xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    return torch.stack([torch.full_like(x, C0_), -C1_ * y, C1_ * z, -C1_ * x,
                        C2_[0] * xy, C2_[1] * yz, C2_[2] * (2 * zz - xx - yy), C2_[3] * xz, C2_[4] * (xx - yy),
                        C3_[0] * y * (3 * xx - yy), C3_[1] * xy * z, C3_[2] * y * (4 * zz - xx - yy), C3_[3] * z * (2 * zz - 3 * xx - 3 * yy),
                        C3_[4] * x * (4 * zz - xx - yy), C3_[5] * z * (xx - yy), C3_[6] * x * (xx - 3 * yy)], 1)
_n = 64; _i = torch.arange(_n, device=dev, dtype=torch.float32) + 0.5; _ph = torch.acos(1 - 2 * _i / _n); _th = math.pi * (1 + 5 ** 0.5) * _i
DIRS = torch.stack([torch.cos(_th) * torch.sin(_ph), torch.sin(_th) * torch.sin(_ph), torch.cos(_ph)], 1); BAS = sh_basis(DIRS); BPINV = torch.linalg.pinv(BAS)
def recode(sel, fn):
    """Colour of Gaussians `sel` (bool mask) at 64 directions -> fn(colour) -> refitted SH (rasterization adds 0.5)."""
    idx = torch.nonzero(sel)[:, 0]
    with torch.no_grad():
        for c0 in range(0, len(idx), 400000):
            ii = idx[c0:c0 + 400000]; co = torch.cat([params["sh0"][ii], params["shN"][ii]], 1)  # (n, 16, 3)
            col = torch.einsum("dk,nkc->ndc", BAS, co) + 0.5; new = torch.einsum("kd,ndc->nkc", BPINV, fn(col) - 0.5)
            params["sh0"].data[ii] = new[:, :1]; params["shN"].data[ii] = new[:, 1:]
if a.hdr:
    from gsplat import spherical_harmonics
    _t = torch.randn(5, 16, 3, device=dev); _d = F.normalize(torch.randn(5, 3, device=dev), dim=1)
    assert torch.allclose(spherical_harmonics(3, _d, _t), torch.einsum("nk,nkc->nc", sh_basis(_d), _t), atol=1e-4), "SH basis differs from gsplat"
    if not a.init_ply and a.hdr == 1:  # parts' colours are photo values of their own curve and scale: move them to linear light, common units
        for k in USE:
            recode(PID == k, lambda c, k=k: t_inv(dec(c.clamp(0, 1)), *CV[k]) * LS[k]); log("linear light:", P[k]["name"], "x", LS[k])
OPAC0 = params["opacities"].detach().clone()  # start opacities (teacher, binarize)
strategy = None
if a.densify > 0:  # per-Gaussian bookkeeping rides along in params (no optimizer) so clone/split/prune keep it aligned
    from gsplat.strategy import DefaultStrategy
    params["pid"] = torch.nn.Parameter(PID.float(), requires_grad=False)
    params["zone"] = torch.nn.Parameter(ZONE.float(), requires_grad=False)
    params["opac0"] = torch.nn.Parameter(OPAC0.clone(), requires_grad=False)
    strategy = DefaultStrategy(refine_start_iter=200, refine_stop_iter=int(a.densify * a.steps), refine_every=100,
                               reset_every=10 ** 9, grow_grad2d=a.grow_grad2d, prune_opa=a.prune)


def sync():  # globals from the bookkept copies after the strategy changed the set of Gaussians
    global PID, ZONE, OPAC0
    if strategy is not None:
        PID = params["pid"].detach().long(); ZONE = params["zone"].detach() > 0.5; OPAC0 = params["opac0"].detach()
# Fine-tuning rates: geometry and colour move little (the parts are already sharp; larger rates blurred them by 2 dB in
# 5000 steps), opacity moves fast so floaters and the clutter in other parts' space can fade.
LR = {"means": a.lr_means, "scales": a.lr_geo * 5e-3, "quats": a.lr_geo * 1e-3, "opacities": a.lr_opac,
      "sh0": a.lr_col * 2.5e-3, "shN": a.lr_col * 2.5e-3 / 20}
make_opt = lambda: {n: torch.optim.Adam([params[n]], lr=LR[n], eps=1e-15) for n in params if params[n].requires_grad}
opt = make_opt()
if strategy is not None:
    strategy.check_sanity(params, opt); sstate = strategy.initialize_state(scene_scale=1.0)
LAST_INFO = None

# ------------------------------------------------------------------------------------------------------------- data
train, hold = [], []; CLIP = {}; TKEY = []
for k, p in enumerate(P):
    if k not in USE: continue
    md = "masks_seg" if os.path.exists(os.path.join(p["data"], "masks_seg", "_sheet.jpg")) else "masks_train"  # sheet = finished
    for f in json.load(open(os.path.join(p["data"], "scene.json")))["frames"]:
        W = transform_w2c(f["w2c"], p["sim3"])
        e = (k, os.path.join(p["data"], "images", f["image"]), os.path.join(p["data"], md, f["mask"]), W, f["K"], f["w"], f["h"])
        if not f.get("holdout"): TKEY.append((k, f.get("frame_key", "")))
        (hold if f.get("holdout") else train).append(e); CLIP[(len(hold) - 1) if f.get("holdout") else (len(train) - 1), bool(f.get("holdout"))] = float(f.get("clip", 2.0))
    log(p["name"], "mask dir", md)
log("train views", len(train), "holdout", len(hold))
if a.bin_gain > 0:
    FPS = {c: float(v) for c, v in (t.split(":") for t in a.bin_fps.split(",") if t)}
    def _bin(k, key):
        c, _, n = key.partition("_")
        return f"{k}_{c}_{int(int(n) / (FPS.get(c, 30.0) * a.bin_gain)):04d}" if n.isdigit() else f"{k}_{key}"
    BNAME = sorted({_bin(*t) for t in TKEY}); _bi = {b: i for i, b in enumerate(BNAME)}; TBIN = [_bi[_bin(*t)] for t in TKEY]
    lgain = torch.nn.Parameter(torch.zeros(len(BNAME), 3, device=dev)); opt_bin = torch.optim.Adam([lgain], lr=2e-3)
    log("time bins", len(BNAME), "of", a.bin_gain, "s")


class DS(torch.utils.data.Dataset):
    def __len__(self): return 10 ** 9
    def __getitem__(self, i):
        j = np.random.randint(len(train)); k, ip, mp, W, Kp, w, h = train[j]
        im = Image.open(ip).convert("RGB"); m = Image.open(mp).convert("L")
        if a.scale > 1:
            im = im.resize((w // a.scale, h // a.scale), Image.BILINEAR); m = m.resize((w // a.scale, h // a.scale), Image.NEAREST)
        return j, torch.from_numpy(np.asarray(im).copy()), torch.from_numpy(np.asarray(m).copy())


def worker_init(i): np.random.seed(1000 + i + int(time.time()) % 1000)


dl = iter(torch.utils.data.DataLoader(DS(), batch_size=None, num_workers=a.workers, worker_init_fn=worker_init,
                                      prefetch_factor=4, persistent_workers=True))


def gauss_win(s=11, sig=1.5):
    g = torch.exp(-(torch.arange(s, device=dev) - s // 2) ** 2 / (2 * sig ** 2)); g = g / g.sum()
    return (g[:, None] * g[None]).expand(3, 1, s, s).contiguous()


WIN = gauss_win()


def ssim_map(x, y):  # x, y: (3, H, W)
    x, y = x[None], y[None]; c = lambda z: F.conv2d(z, WIN, padding=5, groups=3)
    mx, my = c(x), c(y); sxx = c(x * x) - mx ** 2; syy = c(y * y) - my ** 2; sxy = c(x * y) - mx * my
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mx * my + C1) * (2 * sxy + C2) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2)))[0].mean(0)


def render(W, Kp, w, h, bg=None, scale=1, sel=None, frozen=None):
    fx, fy, cx, cy = (v / scale for v in Kp)
    Km = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
    g = {n: (v if sel is None else v[sel]) for n, v in params.items()}
    if frozen is not None:  # these Gaussians are drawn but get no gradient from this view
        g = {n: torch.where(frozen.view(-1, *[1] * (v.dim() - 1)), v.detach(), v) for n, v in g.items()}
    global LAST_INFO
    img, al, info = rasterization(g["means"], F.normalize(g["quats"], dim=1), torch.exp(g["scales"]), torch.sigmoid(g["opacities"]),
                                  torch.cat([g["sh0"], g["shN"]], 1), torch.tensor(W, dtype=torch.float32, device=dev)[None],
                                  Km, w // scale, h // scale, sh_degree=3, packed=False)
    if sel is None and frozen is None: LAST_INFO = info
    img, al = img[0], al[0]
    if bg is not None: img = img + (1 - al) * bg
    return img, al[..., 0]


# --hdr 2: photo values of part s -> photo values of part v (via linear light, common units); parts with the same curve and
# scale share their values (SIG), so only colours of Gaussians from the other group are mapped.
SIG = [(CV[k], LS[k]) for k in range(K)]; SIGID = torch.tensor([SIG.index(SIG[k]) for k in range(K)], device=dev)
def map_val(c, s, v):
    return enc(t_fwd(t_inv(dec(c.clamp(0, 1)), *CV[s]) * LS[s] / LS[v], *CV[v]))
def render2(W, Kp, w, h, kv, scale=1, sel=None, frozen=None):
    """--hdr 2: colours per Gaussian for this camera from the stored SH, mapped into view part kv's photo values, then composited."""
    fx, fy, cx, cy = (v / scale for v in Kp)
    Km = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
    g = {n: (params[n] if sel is None else params[n][sel]) for n in ("means", "quats", "scales", "opacities", "sh0", "shN")}
    if frozen is not None:
        fz = frozen if sel is None else frozen[sel]
        g = {n: torch.where(fz.view(-1, *[1] * (v.dim() - 1)), v.detach(), v) for n, v in g.items()}
    pidg = PID if sel is None else PID[sel]
    Wt = torch.tensor(W, dtype=torch.float32, device=dev); cam = -Wt[:3, :3].T @ Wt[:3, 3]
    col = (spherical_harmonics(3, F.normalize(g["means"] - cam, dim=1), torch.cat([g["sh0"], g["shN"]], 1)) + 0.5).clamp(min=0)
    for s_ in range(K):
        if SIGID[s_] == SIGID[kv]: continue
        m = (pidg == s_)
        if m.any(): col = torch.where(m[:, None], map_val(col, s_, kv), col)
    global LAST_INFO
    img, al, info = rasterization(g["means"], F.normalize(g["quats"], dim=1), torch.exp(g["scales"]), torch.sigmoid(g["opacities"]),
                                  col, Wt[None], Km, w // scale, h // scale, sh_degree=None, packed=False)
    if sel is None: LAST_INFO = info
    return img[0], al[0][..., 0]
SKY = None; KE = next((k for k, p in enumerate(P) if p.get("exterior")), None)
if a.hdr == 2 and a.sky:
    SKY = torch.tensor(np.asarray(Image.open(a.sky).convert("RGB"), np.float32) / 255, device=dev).permute(2, 0, 1)[None]  # (1, 3, H, W)
def sky_bg(W, Kp, w, h, kv, scale=1):
    """Sky behind the splats: Spirula's equirect convention for merged-frame directions d (lat = asin(d.y), lon = atan2(d.x, d.z),
    u = lon / 2pi + 0.5, v = 0.5 - lat / pi from the top), in the exterior part's values, mapped into view part kv's."""
    fx, fy, cx, cy = (v / scale for v in Kp); ww, hh = w // scale, h // scale
    Wt = torch.tensor(W, dtype=torch.float32, device=dev)
    ys, xs = torch.meshgrid(torch.arange(hh, device=dev) + 0.5, torch.arange(ww, device=dev) + 0.5, indexing="ij")
    d = torch.stack([(xs - cx) / fx, (ys - cy) / fy, torch.ones_like(xs)], -1) @ Wt[:3, :3]   # rows: R^T d_cam
    d = F.normalize(d, dim=-1)
    u = torch.atan2(d[..., 0], d[..., 2]) / (2 * math.pi) + 0.5; v = 0.5 - torch.asin(d[..., 1].clamp(-1, 1)) / math.pi
    bg = F.grid_sample(SKY, torch.stack([2 * u - 1, 2 * v - 1], -1)[None], mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0)
    return bg if SIGID[KE] == SIGID[kv] else map_val(bg, KE, kv)
def own_keep():
    """--own_box at a prune: same rule as at the start, on the current Gaussians."""
    if not a.own_box: return None
    OB = json.load(open(a.own_box)); an = math.radians(OB["angle"]); bd = OB["band"]; X_ = params["means"].detach()
    U = torch.stack([math.cos(an) * X_[:, 0] + math.sin(an) * X_[:, 1], -math.sin(an) * X_[:, 0] + math.cos(an) * X_[:, 1], X_[:, 2]], 1)
    def inside(boxes, g_):
        m = torch.zeros(len(U), dtype=torch.bool, device=dev)
        for b in boxes: m |= (U[:, 0] > b[0] - g_) & (U[:, 0] < b[1] + g_) & (U[:, 1] > b[2] - g_) & (U[:, 1] < b[3] + g_) & (U[:, 2] > b[4] - g_) & (U[:, 2] < b[5] + g_)
        return m
    allb = [b for bs in OB["own"].values() for b in bs]; keep = torch.ones(len(U), dtype=torch.bool, device=dev)
    for k, p in enumerate(P):
        if p.get("exterior"): keep &= ~((PID == k) & inside(allb, -bd))
        elif p["name"] in OB["own"]: keep &= ~((PID == k) & ~inside(OB["own"][p["name"]], bd))
    return keep


BAND = 16  # masks_seg leaves a 12 px "keep" band of real sky along roof lines (sky_masks --erode 12): no evidence either way


def split_mask(m, gt=None, interior=False):
    """keep (photometric loss), sky (alpha -> 0), from a masks_seg / masks_train image tensor (uint8, H x W)."""
    sky = (m > 127) & (m <= 250)
    keep = m > 250 if sky.any() else m > 127
    if sky.any():
        near = F.max_pool2d(sky[None, None].float(), 2 * BAND + 1, 1, BAND)[0, 0] > 0
        keep = keep & ~near
    if interior and a.sat > 0 and gt is not None:
        blown = F.max_pool2d((gt.min(-1).values > a.sat)[None, None].float(), 11, 1, 5)[0, 0] > 0
        keep = keep & ~blown
    return keep, sky


def sky_rim(gt, m, R):
    """(rim, colour, weight) for an exterior photo: rim = kept pixels within R px of the sky mask, colour = that photo's sky
    colour carried into them (nearest sky wins), weight = how surely such a pixel is sky. The sky mask stops 12 px or more short
    of roofs and leaves, so most of the rim is sky; walls here are cream (B < R, G <= R), sky is neutral or blue, and blown
    clouds are greenish white (G > R). Same rule as the numpy preview it was tuned with on the photos."""
    sky = (m > 127) & (m <= 250); h, w = m.shape
    if not sky.any(): return None
    W = 2 * R + 1   # windows are applied per axis: the same result, much cheaper
    rim = (F.max_pool2d(F.max_pool2d(sky[None, None].float(), (W, 1), 1, (R, 0)), (1, W), 1, (0, R))[0, 0] > 0) & (m > 250)
    box = lambda x, k: F.avg_pool2d(F.avg_pool2d(x, (k, 1), 1, (k // 2, 0)), (1, k), 1, (0, k // 2))
    f = F.avg_pool2d(sky[None, None].float(), 4, ceil_mode=True); q = F.avg_pool2d((gt * sky[..., None]).permute(2, 0, 1)[None], 4, ceil_mode=True)
    num, den = torch.zeros_like(q), torch.full_like(f, 1e-6)
    for k, wt in ((9, 1.0), (33, 1e-2), (97, 1e-4)):
        num += wt * box(q, k); den += wt * box(f, k)
    c = F.interpolate(num / den, size=(h, w), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    d = (gt - c).abs().amax(-1); br = gt[..., 2] - gt[..., 0]; gr = gt[..., 1] - gt[..., 0]; cbr = c[..., 2] - c[..., 0]
    wgt = torch.exp(-(d / 0.10) ** 2) * (br > torch.clamp(cbr - 0.05, max=0.02))
    blown = (gt.amin(-1) > 0.78) & (gr > 0.012) & (br > -0.07)
    return rim, c, torch.maximum(wgt, blown.float()) * (gr > -0.012) * rim


def evaluate(tag, alone=False):
    """Holdout PSNR per part on kept pixels; sky_alpha = mean alpha over sky pixels (splats in the sky are floaters)."""
    res = {}
    for k, p in enumerate(P):
        if k not in USE: continue
        hs = [e for e in hold if e[0] == k][::4]; ps, pc, sa = [], [], []
        for _, ip, mp, W, Kp, w, h in hs:
            gt = T(np.asarray(Image.open(ip).convert("RGB"), np.float32) / 255)
            valid, sky = split_mask(torch.tensor(np.asarray(Image.open(mp).convert("L")), device=dev), gt, not P[k].get("exterior"))
            with torch.no_grad():
                if a.hdr == 2:
                    pr, al = render2(W, Kp, w, h, k, sel=(PID == k) if alone else None)
                    if SKY is not None: pr = pr + (1 - al[..., None]) * sky_bg(W, Kp, w, h, k)
                    pr = pr.clamp(0, 1)
                else:
                    pr, al = render(W, Kp, w, h, sel=(PID == k) if alone else None); pr = (tone(pr, k) if a.hdr else pr).clamp(0, 1)
            ps.append(float(-10 * torch.log10(((pr - gt) ** 2)[valid].mean())))
            X = torch.cat([pr[valid], torch.ones_like(pr[valid][:, :1])], 1); Wc = torch.linalg.lstsq(X, gt[valid]).solution
            pc.append(float(-10 * torch.log10(((torch.clamp(X @ Wc, 0, 1) - gt[valid]) ** 2).mean())))
            if sky.sum() > 1000: sa.append(float(al[sky].mean()))
        res[p["name"]] = {"n": len(ps), "psnr": round(float(np.mean(ps)), 3), "psnr_cc": round(float(np.mean(pc)), 3)}
        if sa: res[p["name"]]["sky_alpha"] = round(float(np.mean(sa)), 4)
    log("EVAL", tag, json.dumps(res))
    return res


def prune(th):
    global opt
    keep = torch.sigmoid(params["opacities"]).detach() > th
    ok = own_keep()
    if ok is not None: log("box rule removes", int((keep & ~ok).sum())); keep &= ok
    if keep.all(): return
    global PID
    for n in list(params.keys()):
        params[n] = torch.nn.Parameter(params[n].detach()[keep], requires_grad=params[n].requires_grad)
    global ZONE, OPAC0
    PID = PID[keep]; ZONE = ZONE[keep]; OPAC0 = OPAC0[keep]
    st = {n: opt[n].state_dict() for n in opt}; opt = make_opt()
    for n in opt:  # carry Adam moments over for the kept Gaussians
        s = st[n]["state"].get(0)
        if s is not None:
            s = {kk: (v[keep] if torch.is_tensor(v) and v.dim() > 0 else v) for kk, v in s.items()}
            st[n]["state"][0] = s; opt[n].load_state_dict(st[n])
    log("pruned to", int(keep.sum()))


# per-part colour affine used only in training (exposure differs between captures); f1d (the reference frame) stays fixed
col = torch.nn.Parameter(torch.zeros(K, 3, 4, device=dev)); opt_col = torch.optim.Adam([col], lr=5e-4)
EYE = torch.eye(3, 4, device=dev)
def save(name):
    """Write the current Gaussians as a PLY (merged frame); also used as a checkpoint to restart from (--init_ply)."""
    with torch.no_grad():
        q = F.normalize(params["quats"], dim=1)
        X = torch.cat([params["means"], params["sh0"][:, 0], params["shN"].transpose(1, 2).reshape(-1, 45), params["opacities"][:, None],
                       params["scales"], q], 1).cpu().numpy()
    write_ply(os.path.join(a.out, name + ".tmp"), hd, X); os.replace(os.path.join(a.out, name + ".tmp"), os.path.join(a.out, name))
    np.save(os.path.join(a.out, name + ".zone.npy"), ZONE.cpu().numpy()); np.save(os.path.join(a.out, name + ".pid.npy"), PID.cpu().numpy())
    return X
def save_layers():
    """--hdr: interior layer (non-exterior parts) and exterior layer, each coded in the photo values of its own parts' curve and scale."""
    keep_sh = (params["sh0"].data.clone(), params["shN"].data.clone())
    for lay, ext in (("int", False), ("ext", True)):
        ks = [k for k in USE if bool(P[k].get("exterior")) == ext]
        if not ks: continue
        k0 = ks[0]; sel = torch.isin(PID, torch.tensor(ks, device=dev))
        if a.hdr == 1: recode(sel, lambda c, k0=k0: tone(c, k0))   # --hdr 2: already stored in the layer's values
        with torch.no_grad():
            q = F.normalize(params["quats"][sel], dim=1)
            X = torch.cat([params["means"][sel], params["sh0"][sel][:, 0], params["shN"][sel].transpose(1, 2).reshape(-1, 45), params["opacities"][sel][:, None],
                           params["scales"][sel], q], 1).cpu().numpy()
        write_ply(os.path.join(a.out, f"scene_{lay}.ply"), hd, X); log(f"layer {lay}: {len(X)} Gaussians, coded like {P[k0]['name']} (x{LS[k0]})")
        params["sh0"].data, params["shN"].data = keep_sh[0].clone(), keep_sh[1].clone()


hist = {"alone": evaluate("alone", alone=True)} if not a.init_ply else {}
hist["start"] = evaluate("start")
if a.steps == 0:  # evaluate a start only (and keep it as start.ply, e.g. for m2_decomp / m2_cmp)
    save("start.ply")
    json.dump(hist, open(os.path.join(a.out, "tune_eval.json"), "w"), indent=1); sys.exit(0)
t0 = time.time(); run = {"l1": 0.0, "sky": 0.0, "n": 0}
for step in range(1, a.steps + 1):
    fr = step / a.steps
    for g in opt["means"].param_groups: g["lr"] = a.lr_means * 0.01 ** fr
    for g in opt["opacities"].param_groups: g["lr"] = a.lr_opac * a.opac_decay ** fr
    infos = []
    for _b in range(a.batch):  # views per optimizer step (single-view Adam steps random-walk the opacities)
        j, im, m = next(dl)
        k, ip, mp, W, Kp, w, h = train[j]
        gt = im.to(dev, non_blocking=True).float() / 255; m = m.to(dev)
        keep, skym = split_mask(m, gt, not P[k].get("exterior"))
        bg = torch.rand(3, device=dev); RIM = None
        if a.sky_rim > 0 and P[k].get("exterior") and not a.hdr:
            with torch.no_grad(): RIM = sky_rim(gt, m, a.sky_rim)
            if RIM is not None:   # behind the splats: the photo itself on sky pixels, its sky colour in the rim, random elsewhere
                keep = keep | RIM[0]
                bg = torch.where(skym[..., None], gt, torch.where(RIM[0][..., None], RIM[1], bg.expand_as(gt)))
        ext = bool(P[k].get("exterior")) and bool(ZONE.any())
        if a.hdr == 2:
            fz = (SIGID[PID] != SIGID[k]) if a.own_grad else (ZONE if ext and a.freeze else None)
            pr, al = render2(W, Kp, w, h, k, scale=a.scale, frozen=fz)
            pr = pr + (1 - al[..., None]) * (sky_bg(W, Kp, w, h, k, a.scale) if SKY is not None else bg)
        else:
            pr, al = render(W, Kp, w, h, bg=None if a.hdr else bg, scale=a.scale, frozen=ZONE if ext and a.freeze else None)
            if a.hdr: pr = tone(pr, k) + (1 - al[..., None]) * bg
        if strategy is not None:
            strategy.step_pre_backward(params, opt, sstate, step, LAST_INFO); infos.append(LAST_INFO)
        if ext:  # leave out pixels that look into the building
            with torch.no_grad():
                fx, fy, cx, cy = (v / a.scale for v in Kp)
                Km = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
                zc = torch.zeros(len(ZONE), 3, device=dev); zc[:, 0] = ZONE.float()
                zi, _, _ = rasterization(params["means"], F.normalize(params["quats"], dim=1), torch.exp(params["scales"]),
                                         torch.sigmoid(params["opacities"]), zc, torch.tensor(W, dtype=torch.float32, device=dev)[None],
                                         Km, w // a.scale, h // a.scale)
                keep = keep & (zi[0, ..., 0] < 0.5 * al.detach().clamp(min=1e-3))
                run["ext_px"] = run.get("ext_px", 0.0) + float((zi[0, ..., 0] >= 0.5 * al.detach().clamp(min=1e-3)).float().mean())
        if a.teacher > 0:  # the viewed part alone, now vs at the start
            own = PID == k; mt = torch.ones_like(keep)
            if ext: mt = zi[0, ..., 0] < 0.5 * al.detach().clamp(min=1e-3)
            po, ao = render(W, Kp, w, h, scale=a.scale, sel=own)
            with torch.no_grad():
                o_now = params["opacities"].data[own].clone(); params["opacities"].data[own] = OPAC0[own]
                pt, at = render(W, Kp, w, h, scale=a.scale, sel=own); params["opacities"].data[own] = o_now
            lt = ((po - pt).abs().mean(-1) + (ao - at).abs())[mt].mean()
            run["teach"] = run.get("teach", 0.0) + float(lt)
        if k > 0 and not a.hdr:  # (exposure is known with --hdr: no free colour correction that the export would not carry)
            M = EYE + col[k]; pr = pr @ M[:, :3].T + M[:, 3]
        if a.hdr and CLIP[j, False] < 1.5:  # blown-out photo pixels only say "at least this bright"
            satp = (gt.min(-1).values >= CLIP[j, False] - 1.5 / 255)[..., None]; pr = torch.where(satp & (pr > gt), gt + (pr - gt) * 0, pr)
        if a.bin_gain > 0:
            lg = lgain[TBIN[j]]; pr = pr * torch.exp(lg)
        kf = keep.float()[..., None]; nk = kf.sum().clamp(min=1)
        l1 = ((pr - gt).abs() * kf).sum() / (3 * nk)
        ss = 1 - (ssim_map(pr.permute(2, 0, 1), gt.permute(2, 0, 1)) * kf[..., 0]).sum() / nk
        loss = 0.8 * l1 + 0.2 * ss
        if a.teacher > 0: loss = loss + a.teacher * lt
        if a.bin_gain > 0: loss = loss + a.lam_bin * (lg ** 2).sum()
        if skym.any():
            ls = al[skym].mean(); loss = loss + a.lam_sky * ls; run["sky"] += float(ls)
        if RIM is not None:
            lr_ = (al * RIM[2]).sum() / RIM[2].sum().clamp(min=1); loss = loss + a.lam_rim * lr_; run["rim"] = run.get("rim", 0.0) + float(lr_)
        (loss / a.batch).backward()
        if a.hdr == 2 and a.own_grad and strategy is not None and infos and infos[-1]["means2d"].grad is not None:
            infos[-1]["means2d"].grad[:, fz] = 0   # frozen Gaussians must not be split or cloned by other parts' views either
        run["l1"] += float(l1); run["n"] += 1
    for o in list(opt.values()) + [opt_col] + ([opt_bin] if a.bin_gain > 0 else []): o.step(); o.zero_grad(set_to_none=True)
    if a.bin_gain > 0:
        with torch.no_grad(): lgain.data -= lgain.data.mean(0)
    if strategy is not None:
        for info in infos[:-1]: strategy._update_state(params, sstate, info, packed=False)
        strategy.step_post_backward(params, opt, sstate, step, infos[-1], packed=False); sync()
    if a.cap > 0:
        with torch.no_grad(): params["scales"].clamp_(max=math.log(a.cap))
    if step % 500 == 0:
        el = time.time() - t0
        log(f"step {step}/{a.steps} l1 {run['l1'] / run['n']:.4f} sky {run['sky'] / run['n']:.4f} "
            f"n {len(params['means'])} {step / el:.2f} it/s eta {el / step * (a.steps - step) / 60:.0f} min")
        if "teach" in run: log(f"  teacher {run['teach'] / run['n']:.4f}")
        if a.bin_gain > 0: log(f"  bin gain log2 range {float(lgain.min()) / math.log(2):+.2f}..{float(lgain.max()) / math.log(2):+.2f}")
        if "rim" in run: log(f"  sky-like rim alpha {run['rim'] / run['n']:.4f}")
        if "ext_px" in run: log(f"  exterior pixels looking inside: {run['ext_px'] / run['n']:.3f} per step")
        run = {"l1": 0.0, "sky": 0.0, "n": 0}
    if step % a.prune_every == 0 and step < a.steps and (strategy is None or step > a.densify * a.steps): prune(a.prune)
    if step % a.eval_every == 0 or step == a.steps:
        hist[str(step)] = evaluate(step); json.dump(hist, open(os.path.join(a.out, "tune_eval.json"), "w"), indent=1)
        if step < a.steps: save("ckpt.ply"); log("saved ckpt.ply at step", step)
prune(a.prune)
X = save("scene.ply")
hist["final"] = evaluate("final"); hist["n"] = len(X)
if a.hdr: save_layers()
if a.binarize > 0:
    with torch.no_grad():
        r = torch.sigmoid(params["opacities"]) / torch.sigmoid(OPAC0); kb = r >= a.binarize
        log("binarize: drop", int((~kb).sum()), "restore", int(kb.sum()))
        params["opacities"].data = OPAC0.clone(); prune_mask = kb
        for n in list(params.keys()): params[n] = torch.nn.Parameter(params[n].detach()[prune_mask])
        PID = PID[prune_mask]; ZONE = ZONE[prune_mask]; OPAC0 = OPAC0[prune_mask]
    Xb = save("scene_bin.ply"); hist["bin"] = evaluate("bin"); hist["n_bin"] = len(Xb); hist["args"] = vars(a); hist["colour"] = col.detach().cpu().tolist()
json.dump(hist, open(os.path.join(a.out, "tune_eval.json"), "w"), indent=1)
if a.bin_gain > 0:
    json.dump({"sec": a.bin_gain, "gain": {b: [round(float(v), 4) for v in torch.exp(lgain[i]).tolist()] for i, b in enumerate(BNAME)}},
              open(os.path.join(a.out, "bin_gain.json"), "w"), indent=0)
log("TUNE_DONE", len(X))
