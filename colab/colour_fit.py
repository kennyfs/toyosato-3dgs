#!/usr/bin/env python3
"""New colours for a trained model from the untouched camera photos; positions, sizes and opacities stay (GPU, gsplat, minutes).
Why: the training photos went through a measured camera response whose channels disagree near white (neutral grey 216 -> .33 stop too little blue), so white walls came out yellow, and a pixel blown in
the photo only told the training "at least this bright". Here a photo is decoded as plain sRGB (grey stays grey), divided by its own exposure (what the training found, x --power) and coded with the
viewer's curve (light x --gain, linear below .4, logarithmic up to --xm). A blown channel (raw code >= --blown) pulls up fully and down by --down of the weight, so it stays at the clip level instead of drifting above it.
colour_fit.py PLY TRANSFORMS PPISP.npy RAW_DIR MASK_ROOT OUT.ply [--steps 8000]   RAW_DIR/VIEW/FRAME.jpg, MASK_ROOT/<mask_path> (255 = use)
--lut FILE.npy [256, BGR]: RAW_DIR holds photos already converted with this table; it is turned round, and codes it cut off (255) count as blown.
--crops DIR: photos that are already on one exposure and coded with the viewer's curve (--gain and --xm must be that curve's), cut beforehand: DIR/N_FRAME_X_Y.jpg (FRAME = place in the transforms file).
Every crop is used once, the last 48 only for checking; RAW_DIR is not read. --clip FILE.json {FRAME: level 0..1}: the code of a blown pixel in that photo; such pixels only say "at least this bright" (without it a window counts as grey: 255 of a long exposure is 153 here).
--shrink: view-dependent colour is cut to this share before the fit, so what the photos do not ask for stays small."""
import argparse, json, os, time, numpy as np, torch, cv2
from concurrent.futures import ThreadPoolExecutor
from gsplat import spherical_harmonics, fully_fused_projection, isect_tiles, isect_offset_encode, rasterize_to_pixels
ap = argparse.ArgumentParser(); [ap.add_argument(q) for q in ("ply", "tf", "ppisp", "raw", "masks", "out")]; ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--lr", type=float, default=.003); ap.add_argument("--crop", type=int, default=768)
ap.add_argument("--gain", type=float, default=.5); ap.add_argument("--xm", type=float, default=4.); ap.add_argument("--power", type=float, default=.93); ap.add_argument("--blown", type=int, default=250); ap.add_argument("--down", type=float, default=.15); ap.add_argument("--floor", type=float, default=.08); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--save", default=""); ap.add_argument("--lut", default=""); ap.add_argument("--crops", default=""); ap.add_argument("--clip", default=""); ap.add_argument("--shrink", type=float, default=1.); a = ap.parse_args(); cv2.setNumThreads(1); dev = "cuda"
A_, C0 = .4, .28209479; k_ = 3.
for _ in range(500): k_ = np.log(1 + k_ * (a.xm - A_)) / (1 - A_)
print("curve a %.2f k %.4f xm %.2f gain %.2f" % (A_, k_, a.xm, a.gain), flush=True)
dec = lambda v: torch.where(v > .04045, ((v.clamp(min=0) + .055) / 1.055) ** 2.4, v / 12.92); enc = lambda y: torch.where(y > .0031308, 1.055 * y.clamp(min=1e-9) ** (1 / 2.4) - .055, y * 12.92)
code = lambda y: enc(torch.where(y > A_, A_ + torch.log(1 + k_ * (y - A_).clamp(min=0)) / k_, y))      # light -> what the viewer decodes
f = open(a.ply, "rb"); h = b""
while not h.endswith(b"end_header\n"): h += f.readline()
n = int(h.decode().split("element vertex ")[1].split()[0]); names = [l.split()[-1] for l in h.decode().splitlines() if l.startswith("property")]; T = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names)).copy(); ci = {q: i for i, q in enumerate(names)}; g = lambda *ks: torch.tensor(T[:, [ci[q] for q in ks]], device=dev)
P, Q, S, O = g("x", "y", "z"), g("rot_0", "rot_1", "rot_2", "rot_3"), torch.exp(g("scale_0", "scale_1", "scale_2")), torch.sigmoid(g("opacity")[:, 0]); nr = len([q for q in names if q.startswith("f_rest_")]); rest = [f"f_rest_{i}" for i in range(nr)]; deg = int(round(np.sqrt(nr // 3 + 1))) - 1
dc, R = g("f_dc_0", "f_dc_1", "f_dc_2"), g(*rest).reshape(n, 3, nr // 3).transpose(1, 2); m = lambda v: code(dec(v) * a.gain); s = .5 + C0 * dc; cur = torch.cat([((m(s) - .5) / C0)[:, None], a.shrink * R * ((m(s + 1e-3) - m(s - 1e-3)) / 2e-3)[:, None]], 1); del dc, R
F = json.load(open(a.tf))["frames"]; e = np.load(a.ppisp).reshape(-1, 9)[:, 0]; assert len(e) == len(F); order = np.argsort(np.argsort([x["file_path"] for x in F])); gain = 2. ** (-a.power * 2.4 * e[order]) * a.gain      # light of the photo -> coded light
if a.lut:
    L_ = np.load(a.lut).astype(float); INV = np.stack([np.interp(np.arange(256), np.maximum.accumulate(L_[:, c] + np.arange(256) * 1e-6), np.arange(256)) for c in range(3)], 1); TOP = [int(np.flatnonzero(L_[:, c] >= 255).min()) for c in range(3)]; INV[255] = TOP; print("cut off from raw code (B G R)", TOP, flush=True); INV = INV.round().astype(np.uint8)
def load(i, x0, y0):
    fr = F[i]; im = cv2.imread(os.path.join(a.raw, "/".join(fr["file_path"].split("/")[-2:]))); mk = cv2.imread(os.path.join(a.masks, fr["mask_path"]), 0); w = slice(y0, y0 + a.crop), slice(x0, x0 + a.crop); im = im[w]
    if not a.lut: bl = im >= a.blown
    else:
        cut = im >= 254; im = np.stack([INV[:, c][im[..., c]] for c in range(3)], -1); b = im[..., :1]
        near = (b >= 215) & ~cut[..., :1]; im = np.where(cut & near, np.maximum(im, b), im); bl = cut & ~near      # the table cut red and green off earlier than blue: where blue is still known and high it is a pale surface, not a blown one (else red and green drift up alone: yellow walls)
    im = np.where(bl, np.maximum(im, im.max(-1, keepdims=True)), im)      # what is blown is at least as bright as the other channels: white, not coloured
    return i, x0, y0, torch.from_numpy(im[..., ::-1].copy()), torch.from_numpy(mk[w].copy()), torch.from_numpy(bl[..., ::-1].copy())
if a.crops:
    CR = sorted(os.listdir(a.crops)); assert len(CR) > 48; a.steps = min(a.steps, len(CR) - 48)
    CLIP = json.load(open(a.clip)) if a.clip else {}
    def load_crop(i):
        _, j, x, y = CR[i][:-4].split("_"); j, x, y = int(j), int(x), int(y); im = cv2.imread(os.path.join(a.crops, CR[i])); mk = cv2.imread(os.path.join(a.masks, F[j]["mask_path"]), 0)[y:y + a.crop, x:x + a.crop]
        return j, x, y, torch.from_numpy(im[..., ::-1].copy()), torch.from_numpy(mk.copy()), torch.from_numpy((im[..., ::-1] >= (CLIP[F[j]["file_path"].split("/")[-1][:-4]] * 255 - 2.5 if a.clip else 254)).copy())
class Seen:
    def __init__(self, V, K, W):
        _, _, self.ids, rad, self.m2, dep, self.con, _ = fully_fused_projection(P, None, Q, S, V, K, W, W, packed=True, opacities=O); ti = (W + 15) // 16; self.W = W
        _, ii, self.flat = isect_tiles(self.m2, rad, dep, 16, ti, ti, packed=True, n_images=1, image_ids=torch.zeros_like(self.ids), gaussian_ids=self.ids); self.off = isect_offset_encode(ii, 1, ti, ti); self.dirs = P[self.ids] - torch.inverse(V)[0, :3, 3]; self.op = O[self.ids]
    def draw(self, sh): return rasterize_to_pixels(self.m2, self.con, (spherical_harmonics(deg, self.dirs, sh) + .5).clamp(min=0), self.op, self.W, self.W, 16, self.off, self.flat, packed=True)[0][0]
def item(it, sh=None):
    i, x0, y0, im, mk, bl = it; fr = F[i]; K = torch.tensor([[fr["fl_x"], 0, fr["cx"] - x0], [0, fr["fl_y"], fr["cy"] - y0], [0, 0, 1.]], dtype=torch.float32, device=dev)[None]; V = torch.tensor(np.linalg.inv(np.array(fr["transform_matrix"]) @ np.diag([1, -1, -1, 1.])), dtype=torch.float32, device=dev)[None]; v = Seen(V, K, a.crop)
    im = im.to(dev, non_blocking=True); t = im.float() / 255 if a.crops else code(dec(im.float() / 255) * float(gain[i])).clamp(max=1.); return v, t, bl.to(dev, non_blocking=True), (mk.to(dev, non_blocking=True) > 127)[..., None]
def loss_of(p, t, bl, ok): d = p - t; w = torch.where(bl & (d > 0), a.down, 1.) * ok / (t + a.floor); return (d.abs() * w).sum() / (ok.sum() * 3 + 1)
rng = np.random.default_rng(1); full = F[0]["w"] - a.crop; ck = [load_crop(i) for i in range(len(CR) - 48, len(CR))] if a.crops else [load(int(i), full // 2, full // 2) for i in np.linspace(0, len(F) - 1, 48).astype(int)]
def check(tag):
    E = []
    with torch.no_grad():
        for j, it in enumerate(ck):
            v, t, bl, ok = item(it); p = v.draw(cur[v.ids]); q = (ok & ~bl.any(-1, keepdim=True))[..., 0]
            if q.sum() < 2000: continue
            d = (p - t)[q]; E.append((float(d.abs().mean()) * 255, float((d[:, 0] - d[:, 1]).mean()) * 255, float((d[:, 2] - d[:, 1]).mean()) * 255, float(d.mean()) * 255))
            if a.save and j % 6 == 0: os.makedirs(a.save, exist_ok=True); b = torch.cat([t * ok, p.clamp(0, 1)], 1); cv2.imwrite(f"{a.save}/{tag}_{j:02d}.jpg", (b * 255).byte().cpu().numpy()[..., ::-1])
    print("%-6s %d photos: mean error %.2f of 255, brightness %+.2f, red-green %+.2f, blue-green %+.2f" % (tag, len(E), *np.mean(E, 0)[[0, 3, 1, 2]]), flush=True)
check("before"); m1, m2 = torch.zeros_like(cur), torch.zeros_like(cur); cnt = torch.zeros(n, device=dev); rate = torch.full((cur.shape[1], 1), .2, device=dev); rate[0] = 1; t0 = time.time(); ex = ThreadPoolExecutor(a.workers); num = iter(range(10 ** 9)); nxt = lambda: ex.submit(load_crop, next(num) % (len(CR) - 48)) if a.crops else ex.submit(load, int(rng.integers(len(F))), int(rng.integers(full + 1)), int(rng.integers(full + 1))); Z = [nxt() for _ in range(32)]
for i in range(a.steps):
    it = Z.pop(0).result(); Z.append(nxt()); lr = a.lr * .05 ** (i / a.steps)
    with torch.no_grad(): v, t, bl, ok = item(it)
    c = cur[v.ids].requires_grad_(True); loss = loss_of(v.draw(c), t, bl, ok); d_, = torch.autograd.grad(loss, c)
    with torch.no_grad():
        cnt[v.ids] += 1; q = cnt[v.ids][:, None, None]; x = torch.lerp(m1[v.ids], d_, .1); y = torch.lerp(m2[v.ids], d_ * d_, .001); m1[v.ids] = x; m2[v.ids] = y; cur[v.ids] = c - lr * rate * (x / (1 - .9 ** q)) / ((y / (1 - .999 ** q)).sqrt() + 1e-15)
    if i % 200 == 0: el = time.time() - t0; print("step %d/%d (%d%%) loss %.4f  %d s, %d s left" % (i, a.steps, 100 * i // a.steps, float(loss), el, el / max(i, 1) * (a.steps - i)), flush=True)
check("after"); T[:, [ci[q] for q in ("f_dc_0", "f_dc_1", "f_dc_2")]] = cur[:, 0].cpu().numpy(); T[:, [ci[q] for q in rest]] = cur[:, 1:].transpose(1, 2).reshape(n, nr).cpu().numpy(); open(a.out, "wb").write(h + T.tobytes()); print("FITTED", a.out, round(time.time() - t0), "s")
