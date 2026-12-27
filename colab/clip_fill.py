#!/usr/bin/env python3
"""Give clipped colours in exposure-normalised photos one consistent value, so that no pixel has to be masked (GPU, gsplat).
A channel blown in the original only says "at least the frame's clip level L". It becomes max(L, what a model trained with the one-sided loss
(clip_tune.py) shows there); the other channels keep the photo (red text on a yellow poster stays readable in green and blue).
Usage: clip_fill.py MODEL.ply TRANSFORMS.json CLIP.json DATA_DIR OUT_SUBDIR [--workers 6]   (images_n/... -> OUT_SUBDIR/... under DATA_DIR)"""
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from gsplat import rasterization
ap = argparse.ArgumentParser()
for k in ("ply", "transforms", "clip", "data", "out"): ap.add_argument(k)
ap.add_argument("--workers", type=int, default=6); a = ap.parse_args(); dev = os.environ.get("CLIP_DEV", "cuda")
f = open(a.ply, "rb"); h = b""
while not h.endswith(b"end_header\n"): h += f.readline()
hd = h.decode(); n = int(hd.split("element vertex ")[1].split()[0]); names = [l.split()[-1] for l in hd.splitlines() if l.startswith("property")]
A = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names)); col = {k: i for i, k in enumerate(names)}
g = lambda *ks: torch.tensor(A[:, [col[k] for k in ks]], device=dev)
P = [g("x", "y", "z"), F.normalize(g("rot_0", "rot_1", "rot_2", "rot_3"), dim=1), torch.exp(g("scale_0", "scale_1", "scale_2")), torch.sigmoid(g("opacity")[:, 0]),
     torch.cat([g("f_dc_0", "f_dc_1", "f_dc_2")[:, None], g(*[f"f_rest_{i}" for i in range(45)]).reshape(n, 3, 15).transpose(1, 2)], 1)]; del A
FR = json.load(open(a.transforms))["frames"]; CL = json.load(open(a.clip)); flip = np.diag([1, -1, -1, 1.0])
rd = lambda x: np.asarray(Image.open(os.path.join(a.data, x["file_path"])).convert("RGB"))
def wr(p, im): os.makedirs(os.path.dirname(p), exist_ok=True); Image.fromarray(im).save(p, quality=95, subsampling=0)
def lev(x): v = x["file_path"].split("/", 1)[1][:-4]; return torch.tensor(CL.get(v, CL.get(os.path.basename(v))), device=dev, dtype=torch.float32)      # {VIEW/FRAME: [r, g, b]} or {FRAME: level}
t0 = time.time(); share = []; lift = []
with ThreadPoolExecutor(a.workers) as ex, torch.no_grad():
    q = []; out = []
    for i, x in enumerate(FR):
        while len(q) < 2 * a.workers and i + len(q) < len(FR): q.append(ex.submit(rd, FR[i + len(q)]))
        gt = torch.tensor(q.pop(0).result(), device=dev).float() / 255; L = lev(x); c = gt >= L - 1.5 / 255
        if bool(c.any()):
            W = torch.tensor(np.linalg.inv(np.array(x["transform_matrix"]) @ flip), dtype=torch.float32, device=dev)[None]
            K = torch.tensor([[x["fl_x"], 0, x["cx"]], [0, x["fl_y"], x["cy"]], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
            pr, al, _ = rasterization(*P, W, K, x["w"], x["h"], sh_degree=3); pr = pr[0, ..., :3] + (1 - al[0]) * L
            new = torch.where(c, torch.maximum(pr, L).clamp(max=1.0), gt); share.append(float(c.float().mean())); lift.append(float((new - L)[c].mean())); gt = new
        out.append(ex.submit(wr, os.path.join(a.data, a.out, x["file_path"].split("/", 1)[1]), (gt * 255).round().byte().cpu().numpy()))
        if len(out) > 60: out.pop(0).result()
        if (i + 1) % 2000 == 0: print(f"[fill {i + 1}/{len(FR)} {(i + 1) / (time.time() - t0):.1f} img/s clipped {np.mean(share):.3f} raised by {np.mean(lift):.3f}]", flush=True)
    for o in out: o.result()
print(f"[FILL_DONE {len(FR)} views, {len(share)} with clipped colours, share {np.mean(share):.3f}, {(time.time() - t0) / 60:.0f} min]")
