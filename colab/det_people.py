#!/usr/bin/env python3
"""Every person, backpack, handbag, umbrella and suitcase in a folder of photos (GPU): det_people.py IMAGES_DIR OUT.jsonl.gz [--part k/n] [--conf .15]
YOLO11l-seg at 1024 px; every person also gets CLIP's P(real person, not a standee / poster / object) (ViT-L-14, prompts v3 of toyo/realperson.py).
One line per photo: {"k": "VIEW/KEY", "d": [{"c" class, "s" score, "b" box, "r" P(real) for persons, "p" outlines}]} in photo pixels."""
import argparse, glob, gzip, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, torch
from PIL import Image
from ultralytics import YOLO
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from toyo.realperson import PROMPTS_V3, RealPersonClassifier, crop
ap = argparse.ArgumentParser(); ap.add_argument("images"); ap.add_argument("out"); ap.add_argument("--part", default="0/1"); ap.add_argument("--conf", type=float, default=.15); ap.add_argument("--batch", type=int, default=16); a = ap.parse_args()
k, n = map(int, a.part.split("/")); P = sorted(glob.glob(a.images + "/*/*.jpg"), key=lambda p: (p.split("/")[-1], p))[k::n]; m = YOLO("yolo11l-seg.pt"); clf = RealPersonClassifier("ViT-L-14", "laion2b_s32b_b82k", cache="/content/open_clip", prompts=PROMPTS_V3, device="cuda"); cv2.setNumThreads(1)
def outl(mk, hw):
    mk = mk.astype(np.uint8); mk = mk if mk.shape == hw else cv2.resize(mk, hw[::-1], interpolation=cv2.INTER_NEAREST)
    return [cv2.approxPolyDP(q, 1.5, True).reshape(-1, 2).tolist() for q in cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if len(q) >= 3]
@torch.no_grad()
def real(cs):
    x = torch.stack(list(ex.map(lambda c: clf.pre(Image.fromarray(c)), cs))).cuda(); f = clf.model.encode_image(x); f = f / f.norm(dim=-1, keepdim=True); return (100 * f @ clf.t.T).softmax(-1)[:, :clf.n_real].sum(-1).cpu().tolist()
ex = ThreadPoolExecutor(4); t0 = time.time(); B = [P[i:i + a.batch] for i in range(0, len(P), a.batch)]; nxt = ex.map(cv2.imread, B[0]) if B else None; nd = 0
with gzip.open(a.out + ".tmp", "wt") as f:
    for i, b in enumerate(B):
        ims = list(nxt); nxt = ex.map(cv2.imread, B[i + 1]) if i + 1 < len(B) else None
        R = m.predict(ims, imgsz=1024, conf=a.conf, classes=[0, 24, 25, 26, 28], retina_masks=True, verbose=False, device=0, half=True); D = []; C = []
        for im, r in zip(ims, R):
            d = []
            if r.boxes is not None and len(r.boxes):
                for c, s, bx, mk in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist(), r.masks.data.cpu().numpy() > 0):
                    d.append({"c": int(c), "s": round(s, 3), "b": [round(v) for v in bx], "p": outl(mk, im.shape[:2])})
                    if c == 0: C.append((d[-1], crop(im, bx)[..., ::-1].copy()))
            D.append(d); nd += len(d)
        for j in range(0, len(C), 64):
            for (d, _), v in zip(C[j:j + 64], real([c for _, c in C[j:j + 64]])): d["r"] = round(v, 3)
        for p, d in zip(b, D): f.write(json.dumps({"k": "/".join(p.split("/")[-2:])[:-4], "d": d}, separators=(",", ":")) + "\n")
        if i % 40 == 0: e = time.time() - t0; q = (i + 1) * a.batch; print(f"photos {q}/{len(P)}, {q / e:.1f}/s, {nd} found, {max(0, len(P) - q) / q * e / 60:.0f} min left", flush=True)
os.replace(a.out + ".tmp", a.out); print("DET_DONE", len(P), nd)
