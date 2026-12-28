#!/usr/bin/env python3
"""People left in a trained model: renders it from its own training cameras (every --every-th), normalises the brightness and runs a person detector.
ghost_scan.py PLY TRANSFORMS OUT_DIR [--every 40] [--conf .3]   -> OUT_DIR/hits.json [{photo, conf, box}], hits.jpg (the strongest, one per place) . Needs ultralytics."""
import argparse, json, os, numpy as np, torch, cv2
from gsplat import rasterization
from ultralytics import YOLO
ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("tf"); ap.add_argument("out"); ap.add_argument("--every", type=int, default=40); ap.add_argument("--conf", type=float, default=.3); ap.add_argument("--w", type=int, default=720); ap.add_argument("--model", default="yolo11x.pt"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
f = open(a.ply, "rb"); h = b""
while not h.endswith(b"end_header\n"): h += f.readline()
n = int(h.decode().split("element vertex ")[1].split()[0]); names = [l.split()[-1] for l in h.decode().splitlines() if l.startswith("property")]; A = np.frombuffer(f.read(n * len(names) * 4), np.float32).reshape(n, len(names)); ci = {k: i for i, k in enumerate(names)}; nr = len([q for q in names if q.startswith("f_rest_")])
g = lambda *k: torch.tensor(A[:, [ci[q] for q in k]], device="cuda"); G = (g("x", "y", "z"), g("rot_0", "rot_1", "rot_2", "rot_3"), g("scale_0", "scale_1", "scale_2").exp(), g("opacity")[:, 0].sigmoid()); C = torch.cat([g("f_dc_0", "f_dc_1", "f_dc_2")[:, None], g(*[f"f_rest_{i}" for i in range(nr)]).reshape(n, 3, nr // 3).transpose(1, 2)], 1); deg = int(round(np.sqrt(nr // 3 + 1))) - 1
F = sorted(json.load(open(a.tf))["frames"], key=lambda x: x["file_path"])[::a.every]; W = a.w; K = torch.tensor([[W / 2, 0, W / 2], [0, W / 2, W / 2], [0, 0, 1.]], device="cuda")[None]; det = YOLO(a.model); H = []
for b in range(0, len(F), 16):
    I = []
    with torch.no_grad():
        for fr in F[b:b + 16]:
            V = torch.tensor(np.linalg.inv(np.array(fr["transform_matrix"]) @ np.diag([1, -1, -1, 1.])), dtype=torch.float32, device="cuda")[None]; p = rasterization(*G, C, V, K, W, W, sh_degree=deg)[0][0].clamp(min=0); p = p * (.45 / p.mean(-1).median().clamp(min=.02)); I.append((p.clamp(0, 1) * 255).byte().cpu().numpy()[..., ::-1].copy())
    for fr, im, r in zip(F[b:b + 16], I, det.predict(I, classes=[0], conf=a.conf, verbose=False, imgsz=W)):
        for bx, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()): H.append((float(cf), fr["file_path"], [round(float(x)) for x in bx], im, np.array(fr["transform_matrix"])[:3, 3]))
H.sort(key=lambda x: -x[0]); T, seen = [], []
for cf, fp, bx, im, c in H:      # one picture per place and direction
    key = (tuple(np.round(c / 1.5).astype(int)), fp.split("/")[-2])
    if key in seen or len(T) >= 24: continue
    seen.append(key); q = im.copy(); cv2.rectangle(q, tuple(bx[:2]), tuple(bx[2:]), (0, 0, 255), 2); cv2.putText(q, f"{cf:.2f} {fp.split('/')[-2]} {fp.split('/')[-1][:-4]}", (6, 24), 0, .7, (0, 0, 255), 2); T.append(cv2.resize(q, (480, 480)))
json.dump([{"conf": round(h[0], 3), "photo": h[1], "box": h[2]} for h in H], open(a.out + "/hits.json", "w")); print(len(F), "views,", len(H), "detections in", len({h[1] for h in H}), "views,", len(seen), "places")
while len(T) % 6: T.append(np.zeros((480, 480, 3), np.uint8))
if T: cv2.imwrite(a.out + "/hits.jpg", np.vstack([np.hstack(T[i:i + 6]) for i in range(0, len(T), 6)]))
