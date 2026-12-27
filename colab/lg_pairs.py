"""ALIKED features and LightGlue matches for upright views (poses checked and corrected with scripts/pose_disagree.py and pose_ba_run.py).
Usage: lg_pairs.py VIEWS_DIR OUT.npz   VIEWS_DIR: FRAME_HEADING.jpg / .png (0 = masked, else 100 * (1 + lens)) and pairs.json {"frames", "pairs": [[a, b, heading, kind]]}
OUT: view names, keypoint offsets, keypoints, lens of each keypoint; pair indices, match offsets, matches (indices inside each view), scores."""
import json, sys, time, numpy as np, cv2, torch
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = __import__("os").environ.get("LG_PATH", "/content/LightGlue").split(":")   # LightGlue checkout (and extra packages) on another machine
from lightglue import ALIKED, LightGlue
V, OUT = sys.argv[1:3]; J = json.load(open(f"{V}/pairs.json")); P = J["pairs"]; names = sorted({f"{x}_{h}" for a, b, h, _ in P for x in (a, b)}); ix = {n: i for i, n in enumerate(names)}
dev = "cuda" if torch.cuda.is_available() else "cpu"; ext = ALIKED(max_num_keypoints=2560, detection_threshold=.005).eval().to(dev); glue = LightGlue(features="aliked", filter_threshold=.1).eval().to(dev); t = time.time()
cl = cv2.createCLAHE(3, (8, 8)); F = {}
def load(n):
    L = cv2.cvtColor(cv2.imread(f"{V}/{n}.jpg"), cv2.COLOR_BGR2LAB); L[..., 0] = cv2.createCLAHE(3, (8, 8)).apply(L[..., 0])
    return n, torch.from_numpy(cv2.cvtColor(L, cv2.COLOR_LAB2RGB).transpose(2, 0, 1).copy()), cv2.imread(f"{V}/{n}.png", 0)
with ThreadPoolExecutor(8) as ex, torch.inference_mode():
    for i in range(0, len(names), 256):
        for n, x, m in ex.map(load, names[i:i + 256]):
            q = ext.extract(x.to(dev).float() / 255, resize=None); k = q["keypoints"][0]; p = k.round().long().cpu().numpy(); s = m.shape[0]; c = m[np.clip(p[:, 1], 0, s - 1), np.clip(p[:, 0], 0, s - 1)]; g = torch.from_numpy(c > 0).to(dev)
            F[n] = (k[g], q["descriptors"][0][g].half(), (c[c > 0] // 100 - 1).astype(np.uint8), s)
        print(f"[features {min(i + 256, len(names))}/{len(names)} {time.time() - t:.0f} s]", flush=True)
t = time.time(); M = []; SC = []; pi = []
with torch.inference_mode(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
    for i, (a, b, h, kind) in enumerate(P):
        A, B = F[f"{a}_{h}"], F[f"{b}_{h}"]
        if len(A[0]) < 12 or len(B[0]) < 12: continue
        sz = torch.tensor([[A[3], A[3]]], device=dev).float()
        r = glue({"image0": dict(keypoints=A[0][None], descriptors=A[1][None].float(), image_size=sz), "image1": dict(keypoints=B[0][None], descriptors=B[1][None].float(), image_size=sz)})
        m = r["matches"][0]
        if len(m) >= 10: M.append(m.short().cpu().numpy()); SC.append(r["scores"][0].half().cpu().numpy()); pi.append((ix[f"{a}_{h}"], ix[f"{b}_{h}"], kind == "cross"))
        if i % 4000 == 0: print(f"[pairs {i}/{len(P)} kept {len(M)} {time.time() - t:.0f} s]", flush=True)
np.savez(OUT, names=np.array(names), koff=np.cumsum([0] + [len(F[n][0]) for n in names]), kp=np.concatenate([F[n][0].float().cpu().numpy() for n in names]).astype(np.float32), lens=np.concatenate([F[n][2] for n in names]),
         pairs=np.array(pi), moff=np.cumsum([0] + [len(m) for m in M]), m=np.concatenate(M), sc=np.concatenate(SC))
print(f"[LG_DONE pairs {len(M)} matches {sum(map(len, M))} {time.time() - t:.0f} s]")
