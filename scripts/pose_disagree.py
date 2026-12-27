"""Where do the training poses disagree? For every matched view pair (lg_pairs.py output): geometric check (essential matrix, MAGSAC), then the epipolar error of the
inliers under the TRAINING poses (px at the training focal length 720). Same pass close in time = noise floor; different passes = disagreement.
Usage: POSES=transforms.json pose_disagree.py VIEWS_DIR LG.npz OUT_PREFIX   -> OUT_PREFIX_pairs.npz (per pair: error, inliers, baseline) and OUT_PREFIX_inl.npz (inlier matches, for the bundle adjustment)"""
import json, os, sys, time, numpy as np, cv2, multiprocessing as mp
cv2.setNumThreads(1); SZ = 960; FO = SZ / 2 / np.tan(np.radians(47)); FL = 720.
V, LG, OUT = sys.argv[1:4]
FR = {}
for f in json.load(open(os.environ["POSES"]))["frames"]:
    p = f["file_path"].split("/"); M = np.array(f["transform_matrix"]) @ np.diag([1, -1, -1, 1.]); FR.setdefault(p[2][:-4], {})[p[1]] = (M[:3, :3], M[:3, 3])
if os.path.exists(f"{V}/poses.json"):      # frames that are not in the training set (new or interpolated)
    for n, q in json.load(open(f"{V}/poses.json")).items(): FR.setdefault(n, {v: (np.array(w[0]), np.array(w[1])) for v, w in q.items() if v[0] == "L"})
QC = {}      # per-frame rotation corrections: upright-view rays were made with the starting pose, so they turn with the frame
if os.environ.get("CORR"):      # check corrected poses: pose_ba_run.py corr.json, applied as in the bundle adjustment (rotation about the frame's lens-0 centre)
    from scipy.spatial.transform import Rotation as _Ro
    for n, (rv, t, *_) in json.load(open(os.environ["CORR"])).items():
        if n not in FR: continue
        Q = _Ro.from_rotvec(rv).as_matrix(); QC[n] = Q; C0 = FR[n]["L0C"][1].copy(); FR[n] = {v: (Q @ R, C0 + np.array(t) + Q @ (C - C0)) for v, (R, C) in FR[n].items()}
def Rv(h, p=8):
    h, p = np.radians(h), np.radians(p); z = np.array([np.cos(h) * np.cos(p), np.sin(h) * np.cos(p), np.sin(p)]); x = np.array([np.sin(h), -np.cos(h), 0]); return np.stack([x, np.cross(z, x), z], 1)
Z = np.load(LG); names = [str(n) for n in Z["names"]]; koff, kp, lens, P, moff, m, sc = (Z[k] for k in ("koff", "kp", "lens", "pairs", "moff", "m", "sc"))
def rays(i, idx):      # world rays and centres of keypoints idx of view i under the training pose
    n, h = names[i][:10], int(names[i][11:]); k = kp[koff[i] + idx]; r = np.c_[(k + .5 - SZ / 2) / FO, np.ones(len(k))]; r /= np.linalg.norm(r, axis=1)[:, None]
    C = np.array([FR[n]["L0C"][1], FR[n]["L1C"][1]])[lens[koff[i] + idx]]; return (r @ Rv(h).T @ QC.get(n, np.eye(3)).T), C, (k + .5 - SZ / 2) / FO
def one(p):
    a, b, cross = P[p]; mm = m[moff[p]:moff[p + 1]].astype(int); keep = sc[moff[p]:moff[p + 1]].astype(float) > .2; mm = mm[keep]
    if len(mm) < 12: return p, 0, np.nan, np.nan, None
    ra, Ca, xa = rays(a, mm[:, 0]); rb, Cb, xb = rays(b, mm[:, 1])
    E, i = cv2.findEssentialMat(xa, xb, np.eye(3), method=cv2.USAC_MAGSAC, prob=.9999, threshold=2. / FO)
    if i is None: return p, 0, np.nan, np.nan, None
    i = i.ravel() > 0
    if i.sum() < 12: return p, int(i.sum()), np.nan, np.nan, None
    B = Cb[i] - Ca[i]; base = float(np.median(np.linalg.norm(B, axis=1))); n = np.cross(B, ra[i]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    e = np.abs((rb[i] * n).sum(1)) * FL; return p, int(i.sum()), float(np.median(e)) if base > .12 else np.nan, base, mm[i].astype(np.int16)
if __name__ == "__main__":
    t = time.time()
    with mp.get_context("fork").Pool(16) as pool: R = pool.map(one, range(len(P)), chunksize=64)
    R.sort(key=lambda r: r[0]); ok = [r for r in R if r[4] is not None]
    np.savez(OUT + "_pairs.npz", pair=np.array([r[0] for r in R]), inl=np.array([r[1] for r in R]), err=np.array([r[2] for r in R]), base=np.array([r[3] for r in R]))
    np.savez(OUT + "_inl.npz", pair=np.array([r[0] for r in ok]), off=np.cumsum([0] + [len(r[4]) for r in ok]), m=np.concatenate([r[4] for r in ok]) if ok else np.zeros((0, 2), np.int16))
    err = np.array([r[2] for r in R]); inl = np.array([r[1] for r in R]); cr = P[:, 2].astype(bool); g = (inl >= 12) & np.isfinite(err)
    print(f"pairs {len(P)}, verified {g.sum()} ({time.time() - t:.0f} s)")
    for nm, s in (("same pass", ~cr), ("other passes", cr)):
        q = err[g & s]
        if len(q): print(f"  {nm:12s}: {len(q)} pairs, error median {np.median(q):.2f} px, p90 {np.percentile(q, 90):.2f}, share above 3 px {100 * (q > 3).mean():.1f} %")
