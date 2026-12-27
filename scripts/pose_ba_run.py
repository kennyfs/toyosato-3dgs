"""Re-solve the poses of the interior key frames (and new frames) from LightGlue tracks; write the corrected training poses.
Usage: POSES=transforms.json pose_ba_run.py OUT_DIR SET [SET ...]    SET = VIEWS_DIR,LG.npz,INL.npz (LG from colab/lg_pairs.py, INL from pose_disagree.py)
Poses: training poses ($POSES, nerfstudio style, file_path images/VIEW/CCC_FFFFFF.jpg = clip, frame), plus poses.json in a views dir for frames that are not in it ({frame: {view: [R(3x3), C(3)]}}, e.g. interpolated new frames).
Output: OUT_DIR/corr.json {frame: [rotvec, shift]} for every key frame, OUT_DIR/ba.log."""
import json, os, sys, time, numpy as np
from scipy.spatial.transform import Rotation as Ro
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from pose_ba import BA
SZ = 960; FO = SZ / 2 / np.tan(np.radians(47)); OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); t0 = time.time()
FR = {}
for f in json.load(open(os.environ["POSES"]))["frames"]:
    p = f["file_path"].split("/"); M = np.array(f["transform_matrix"]) @ np.diag([1, -1, -1, 1.]); FR.setdefault(p[2][:-4], {})[p[1]] = (M[:3, :3], M[:3, 3])
NEW = set(); SRC = {n: 'P' for n in FR}      # SRC: which original solution a frame's starting pose comes from
def Rv(h, p=8):
    h, p = np.radians(h), np.radians(p); z = np.array([np.cos(h) * np.cos(p), np.sin(h) * np.cos(p), np.sin(p)]); x = np.array([np.sin(h), -np.cos(h), 0]); return np.stack([x, np.cross(z, x), z], 1)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
SAME_KEEP = float(os.environ.get("SAME_KEEP", ".25"))      # share of the tracks seen by one pass only (close in time) that is kept; tracks seen by two passes are all kept
rng = np.random.default_rng(0); obs = []; frames = {}; base = 0
for S in sys.argv[2:]:
    V, LG, INL = S.split(",")
    if os.path.exists(f"{V}/poses.json"):
        for n, d in json.load(open(f"{V}/poses.json")).items():
            if n not in FR: FR[n] = {v: (np.array(q[0]), np.array(q[1])) for v, q in d.items() if v[0] == "L"}; SRC[n] = d.get("_src", "e1d"); (NEW.add(n) if d.get("_interp") else None)
    Z = np.load(LG); I = dict(np.load(INL)); names = [str(x) for x in Z["names"]]; koff = Z["koff"]; kp = Z["kp"]; lens = Z["lens"].astype(int); P = Z["pairs"]      # dict(): read each array once (NpzFile re-reads on every access)
    A, B = [], []
    for j, p in enumerate(I["pair"]):
        mm = I["m"][I["off"][j]:I["off"][j + 1]].astype(np.int64); A.append(koff[P[p][0]] + mm[:, 0]); B.append(koff[P[p][1]] + mm[:, 1])
    A, B = np.concatenate(A), np.concatenate(B); used = np.unique(np.r_[A, B]); ia, ib = np.searchsorted(used, A), np.searchsorted(used, B)
    nc, lab = connected_components(coo_matrix((np.ones(len(ia), np.int8), (ia, ib)), shape=(len(used), len(used))), directed=False)
    view = np.searchsorted(koff, used, side="right") - 1; vf = np.array([names[v][:10] for v in range(len(names))]); vh = np.array([int(names[v][11:]) for v in range(len(names))])
    for n in np.unique(vf[view]): frames.setdefault(str(n), len(frames))
    fid = np.array([frames[str(n)] for n in vf])[view]; key = lab.astype(np.int64) * 1000003 + fid
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); ok = cnt[inv] == 1      # a track seen twice in one frame (two headings) keeps neither
    tc = np.bincount(lab[ok], minlength=nc); ok &= tc[lab] >= 2
    clip = np.array([int(n[:3]) * 100000 + int(n[4:]) for n in vf])[view]       # time code; a track whose frames are > 150 video frames apart or in two clips = seen by two passes
    lo = np.full(nc, 1 << 40); hi = np.zeros(nc, np.int64); np.minimum.at(lo, lab[ok], clip[ok]); np.maximum.at(hi, lab[ok], clip[ok]); cross = (hi - lo) > 150
    keep_t = cross | (rng.random(nc) < SAME_KEEP); sel = np.where(ok & keep_t[lab])[0]
    k = kp[used[sel]]; r = np.c_[(k + .5 - SZ / 2) / FO, np.ones(len(k))]; r /= np.linalg.norm(r, axis=1)[:, None]
    RV = np.array([Rv(h) for h in vh]); r = np.einsum("nij,nj->ni", RV[view[sel]], r)
    fn = vf[view[sel]]; ln = lens[used[sel]]; OFF = {n: (np.zeros(3), FR[n]["L1C"][1] - FR[n]["L0C"][1]) for n in np.unique(fn)}; o = np.array([OFF[n][l] for n, l in zip(fn, ln)])
    obs.append((fid[sel], r, o, base + lab[sel])); base += nc
    print(f"{V}: {len(sel)} observations of {len(np.unique(lab[sel]))} tracks ({cross.sum()} tracks seen by two passes) ({time.time() - t0:.0f} s)", flush=True)
fr = np.concatenate([q[0] for q in obs]); obs_r = np.concatenate([q[1] for q in obs]); obs_o = np.concatenate([q[2] for q in obs]); obs_k = np.concatenate([q[3] for q in obs])
names_f = sorted(frames, key=frames.get); u, pt = np.unique(obs_k, return_inverse=True); C = np.array([FR[n]["L0C"][1] for n in names_f])
print(f"frames {len(names_f)} (new {len(NEW & set(names_f))}), points {len(u)}, observations {len(fr)}", flush=True)
order = sorted(range(len(names_f)), key=lambda i: (names_f[i][:3], int(names_f[i][4:]))); smooth = []
for i, j in zip(order, order[1:]):      # neighbouring key frames of one pass (not across gaps, not the interpolated frames)
    if names_f[i][:3] == names_f[j][:3] and names_f[i] not in NEW and names_f[j] not in NEW and SRC[names_f[i]] == SRC[names_f[j]] and np.linalg.norm(C[i] - C[j]) < 1.5: smooth.append((i, j))
rig_frames = [i for i in order if SRC[names_f[i]] in {"x1"}]
for i, j in zip(rig_frames, rig_frames[1:]):      # one rigid body per rigid solution: also link across clips and gaps
    if (i, j) not in smooth: smooth.append((i, j))
LOOSE = set(json.load(open(os.environ["LOOSE"]))) if os.environ.get("LOOSE") else set()      # local mode: only these (and new / rigid-solution frames) may move far
loose = np.array([n in NEW or n in LOOSE or (bool(LOOSE) and SRC[n] == "x1") for n in names_f]); RIG = {"x1"}      # passes of these solutions move as rigid bodies (their scale is not well constrained by the few links to the interior)
sw = [np.r_[[1 / np.radians(.002) ** 2] * 3, [1 / .0002 ** 2] * 3] if SRC[names_f[i]] in RIG else np.r_[[1 / np.radians(.2) ** 2] * 3, [1 / .02 ** 2] * 3] for i, j in smooth]
print(f"smoothness links {len(smooth)} ({sum(SRC[names_f[i]] in RIG for i, j in smooth)} near-rigid), loose frames {loose.sum()}", flush=True)
b = BA(C, fr, pt, obs_r, obs_o, np.zeros(len(names_f), bool), prior_t=float(os.environ.get("PRIOR_T", ".15")), prior_r=float(os.environ.get("PRIOR_R", "1.5")), smooth=smooth, loose=loose, sm_w=sw)
e = b.tri(); print(f"start: median {np.median(e):.2f} px, within 3 px {100 * (e < 3).mean():.1f} %", flush=True)
b.drop((e < 25) | loose[b.fr]); e = b.tri(); fr = b.fr; print(f"after dropping observations above 25 px (except loose frames): {len(b.fr)} observations, median {np.median(e):.2f} px, within 3 px {100 * (e < 3).mean():.1f} %", flush=True)
for sc in (30, 12, 5, 2.5):
    b.tri(6, max(sc, 5)); b.solve(sc, it=10)
# gauge: the corrected key frames as a whole are put back where they were (rigid fit of corrected to original centres, interpolated frames left out)
e = b.err(); f_err = np.array([np.median(e[fr == i]) for i in range(len(names_f))]); print(f"final: median {np.median(e):.2f} px, within 3 px {100 * (e < 3).mean():.1f} %", flush=True)
np.savez(f"{OUT}/state.npz", Q=b.Q, t=b.t, names=np.array(names_f), f_err=f_err)
C1 = C + b.t; m = np.array([SRC[n] == "P" and not loose[i] for i, n in enumerate(names_f)])      # gauge from the fixed interior frames      # only frames of the interior training set define where the model stays
U_, _, Vt = np.linalg.svd(np.transpose(b.Q[m], (0, 2, 1)).sum(0)); Rg = U_ @ np.diag([1, 1, np.sign(np.linalg.det(U_ @ Vt))]) @ Vt      # common rotation = mean of the interior frames' rotation corrections
a1 = C1[m].mean(0); a0 = C[m].mean(0)
print(f"common motion removed: {np.linalg.norm(a0 - a1) * 100:.1f} cm, {np.degrees(Ro.from_matrix(Rg).magnitude()):.3f} deg", flush=True)
b.Q = Rg[None] @ b.Q; b.t = (C1 - a1) @ Rg.T + a0 - C
rv = Ro.from_matrix(b.Q).as_rotvec(); J = {n: [rv[i].tolist(), b.t[i].tolist(), float(f_err[i])] for i, n in enumerate(names_f)}
json.dump(J, open(f"{OUT}/corr.json", "w")); a = np.radians(24); AX = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
for c in sorted({n[:3] for n in names_f}):
    m = np.array([n[:3] == c for n in names_f]); d = np.linalg.norm(b.t[m], axis=1) * 100; r = np.degrees(np.linalg.norm(rv[m], axis=1))
    print(f"{c}: {m.sum()} frames, shift median {np.median(d):.1f} cm, p90 {np.percentile(d, 90):.1f}, max {d.max():.1f} | turn median {np.median(r):.2f} deg, max {r.max():.2f}")
print(f"done {time.time() - t0:.0f} s")
