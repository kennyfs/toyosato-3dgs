#!/usr/bin/env python3
"""Start points for an indoor training, so that the view out of the windows becomes sharp: the splats of a trained OUTDOOR model that the indoor photos see.

Training does not grow far splats by itself: without them the view outside ends up as fog on the panes. Film outdoors along every side with windows, train that model
first, then give the splats found here to the indoor training (Spirula: --init-ply OUT.ply --init-ply-add-points 1, which adds them to the SfM points).
What it did, and what did not help: sites/toyosato/details/P-38.md.

outdoor_start.py OUTDOOR.ply INDOOR.ply TRANSFORMS.json ROOMS.json OUT.ply [--n 200000]
  INDOOR.ply       any earlier model of the rooms in the same coordinates; it only says what hides the outdoors (walls and floors must be opaque)
  TRANSFORMS.json  the indoor photos' cameras (nerfstudio, all files in the coordinates of the splats, metres)
  ROOMS.json       {"turn": degrees, "rooms": [[x0, x1, y0, y1, z0, z1], ...], "others": [...], "skip": [...]}: boxes in coordinates turned by -turn about z.
                   rooms: of this training; others: further rooms that the outdoor model has inside; skip: places nobody walked outdoors.
                   Do not leave "skip" empty: where nobody filmed, the outdoor model has only big blurred splats, and they would cover the windows.
Colours: when the two trainings use differently converted photos, give --gain K --power P (the start colour is K c^P). Compare the splats with real photos first.
Runs on the CPU: 1000 views, 24 processes, 3.0M + 2.0M splats: about 10 minutes."""
import argparse, json, multiprocessing as mp, re, time
import numpy as np

RES = 224; F = RES / 2.; SH0 = .28209479

def header(p):
    f = open(p, "rb"); h = b""
    while not h.endswith(b"end_header\n"): h += f.readline()
    L = [l.split() for l in h.decode().splitlines() if l.startswith("property")]; assert all(l[1] == "float" for l in L), "only float properties are read"
    n = int(re.search(rb"element vertex (\d+)", h)[1]); return h, {l[2]: i for i, l in enumerate(L)}, np.memmap(p, np.float32, "r", len(h), (n, len(L)))

def splats(p):
    _, I, A = header(p); g = lambda k: np.asarray(A[:, [I[x] for x in k]], float)
    q = g(["rot_0", "rot_1", "rot_2", "rot_3"]); q /= np.linalg.norm(q, axis=1, keepdims=True)
    return g("xyz"), np.exp(g(["scale_0", "scale_1", "scale_2"])), q, 1 / (1 + np.exp(-g(["opacity"])[:, 0]))

def box_distance(P, boxes, n=400000):
    if not len(boxes): return np.full(len(P), np.inf)
    b = np.array(boxes, float); o = []
    for i in range(0, len(P), n):
        Q = P[i:i + n, None]; d = np.maximum(np.maximum(b[None, :, [0, 2, 4]] - Q, Q - b[None, :, [1, 3, 5]]), 0); o.append(np.linalg.norm(d, axis=2).min(1))
    return np.concatenate(o)

def project(S, M, sel=None):      # sel None: the indoor model, footprints a little larger, tiny splats left out; else: the outdoor model, opacity x (its area / the drawn area)
    P, s, q, o = S; W = np.stack([M[:3, 0], -M[:3, 1], -M[:3, 2]]); c = (P - M[:3, 3]) @ W.T; z = c[:, 2]; zz = np.maximum(z, 1e-3)
    x = RES / 2 + F * c[:, 0] / zz; y = RES / 2 + F * c[:, 1] / zz; sm = s.max(1); r = 2.83 * F * sm / zz + 1
    k = (z > .1) & (x + r > 0) & (x - r < RES) & (y + r > 0) & (y - r < RES); k &= F * sm / zz > .12 if sel is None else sel(np.linalg.norm(c, axis=1))
    I = np.flatnonzero(k); I = I[np.argsort(np.linalg.norm(c[I], axis=1))]; a, b, g, t = q[I].T
    R = np.stack([1 - 2 * (g * g + t * t), 2 * (b * g - t * a), 2 * (b * t + g * a), 2 * (b * g + t * a), 1 - 2 * (b * b + t * t), 2 * (g * t - b * a),
                  2 * (b * t - g * a), 2 * (g * t + b * a), 1 - 2 * (b * b + g * g)], 1).reshape(-1, 3, 3)
    K = np.einsum("ij,njk->nik", W, R) * s[I][:, None, :]; J = np.zeros((len(I), 2, 3)); J[:, 0, 0] = J[:, 1, 1] = F / z[I]
    J[:, 0, 2] = -F * c[I, 0] / z[I] ** 2; J[:, 1, 2] = -F * c[I, 1] / z[I] ** 2; U = J @ K; C0 = U @ U.transpose(0, 2, 1); C = C0 + .3 * np.eye(2)
    op = o[I] if sel is None else o[I] * np.sqrt(np.maximum(np.linalg.det(C0), 0) / np.linalg.det(C))
    return I, x[I], y[I], np.linalg.inv(C), 2.83 * np.sqrt(C[:, 0, 0]), 2.83 * np.sqrt(C[:, 1, 1]), op

def composite(Z, T, want):        # front to back into the transmittance T; returns what each splat adds to the picture
    _, x, y, Ci, rx, ry, op = Z; w = np.zeros(len(x)); L = np.maximum(0, (x - rx).astype(int)); R = np.minimum(RES, (x + rx).astype(int) + 2)
    A = np.maximum(0, (y - ry).astype(int)); B = np.minimum(RES, (y + ry).astype(int) + 2); ok = np.flatnonzero((L < R) & (A < B))
    for c in range(0, len(ok), 12000):
        k = ok[c:c + 12000]; G = np.zeros((RES + 1, RES + 1), np.int32); G[1:, 1:] = (T > .01).cumsum(0).cumsum(1)      # skip what lies wholly behind something
        if G[-1, -1] == 0: break
        for i in k[(G[B[k], R[k]] - G[A[k], R[k]] - G[B[k], L[k]] + G[A[k], L[k]]) > 0]:
            v = T[A[i]:B[i], L[i]:R[i]]; dx = np.arange(L[i], R[i]) + .5 - x[i]; dy = (np.arange(A[i], B[i]) + .5 - y[i])[:, None]
            m = Ci[i, 0, 0] * dx * dx + 2 * Ci[i, 0, 1] * dx * dy + Ci[i, 1, 1] * dy * dy; al = np.where(m < 8, op[i] * np.exp(-.5 * m), 0)
            if want: w[i] = (al * v).sum()
            v *= 1 - al
    return w

def view(M):
    T = np.ones((RES, RES)); composite(project(IN, M), T, False); W = (T > .03).astype(float)      # window: where the rooms let light through; fog on the glass must not decide, so all of it counts the same
    if W.mean() < .004: return None
    Z = project(OUT, M, lambda d: (AWAY > 1.5) | ((AWAY > .5) & (d > 5))); w = composite(Z, W, True); k = w > 1e-5; return IDX[Z[0][k]], w[k]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); [ap.add_argument(x) for x in ("outdoor", "indoor", "transforms", "rooms", "out")]
    ap.add_argument("--n", type=int, default=200000); ap.add_argument("--views", type=int, default=1000); ap.add_argument("--np", type=int, default=24); ap.add_argument("--far", type=float, default=450)
    ap.add_argument("--gain", type=float, default=1); ap.add_argument("--power", type=float, default=1); ap.add_argument("--leave-out", default="", help="regex: photos not to use, e.g. those looking down")
    ap.add_argument("--seen", default="", help="keep what every splat adds to the pictures in this .npy; read instead of computed when it is there"); a = ap.parse_args(); t0 = time.time()
    import os; h, I, A = header(a.outdoor); n = len(A)
    if a.seen and os.path.exists(a.seen): tot = np.load(a.seen)
    else:
        J = json.load(open(a.rooms)); t = np.radians(J.get("turn", 0)); Rt = np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1.]]); rooms = J["rooms"]; every = rooms + J.get("others", [])
        S = splats(a.indoor); k = (box_distance(S[0] @ Rt.T, rooms) < .6) & (S[3] > .05); IN = tuple(x[k] for x in S); S = splats(a.outdoor); Q = S[0] @ Rt.T; d = box_distance(Q, every)
        mid = np.array(rooms, float).mean(0); mid = mid.reshape(3, 2).mean(1); k = (d > .5) & (S[3] > .02) & (np.linalg.norm(Q - mid, axis=1) < a.far) & (box_distance(Q, J.get("skip", [])) > 0)
        OUT = tuple(x[k] for x in S); IDX = np.flatnonzero(k); AWAY = d[k]; fr = [f for f in json.load(open(a.transforms))["frames"] if not (a.leave_out and re.search(a.leave_out, f["file_path"]))]
        fr.sort(key=lambda f: (f["file_path"].split("/")[-1], f["file_path"])); fr = fr[::max(1, len(fr) // a.views)]; print(f"{len(IN[0])} indoor splats, {len(IDX)} outdoor ones, {len(fr)} views", flush=True)
        tot = np.zeros(n, np.float32); seen = 0
        with mp.get_context("fork").Pool(a.np) as p:
            for i, r in enumerate(p.imap_unordered(view, [np.array(f["transform_matrix"]) for f in fr])):
                if r is not None: tot[r[0]] += r[1]; seen += 1
                if i % 200 == 199: print(i + 1, f"{time.time() - t0:.0f} s", flush=True)
        print(seen, "views show a window"); a.seen and np.save(a.seen, tot)
    N = min(a.n, int((tot > 0).sum())); assert N, "no outdoor splat is seen: check the boxes and the coordinates"; k = np.sort(np.argsort(-tot)[:N]); X = np.array(A[k])
    if (a.gain, a.power) != (1, 1):
        dc = [I[f"f_dc_{i}"] for i in range(3)]; c = np.clip(.5 + SH0 * X[:, dc], .03, None); X[:, dc] = (a.gain * c ** a.power - .5) / SH0; s = np.minimum(a.gain * a.power * c ** (a.power - 1), 3)
        r = [I[q] for q in I if q.startswith("f_rest_")]; m = len(r) // 3
        for i in range(3): X[:, r[i * m:(i + 1) * m]] *= s[:, i:i + 1]
    open(a.out, "wb").write(re.sub(rb"element vertex \d+", b"element vertex %d" % N, h) + X.astype(np.float32).tobytes()); print(f"{N} splats, {100 * tot[k].sum() / tot.sum():.1f} % of the view outside, {time.time() - t0:.0f} s")
