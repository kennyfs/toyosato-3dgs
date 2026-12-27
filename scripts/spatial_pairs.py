#!/usr/bin/env python3
"""Second-pass image pairs from known camera positions: for every image, the nearest images of OTHER clips (or of the
same clip far away in time) that stand close by and look in a similar direction. Sequential matching ties a clip to
itself and retrieval adds only a few cross-clip pairs, so parallel passes through the same corridor (two lanes, another
height) can stay almost unconnected and drift or stretch against each other; these pairs tie them together.
Usage: spatial_pairs.py SCENE_DIR OUT.txt [--radius 3] [--k 8] [--angle 45] [--min_gap 300] [--names NAMES.txt]
       [--wide KEYS.json --wide_radius 12 --wide_k 30]
SCENE_DIR: export_scene.py output (poses in metres). --names: image names present in the database (others are skipped).
--wide: JSON list of frame keys (SEG_FRAME) whose positions are doubtful: they get a larger radius and more partners.
"""
import argparse, json, numpy as np
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('out')
ap.add_argument('--radius', type=float, default=3.0); ap.add_argument('--k', type=int, default=8); ap.add_argument('--angle', type=float, default=45.0)
ap.add_argument('--min_gap', type=int, default=300, help='same clip: only pairs at least this many source frames apart')
ap.add_argument('--names', default=''); ap.add_argument('--wide', default=''); ap.add_argument('--wide_radius', type=float, default=12.0); ap.add_argument('--wide_k', type=int, default=30)
a = ap.parse_args()
sc = json.load(open(a.scene + '/scene.json')); ok = set(open(a.names).read().split()) if a.names else None
wide = set(json.load(open(a.wide))) if a.wide else set()
N, C, D, S, F, K = [], [], [], [], [], []
for f in sc['frames']:
    if ok is not None and f['image'] not in ok: continue
    w = np.array(f['w2c']); R = w[:3, :3]
    N.append(f['image']); C.append(-R.T @ w[:3, 3]); D.append(R.T @ np.array([0, 0, 1.0])); S.append(f['frame_key'][:3]); F.append(int(f['frame_key'][4:])); K.append(f['frame_key'])
C = np.array(C); D = np.array(D); S = np.array(S); F = np.array(F); tree = cKDTree(C); cosa = np.cos(np.radians(a.angle)); pairs = set()
for i in range(len(N)):
    w_ = K[i] in wide; r = a.wide_radius if w_ else a.radius; k = a.wide_k if w_ else a.k
    J = np.array(tree.query_ball_point(C[i], r)); J = J[J != i]
    if not len(J): continue
    J = J[(D[J] @ D[i] > cosa) & ((S[J] != S[i]) | (np.abs(F[J] - F[i]) >= a.min_gap))]
    if not len(J): continue
    J = J[np.argsort(np.linalg.norm(C[J] - C[i], axis=1))]
    seen = {}; n = 0                                  # spread the k partners over clips: at most ceil(k/2) from one clip
    for j in J:
        if seen.get(S[j], 0) >= (k + 1) // 2: continue
        seen[S[j]] = seen.get(S[j], 0) + 1; pairs.add((N[i], N[j]) if N[i] < N[j] else (N[j], N[i])); n += 1
        if n >= k: break
open(a.out, 'w').writelines(f'{x} {y}\n' for x, y in sorted(pairs))
cross = sum(x.split('/')[1][:3] != y.split('/')[1][:3] for x, y in pairs)
print(f'{a.out}: {len(pairs)} pairs ({cross} between clips, {len(pairs) - cross} within a clip >= {a.min_gap} frames apart) from {len(N)} images')
