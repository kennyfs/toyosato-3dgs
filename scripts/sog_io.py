"""Read SOG v2 files (splat-transform) into arrays and write them back with the splats in another order, without a second quantisation."""
import io, json, zipfile
import numpy as np
from PIL import Image
PER = ("means_l", "means_u", "quats", "scales", "sh0", "shN_labels")      # one texel a splat
def read_raw(path):      # meta, {name: H x W x 4 uint8}
    z = zipfile.ZipFile(path); m = json.loads(z.read("meta.json")); T = {}
    for n in z.namelist():
        if n.endswith(".webp"): T[n[:-5]] = np.array(Image.open(io.BytesIO(z.read(n))).convert("RGBA"))
    return m, T
def decode(m, T):      # xyz, quat wxyz, linear scales, opacity, dc colour, SH rest (n, k, 3)
    n = m["count"]; f = lambda k: T[k].reshape(-1, 4)[:n]
    q = (f("means_l")[:, :3].astype(np.float64) + 256.0 * f("means_u")[:, :3]) / 65535; lo, hi = np.array(m["means"]["mins"]), np.array(m["means"]["maxs"])
    v = lo + q * (hi - lo); xyz = np.sign(v) * np.expm1(np.abs(v))
    Q = f("quats"); c = (Q[:, :3] / 255.0 - 0.5) * np.sqrt(2); d = np.sqrt(np.clip(1 - (c ** 2).sum(1), 0, 1)); big = Q[:, 3].astype(int) - 252; quat = np.zeros((n, 4)); r = np.arange(n)
    for k, (i, j, l) in enumerate(((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))):
        s = big == k; quat[s, k] = d[s]; quat[s, i], quat[s, j], quat[s, l] = c[s, 0], c[s, 1], c[s, 2]
    cb = np.array(m["scales"]["codebook"]); sc = np.exp(cb[f("scales")[:, :3]]); c0 = np.array(m["sh0"]["codebook"]); dc = 0.5 + 0.28209479177387814 * c0[f("sh0")[:, :3]]; op = f("sh0")[:, 3] / 255.0
    sh = None
    if "shN" in m:
        K = {1: 3, 2: 8, 3: 15}[m["shN"]["bands"]]; lab = f("shN_labels")[:, 0].astype(int) + 256 * f("shN_labels")[:, 1].astype(int); C = T["shN_centroids"]; cs = np.array(m["shN"]["codebook"])
        pal = cs[C[:, :, :3].reshape(-1, 64, K, 3).reshape(-1, K, 3)]; sh = pal[lab]
    return xyz, quat, sc, op, dc, sh
def write(path, m, T, order=None, width=1024):
    """order: new position -> old index. Images get `width` columns (a multiple of the cluster size, so that a cluster stays in one row)."""
    n = m["count"]; order = np.arange(n) if order is None else np.asarray(order); assert len(order) == n
    h = -(-n // width); z = zipfile.ZipFile(path, "w", zipfile.ZIP_STORED)
    for k, a in T.items():
        if k in PER: b = np.zeros((h * width, 4), np.uint8); b[:, 3] = 255; b[:n] = a.reshape(-1, 4)[order]; a = b.reshape(h, width, 4)
        o = io.BytesIO(); Image.fromarray(a, "RGBA").save(o, "WEBP", lossless=True, exact=True, quality=100, method=4); z.writestr(k + ".webp", o.getvalue())
    z.writestr("meta.json", json.dumps(m)); z.close()
