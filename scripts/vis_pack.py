"""Scene for the viewer's visibility renderer (viewer/vis.js) from a normal one: SOG parts with their splats in the order of colab/pvs_build.py (those that
matter nowhere left out; still valid SOG files that Spark can show) and one list file a model.
usage: vis_pack.py SCENES.json SCENE_ID NEW_ID NAME OUT_DIR SOG_DIR PVS_DIR TAG=CELL ...    writes OUT_DIR/scenes/* and OUT_DIR/NEW_ID.json"""
import json, os, struct, sys, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sog_io  # noqa: E402
G = 64
def morton(m, T):
    x = sog_io.decode(m, T)[0]; lo, hi = np.percentile(x, 1, 0), np.percentile(x, 99, 0); g = ((x - lo) / (hi - lo + 1e-9) * 1023).clip(0, 1023).astype(np.int64)
    return sum(((g[:, a] >> i) & 1) << (3 * i + a) for i in range(10) for a in range(3))
def part(a):
    src, dst, order = a; m, T = sog_io.read_raw(src); key = morton(m, T); cl = np.arange(len(order)) // G; order = order[np.lexsort((key[order], cl))]      # inside a cluster by place: smaller files
    n = m["count"]; rest = np.setdiff1d(np.arange(n), order)      # the images get only the kept ones
    m2 = dict(m, count=len(order)); T2 = {k: (v.reshape(-1, 4)[:n][order] if k in sog_io.PER else v) for k, v in T.items()}; sog_io.write(dst, m2, T2, width=1024)
    c, D = sog_io.read_raw(dst); x, y = sog_io.decode(m, T), sog_io.decode(c, D); assert all(np.array_equal(p[order], q) for p, q in zip(x, y) if p is not None), dst      # read back: the same splats
    return dict(n=len(order), left_out=len(rest), bytes=os.path.getsize(dst), palette=int(T["shN_centroids"].shape[0]) if "shN_centroids" in T else 0)
def lists(z, path, sums=None, px=6):
    # Two bit planes a point: clusters that fill >= px pixels together (sums: colab/pvs_sum.py; without them: with a splat of >= 1 px), and those with a splat of >= 0.03 px (all that is not hidden). Each is stored as the difference from what its neighbours one
    # step back in i, j, k say (majority of three; else the first there is of k, j, i).
    L, lev = z["points"].astype(np.int16), z["levels"]; pk = np.concatenate([np.packbits(lev >= 2 if sums is None else sums >= 60 + 10 * np.log2(px), axis=1), np.packbits(lev >= 1, axis=1)], 1); dl = pk.copy(); ix = {tuple(x): i for i, x in enumerate(L.tolist())}
    for i, x in enumerate(L.tolist()):
        nb = [o for d in (2, 1, 0) if (o := ix.get(tuple(v - (k == d) for k, v in enumerate(x)))) is not None]; assert all(o < i for o in nb)
        if len(nb) == 3: a, b, c = pk[nb]; dl[i] ^= (a & b) | (a & c) | (b & c)
        elif nb: dl[i] ^= pk[nb[0]]
    h = json.dumps(dict(g=G, clusters=int(lev.shape[1]), points=len(L), step=[float(v) for v in z["step"]], px=[1 if sums is None else px, 0.03])).encode(); b = struct.pack("<I", len(h)) + h + zlib.compress(L.tobytes() + dl.tobytes(), 9); open(path, "wb").write(b); return len(b)
if __name__ == "__main__":
    sj, sid, nid, name, out, sog, pvs, *tags = sys.argv[1:]; m = next(x for x in json.load(open(sj)) if x["id"] == sid); os.makedirs(out + "/scenes", exist_ok=True); jobs, info, L = [], [], {}
    for t in tags:
        tag, cell = t.split("="); z = np.load(f"{pvs}/pvs_{tag}.npz"); first = 0
        for q in m["parts"]:
            n = os.path.basename(q["url"].split("?")[0])[:-4]
            if not n.startswith(tag + "_"): continue
            od = z[f"order_{n}"][: int(z[f"nlive_{n}"])]; f = f"scenes/V{n}.sog"; jobs.append((f"{sog}/{n}.sog", f"{out}/{f}", od)); info.append(dict(q, url=f, first=first)); first += -(-len(od) // G)
        assert first == z["levels"].shape[1], (tag, first, z["levels"].shape); L[cell] = f"scenes/V{tag}.vis"; print(tag, "lists", round(lists(z, f"{out}/{L[cell]}") / 1e6, 2), "MB", flush=True)
    assert len(info) == len(m["parts"]), "parts of the scene without lists"
    with ProcessPoolExecutor(6) as ex:
        for q, r in zip(info, ex.map(part, jobs)): old = q["n"]; q.update(r); q.pop("left_out"); print(q["url"], f"{old} -> {r['n']} splats, {r['bytes'] / 1e6:.2f} MB", flush=True)
    W = np.array(m["cells"]["toWorld"]).reshape(4, 4).T; a = np.radians(m["cells"]["angle"]); R = np.eye(4); R[:2, :2] = [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
    m2 = dict(m, id=nid, name=name, parts=info, vis=dict(G=G, fine=True, lists=L, toBuilding=(R @ W).T.ravel().round(9).tolist())); m2["bytes"] = sum(q["bytes"] for q in info) + sum(os.path.getsize(f"{out}/{f}") for f in L.values())
    json.dump(m2, open(f"{out}/{nid}.json", "w")); print(nid, round(m2["bytes"] / 1e6, 1), "MB (was", round(m["bytes"] / 1e6, 1), "MB)")
