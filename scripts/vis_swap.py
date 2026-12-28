"""Give a scene of the viewer visibility lists, model by model: cells whose model already has lists (a packed scene, from scripts/vis_pack.py) are taken
from there, the others are packed here from colab/pvs_build.py's result.
usage: vis_swap.py SCENES.json SCENE_ID NEW_ID PACKED.json PACKED_ID OUT_DIR SOG_DIR PVS_DIR TAG=CELL ... [--prefix F]
SCENE_ID: the scene to follow (light, path, cells). TAG=CELL: the new models. Every other cell has to use the same V*.sog files in both scenes.
--prefix: start of the new files' names (default V). Lists and models belong together, so models that are packed again need new names: a browser may still hold the old ones.
Writes OUT_DIR/scenes/<prefix><TAG>* and OUT_DIR/NEW_ID.json; the files of the kept cells are not copied."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vis_pack import G, lists, part  # noqa: E402
def scene(f, i): j = json.load(open(f)); return next(x for x in (j if isinstance(j, list) else j["scenes"]) if x["id"] == i)
name = lambda q: os.path.basename(q["url"].split("?")[0])[:-4]
if __name__ == "__main__":
    args = sys.argv[1:]; X = "V"
    if "--prefix" in args: i = args.index("--prefix"); X = args[i + 1]; del args[i:i + 2]
    sj, sid, nid, pj, pid, out, sog, pvs, *tags = args; m, old = scene(sj, sid), scene(pj, pid); os.makedirs(out + "/scenes", exist_ok=True); new = {c: t for t, c in (x.split("=") for x in tags)}
    have = {name(q): q for q in old["parts"]}; info, jobs, L = [], [], {}
    for q in m["parts"]:
        c = str(q["cell"])
        if c in new: continue
        assert name(q) in have and have[name(q)]["n"] == q["n"] and have[name(q)]["m"] == q["m"], f"{name(q)}: not in the packed scene"
        info.append(dict(q, first=have[name(q)]["first"])); L[c] = old["vis"]["lists"][c]
    for c, tag in new.items():
        z = np.load(f"{pvs}/pvs_{tag}.npz"); first = 0; P = {name(q)[name(q).index(tag):]: q for q in m["parts"] if str(q["cell"]) == c}
        for n in [k[6:] for k in z.files if k.startswith("order_")]:
            od = z[f"order_{n}"][: int(z[f"nlive_{n}"])]; f = f"scenes/{X}{n}.sog"; assert 0 <= len(z[f"order_{n}"]) - P[n]["n"] < G, n;      # a packed part has lost its last few splats
            jobs.append((f"{sog}/{n}.sog", f"{out}/{f}", od, P.pop(n), first, f)); first += -(-len(od) // G)
        assert not P and first == z["levels"].shape[1], (tag, list(P), first, z["levels"].shape); L[c] = f"scenes/{X}{tag}.vis"; print(tag, "lists", round(lists(z, f"{out}/{L[c]}") / 1e6, 2), "MB", flush=True)
    with ProcessPoolExecutor(6) as ex:
        for j, r in zip(jobs, ex.map(part, [j[:3] for j in jobs])): q = dict(j[3], url=j[5], first=j[4]); was = q["n"]; r.pop("left_out"); q.update(r); info.append(q); print(q["url"], f"{was} -> {r['n']} splats, {r['bytes'] / 1e6:.2f} MB", flush=True)
    W = np.array(m["cells"]["toWorld"]).reshape(4, 4).T; a = np.radians(m["cells"]["angle"]); R = np.eye(4); R[:2, :2] = [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]; B = (R @ W).T.ravel().round(9)
    assert np.allclose(B, old["vis"]["toBuilding"], atol=1e-6), "the two scenes use different axes"
    json.dump(dict(m, id=nid, parts=info, vis=dict(G=G, **({"fine": True} if old["vis"].get("fine") or set(new) == set(L) else {}), lists=L, toBuilding=B.tolist())), open(f"{out}/{nid}.json", "w"), ensure_ascii=False); print(nid, len(info), "parts", sum(q["n"] for q in info), "splats", L)
