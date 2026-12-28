"""New lists for a packed scene whose models stay as they are: the first list then takes the clusters that fill >= PX pixels together (colab/pvs_sum.py). toyosato: 6, outdoors (cell 0) 8.
usage: vis_lists.py SCENE.json DIR PVS_DIR OUT.json PX [CELL=PX ...]    SCENE.json: one scene as vis_swap.py writes it; writes DIR/scenes/<list name>s.vis and OUT.json"""
import json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vis_pack import lists  # noqa: E402
if __name__ == "__main__":
    s = json.load(open(sys.argv[1])); d, pvs, out = sys.argv[2:5]; PX = float(sys.argv[5]); own = {c: float(v) for c, v in (x.split("=") for x in sys.argv[6:])}; L = {}
    for c, u in s["vis"]["lists"].items():
        px = own.get(c, PX)
        tag = re.sub("s$", "", os.path.basename(u)[1:-4]); z = np.load(f"{pvs}/pvs_{tag}.npz"); q = np.load(f"{pvs}/sum_{tag}.npz")["sums"]; assert q.shape == z["levels"].shape
        L[c] = f"scenes/{os.path.basename(u)[0]}{tag}s.vis"; n = lists(z, f"{d}/{L[c]}", q, px); print(L[c], round(n / 1e6, 2), "MB; mean splats a point: largest splat >= 1 px", int((z["levels"] >= 2).sum(1).mean() * 64), f"-> together >= {px:g} px", int((q >= 60 + 10 * np.log2(px)).sum(1).mean() * 64), flush=True)
    json.dump(dict(s, vis=dict(s["vis"], lists=L)), open(out, "w"), ensure_ascii=False)
