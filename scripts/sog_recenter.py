"""Move every part of DIR/in (sog_nearfar.py) so that its median splat sits at the origin before SOG encoding: SOG's
log-encoded 16-bit positions are finest near 0, so the step then depends on the distance from the part's own centre, not
from the scene origin (exterior parts that straddle x = 0: 0.4-0.75 cm -> about 0.2 cm). The viewer puts the part back
with its matrix (scenes.json part "m" = viewer-from-merged x translate(centre)). Positions only (SH, rotations, scales
are translation invariant). Writes DIR/rc/FILE.ply and adds "c" (the centre) to the entries of DIR/in/TAG.json.
Usage: sog_recenter.py DIR [TAG ...]   (default: all tags)"""
import json, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from gs_xform import read_ply, write_ply  # noqa: E402
S = sys.argv[1].rstrip("/") + "/"; os.makedirs(S + "rc", exist_ok=True)
def step_cm(P):
    n = np.sign(P) * np.log1p(np.abs(P)); r = n.max(0) - n.min(0); d = np.median(np.abs(P), 0); return (d + 1) * r / 65535 * 100
for js in [S + f"in/{t}.json" for t in sys.argv[2:]] or sorted(glob.glob(S + "in/*.json")):   # arguments: tags
    E = json.load(open(js))
    for e in E:
        hd, names, A = read_ply(S + "in/" + e["file"]); c = np.round(np.median(A[:, :3], 0), 1)
        before = step_cm(A[:, :3]); A = A.copy(); A[:, :3] -= c; after = step_cm(A[:, :3])
        write_ply(S + "rc/" + e["file"], hd, A); e["c"] = c.tolist()
        print(f"{e['file']:16s} centre {c.tolist()}  step cm {before.round(3).tolist()} -> {after.round(3).tolist()}", flush=True)
    json.dump(E, open(js, "w"), indent=0)
