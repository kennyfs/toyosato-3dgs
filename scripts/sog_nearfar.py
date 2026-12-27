"""Re-split the viewer models before SOG encoding, so that far floaters do not coarsen the positions near the path.
SOG stores a position per axis as 16 bits of sign(x) ln(|x| + 1) between the part's min and max: one step is about
(|x| + 1) * (log range) / 65535. The first SOG parts kept everything within 2000 m, so a part of the old library spanned
y -173..+293 m and its step at the library (y about -61) was 1 cm: splats snapped to planes 1 cm apart, seen as dark
stripes about 2 cm apart on the framed photos. Here each model is cut into
  near: inside the box of its training cameras + MARGIN m (exterior 60, interiors 25), k-d split into <= $PART (750000) splats;
  far : the rest, its own part(s) (steps there are large in metres but tiny at the distance they are seen from).
Nothing is dropped. Writes DIR/in/TAG_n{i}.ply, TAG_f{i}.ply and TAG.json [{file, n, min, max, near}]; then sog_recenter.py DIR, colab/sog_enc.sh.
Usage: sog_nearfar.py DIR TAG=MODEL.ply,TRANSFORMS.json,MARGIN [...]"""
import json, math, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from gs_xform import read_ply, write_ply  # noqa: E402
OUT = sys.argv[1].rstrip("/") + "/in/"; os.makedirs(OUT, exist_ok=True)
def step_cm(P):  # SOG position step (cm) at the median splat, per axis
    n = np.sign(P) * np.log1p(np.abs(P)); r = n.max(0) - n.min(0); return (np.abs(np.median(P, 0)) + 1) * r / 65535 * 100
for arg in sys.argv[2:]:
    tag, rest = arg.split("=", 1); src, tf, margin = rest.rsplit(",", 2); margin = float(margin)
    C = np.array([np.array(f["transform_matrix"])[:3, 3] for f in json.load(open(tf))["frames"]])
    lo, hi = C.min(0) - margin, C.max(0) + margin
    hd, names, A = read_ply(src); P = A[:, :3]
    near = np.all((P >= lo) & (P <= hi), 1); out = []
    for kind, sel in (("n", near), ("f", ~near)):
        B = A[sel]
        if not len(B): continue
        k = max(1, math.ceil(len(B) / int(os.environ.get("PART", 750000)))); tmp = OUT + f"{tag}_{kind}.ply"; write_ply(tmp, hd, B)
        if k == 1: os.replace(tmp, OUT + f"{tag}_{kind}0.ply"); files = [f"{tag}_{kind}0.ply"]
        else:
            r = subprocess.run([sys.executable, HERE + "/ply_split.py", tmp, str(k), OUT + f"{tag}_{kind}"], capture_output=True, text=True)
            if r.returncode: sys.exit(f"ply_split failed for {tag} {kind}: {r.stderr[-500:]}")
            os.remove(tmp); os.remove(OUT + f"{tag}_{kind}.json")
            for i in range(k): os.replace(OUT + f"{tag}_{kind}_{i}.ply", OUT + f"{tag}_{kind}{i}.ply")
            files = [f"{tag}_{kind}{i}.ply" for i in range(k)]
        for fn in files:
            _, _, Q = read_ply(OUT + fn); s = step_cm(Q[:, :3])
            out.append({"file": fn, "n": int(len(Q)), "min": np.percentile(Q[:, :3], 0.5, 0).round(3).tolist(), "max": np.percentile(Q[:, :3], 99.5, 0).round(3).tolist(), "near": kind != "f"})
            print(f"{tag} {fn}: {len(Q)} splats, SOG step at median cm x {s[0]:.3f} y {s[1]:.3f} z {s[2]:.3f}", flush=True)
    json.dump(out, open(OUT + f"{tag}.json", "w"), indent=0)
    print(f"{tag}: near {int(near.sum())} far {int((~near).sum())} (box {lo.round(0).tolist()} .. {hi.round(0).tolist()})", flush=True)
