#!/usr/bin/env python3
"""Find the lead-in and lead-out of each clip: the seconds where the photographer handles the camera (pole pulled in,
talking to the lens, reaching for the first position), so that those frames can be cut as a whole. Person masks are not
enough there: a face or body that fills a view is detected only in part, and the pole is swung fast.
Rule (per clip, from the person detections of the selected frames, ROOT/inst/VIEW/<SEG>_<FRAME>.jpg.json):
  person share of a view = area of all person instances / view area; excess = share - the clip's median for that view
  (so the photographer's usual place under the pole does not count). A frame is "handled" if any view's excess > --thr.
  Start: a chain of strong frames (excess > --strong, gaps <= --gap s, within the first --head s) from the clip's
  start, plus at most --weak_n handled frames that follow within --weak_gap s; everything up to there (+ --pad s) is cut.
  End: the same from the clip's end (within --tail s). Handled frames elsewhere are only reported; masks deal with them.
Usage: lead_trim.py ROOT OUT_JSON [--segs 009,010] [--thr 0.06] [--head 20] [--tail 15] [--strong 0.15] [--gap 4] [--weak_gap 4] [--weak_n 2] [--pad 0.7] [--fps 29.97]
       [--sheet DIR]   (one contact sheet per clip: head and tail frames in the most affected view, cut frames in red)
OUT_JSON: {seg: {"t0", "t1" (kept range, s), "f0", "f1" (kept frame range), "n_cut", "mid" (handled frames kept)}}
plus "_drop": "SEG:0-F,SEG:F-99999999,..." for export_scene.py --drop, and select_frames.py takes SEG:t0-t1.
"""
import argparse, json, os
import numpy as np, cv2

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("out")
ap.add_argument("--segs", default=""); ap.add_argument("--thr", type=float, default=0.06)
ap.add_argument("--head", type=float, default=20.0); ap.add_argument("--tail", type=float, default=15.0)
ap.add_argument("--gap", type=float, default=4.0); ap.add_argument("--strong", type=float, default=0.15); ap.add_argument("--weak_gap", type=float, default=4.0); ap.add_argument("--weak_n", type=int, default=2)
ap.add_argument("--pad", type=float, default=0.7); ap.add_argument("--fps", type=float, default=30000 / 1001)
ap.add_argument("--sheet", default="")
a = ap.parse_args()
views = sorted(v for v in os.listdir(os.path.join(a.root, "inst")) if os.path.isdir(os.path.join(a.root, "inst", v)))
size = {}
def share(v, name):
    p = os.path.join(a.root, "inst", v, name + ".json")
    if not os.path.exists(p): return np.nan
    if v not in size:
        im = cv2.imread(os.path.join(a.root, "images", v, name)); size[v] = im.shape[0] * im.shape[1]
    J = json.load(open(p)); s = 0.0
    for polys in J.get("polys", []):
        s += sum(cv2.contourArea(np.array(c, np.int32).reshape(-1, 1, 2)) for c in polys if len(c) >= 3)
    return s / size[v]

names = sorted(os.listdir(os.path.join(a.root, "images", views[0])))
segs = sorted({n[:3] for n in names}); segs = [s for s in segs if not a.segs or s in a.segs.split(",")]
out, drop = {}, []
for seg in segs:
    fr = [n for n in names if n.startswith(seg + "_")]; t = np.array([int(n[4:10]) for n in fr]) / a.fps
    S = np.array([[share(v, n) for v in views] for n in fr])           # frames x views
    if np.isnan(S).all(): print(seg, "no detections: skipped"); continue
    ex = S - np.nanmedian(S, 0); worst = np.nanmax(ex, 1); bad = worst > a.thr
    # a lead-in is a chain of STRONG frames (excess > --strong: a face or body filling a view) from the clip's start
    # with gaps <= --gap s, extended by at most --weak_n weak frames (excess > --thr: an arm still in view) that follow
    # within --weak_gap s. Weak frames never start a cut and prolong it only that far: in window clips the body shows a
    # little in side views all the time, and a passer-by or a reflection in a glass door later is not a lead-in.
    def chain(order, edge, lim):
        m = np.zeros(len(t), bool); last = edge; end = None
        for i in order:
            if abs(t[i] - last) > a.gap or abs(t[i] - edge) > lim: break
            if worst[i] > a.strong: m[i] = True; last = t[i]; end = i
        if end is None: return m
        last = t[end]; n = 0; first = None
        for i in order[list(order).index(end) + 1:]:
            if abs(t[i] - last) > a.weak_gap or n >= a.weak_n: break
            if bad[i]: m[i] = True; last = t[i]; n += 1; first = i
        if first is not None:                      # frames between the chain and its last weak frame go too: a close-up
            lo, hi = sorted((end, first)); m[lo:hi + 1] = True   # that the detector missed completely sits there
        return m
    head = chain(list(range(len(t))), t[0], a.head); tail = chain(list(range(len(t) - 1, -1, -1)), t[-1], a.tail)
    t0 = t[np.where(head)[0][-1]] + a.pad if head.any() else t[0] - 1e-3
    t1 = t[np.where(tail)[0][0]] - a.pad if tail.any() else t[-1] + 1e-3
    keep = (t > t0) & (t < t1); mid = [fr[i] for i in np.where(bad & keep)[0]]
    f0, f1 = int(fr[np.argmax(keep)][4:10]), int(fr[len(fr) - 1 - np.argmax(keep[::-1])][4:10])
    out[seg] = {"t0": round(float(max(t0, 0)), 2), "t1": round(float(t1), 2), "f0": f0, "f1": f1, "n_cut": int((~keep).sum()),
                "mid": mid, "undetected": int(np.isnan(S).any(1).sum())}
    if f0 > 0: drop.append(f"{seg}:0-{f0 - 1}")
    drop.append(f"{seg}:{f1 + 1}-99999999")
    flag = " CHECK: handled up to the window edge" if (head.any() and t0 > t[0] + a.head - 2) or (tail.any() and t1 < t[-1] - a.tail + 2) else ""
    print(f"{seg}: keep {max(t0, 0):6.1f}-{t1:6.1f} s of {t[-1]:6.1f}, cut {int((~keep).sum())} of {len(fr)} frames, "
          f"handled frames kept in the middle {len(mid)}, without detection {out[seg]['undetected']}{flag}")
    if a.sheet:
        os.makedirs(a.sheet, exist_ok=True)
        idx = [i for i in range(len(fr)) if t[i] < t[0] + a.head or t[i] > t[-1] - a.tail]
        vb = views[int(np.nanargmax(np.nanmax(np.where(np.isnan(ex), -1, ex)[idx], 0)))]   # most affected view
        cells = []
        for i in idx:
            row = []
            for v in dict.fromkeys([vb, "L1C" if "L1C" in views else views[0]]):
                im = cv2.resize(cv2.imread(os.path.join(a.root, "images", v, fr[i])), (180, 180), interpolation=cv2.INTER_AREA)
                col = (0, 200, 0) if keep[i] else (0, 0, 255)
                cv2.rectangle(im, (0, 0), (179, 179), col, 5)
                cv2.putText(im, f"{t[i]:.1f}s {v} {0 if np.isnan(worst[i]) else worst[i]:.2f}", (6, 20), 0, 0.42, (0, 255, 255), 1)
                row.append(im)
            cells.append(np.vstack(row))
        W = 11; rows = [np.hstack(cells[k:k + W] + [np.zeros_like(cells[0])] * (W - len(cells[k:k + W]))) for k in range(0, len(cells), W)]
        cv2.imwrite(os.path.join(a.sheet, f"{seg}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
out["_drop"] = ",".join(drop)
json.dump(out, open(a.out, "w"), indent=1)
