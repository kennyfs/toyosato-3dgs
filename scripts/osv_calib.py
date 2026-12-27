#!/usr/bin/env python3
"""Write the lens calibration of a DJI Osmo 360 .OSV as JSON for toyo.lens.load_rig / ViewRig(calib_json=...).
Usage: osv_calib.py FILE.OSV OUT.json
The calibration is per unit; render_views.py / frame_stats.py look for $T/raw/osv/<SEG>.calib.json next to <SEG>.OSV.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from toyo.osmo import read_calib  # noqa: E402

c = read_calib(sys.argv[1])
json.dump(c, open(sys.argv[2], "w"), indent=1)
for l in c["lenses"]:
    print(f"slot {l['slot']}: f {l['fx']:.1f}/{l['fy']:.1f}  c {l['cx']:.1f},{l['cy']:.1f}  k {[round(x, 5) for x in l['k']]}")
