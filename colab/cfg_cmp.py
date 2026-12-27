#!/usr/bin/env python3
"""Compare the settings a Spirula run really uses with those of a good run of the same kind.
cfg_cmp.py REF NEW     REF: ref_configs/{exterior,interior,library}.json (2026-12-26: Ef, Te, Lf; exterior.json was put together from Lf's file and
Ef's recorded differences) or another run's config.json; NEW: runs/ARM/config.json, which Spirula writes at the start. Every line printed must be a change you meant."""
import json, sys
SKIP = {"data", "output_dir_name", "output_dir_prefix"}      # names and paths
def flat(d, p=""):
    r = {}
    for k, v in d.items(): r.update(flat(v, p + k + ".") if isinstance(v, dict) else {p + k: v})
    return r
def diff(ref, new):
    a, b = flat(json.load(open(ref))), flat(json.load(open(new))); return [(k, a.get(k, "(absent)"), b.get(k, "(absent)")) for k in sorted(set(a) | set(b)) if k not in SKIP and a.get(k, "(absent)") != b.get(k, "(absent)")]
if __name__ == "__main__":
    D = diff(*sys.argv[1:3]); [print(f"{k}: {x} -> {y}") for k, x, y in D]; print(len(D), "settings differ from", sys.argv[1])
