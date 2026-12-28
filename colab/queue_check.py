#!/usr/bin/env python3
"""Check training queue lines before anything starts: which settings will differ from the reference run, and did the line say so?
Line: NAME|STEPS|CAP|TAR|EXTRA FLAGS|MEANT     MEANT = the settings that are meant to differ from the reference, comma separated (num_iterations and cap_max always count as meant).
queue_check.py REF FILE|-   REF: exterior | interior | library (ref_configs/). Exit 1 and one line per surprise if a difference is not in MEANT, or a MEANT setting does not differ.
The settings are worked out from the flags: ref_configs/runner_default.json (what multi_ab.py starts without extra flags) + the line. multi_ab.py runs the same check and leaves a line with surprises out."""
import json, os, shlex, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from cfg_cmp import flat, SKIP
FREE = {"num_iterations", "cap_max", "steps_per_save"}
def value(old, words):
    if not words: return True
    if isinstance(old, bool): return words[0].lower() in ("1", "true", "yes", "on")
    v = [json.loads(w) if w.replace(".", "", 1).replace("-", "", 1).replace("e", "", 1).isdigit() else w for w in words]; return v[0] if len(v) == 1 else v
def predict(line, bg_flags=""):
    p = [x.strip() for x in line.split("|")]; c = flat(json.load(open(HERE + "/ref_configs/runner_default.json"))); w = ["--num-iterations", p[1], "--cap-max", p[2], *shlex.split(bg_flags), *(x for x in shlex.split(p[4] if len(p) > 4 else "") if x[0] not in "@%")]; bad = []; i = 0
    while i < len(w):
        k = w[i].lstrip("-").replace("-", "_"); j = i + 1
        while j < len(w) and not w[j].startswith("--"): j += 1
        if k not in c: bad.append(f"unknown setting --{k}")
        else: c[k] = value(c[k], w[i + 1:j])
        i = j
    return c, bad
def check(line, ref, bg_flags=""):
    p = [x.strip() for x in line.split("|")]; meant = {x.strip().lstrip("-").replace("-", "_") for x in (p[5] if len(p) > 5 else "").split(",") if x.strip()}; new, bad = predict(line, bg_flags); old = flat(json.load(open(f"{HERE}/ref_configs/{ref}.json")))
    D = {k: (old.get(k, "(absent)"), new.get(k, "(absent)")) for k in set(old) | set(new) if k not in SKIP and old.get(k, "(absent)") != new.get(k, "(absent)")}
    return D, bad + [f"not meant: {k}: {D[k][0]} -> {D[k][1]}" for k in sorted(D) if k not in meant | FREE] + [f"meant, but the same as the reference: {k}" for k in sorted(meant) if k not in D]
if __name__ == "__main__":
    ref, src = sys.argv[1:3]; fail = 0
    for l in (sys.stdin if src == "-" else open(src)).read().strip().splitlines():
        D, bad = check(l, ref, os.environ.get("BG_FLAGS", "")); print(l.split("|")[0], "HOLD" if bad else "ok", "| differs:", "; ".join(f"{k}: {a} -> {b}" for k, (a, b) in sorted(D.items())) or "nothing"); [print("   ", b) for b in bad]; fail |= bool(bad)
    sys.exit(fail)
