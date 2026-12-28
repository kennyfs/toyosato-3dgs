"""On the VM: the per-kernel tables of runs with SS_PROFILE side by side, ms per picture: spfast_prof.py PICTURES NAME.log ... [TOP]"""
import re, sys
pics = float(sys.argv[1]); a = sys.argv[2:]; top = int(a.pop()) if a[-1].isdigit() else 30; T = []
for f in a:
    x = open("/content/bench/" + re.sub(r"(?<=\d)[.](?=\d)", "_", f) + ("" if f.endswith(".log") else ".log"), errors="replace").read(); d = {}
    for l in x[x.find("GPU time by kernel"):].splitlines()[2:]:
        m = re.match(r"(.*?)\s+(\d+)\s+([\d.]+)\s+([\d.]+)(\s+[\d.]+)?\s*$", l)
        if l.startswith("[spirula"): break
        if m: k = m[1] if re.fullmatch(r"[\w:.]+", m[1]) and len(m[1]) > 1 else "(unnamed)"; d[k] = d.get(k, 0) + float(m[3])
    T.append(d)
K = sorted(set().union(*T), key=lambda k: -max(d.get(k, 0) for d in T))[:top]; print(" " * 58 + "".join(f"{f[:22]:>24s}" for f in a))
for k in K: print(f"{k[:57]:58s}" + "".join(f"{d.get(k, 0) / pics:24.3f}" for d in T))
print(f"{'total':58s}" + "".join(f"{sum(d.values()) / pics:24.3f}" for d in T))
