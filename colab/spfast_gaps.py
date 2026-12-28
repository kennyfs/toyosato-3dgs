"""On the VM (through spfast_quiet.py): where the GPU waits in real training steps: spfast_gaps.py TAG CKPT.tar STEPS [FLAGS...]. nsys trace -> idle time by the kernel before and after the gap, and the longest API calls."""
import collections, glob, json, os, shutil, sqlite3, subprocess as sp, sys
t, ck, n, extra = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]; D = "/content/spfast/" + t; R = "/content/bench/run_gaps/A"; shutil.rmtree("/content/bench/run_gaps", ignore_errors=True); os.makedirs(R); shutil.copy(os.path.dirname(ck) + "/config.json", R); os.link(ck, R + "/A.tar"); o = "/content/bench/gaps"
import tarfile; s0 = json.load(tarfile.open(ck).extractfile("state.json"))["step"]
[os.remove(f) for f in glob.glob(o + ".*")]
r = sp.run(["timeout", "150", "nsys", "profile", "-t", "cuda", "--sample=none", "--cpuctxsw=none", "-f", "true", "-o", o, "--export=sqlite", D + "/spirula", "train", "--resume", R + "/A.tar", "--num-iterations", str(s0 + n), "--steps-per-save", "-1", "--eval-lpips", "0", "--save-full-checkpoint", "0", "--lang", "en", *extra], env=dict(os.environ, LD_LIBRARY_PATH=D + ":/usr/lib64-nvidia"), capture_output=True, text=True); print("rc", r.returncode, r.stderr[-300:] if r.returncode else "")
db = sqlite3.connect(o + ".sqlite"); q = lambda s: db.execute(s).fetchall(); S = dict(q("select id, value from StringIds"))
T = {x[0] for x in q("select name from sqlite_master where type='table'")}; E = [(a, b, S.get(k, "?")) for a, b, k in q("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL")]
if "CUPTI_ACTIVITY_KIND_MEMCPY" in T: E += [(a, b, f"[copy {'?HD H'.split()[0] if 0 else k} {z / 1e6:.1f} MB]" if z > 1e5 else f"[copy {k} small]") for a, b, k, z in q("select start, end, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY")]
if "CUPTI_ACTIVITY_KIND_MEMSET" in T: E += [(a, b, "[memset]") for a, b in q("select start, end from CUPTI_ACTIVITY_KIND_MEMSET")]
E.sort(); opt = [i for i, e in enumerate(E) if e[2].startswith(("fused_projection_bwd_optimizer", "fused_optim_3dgs_geometry"))]; cut = opt[len(opt) // 3:]; steps = len(cut) - 1; E = E[cut[0]:cut[-1]]; t0, t1 = E[0][0], E[-1][1]
gap = collections.Counter(); cnt = collections.Counter(); end = E[0][1]; prev = E[0][2]; idle = 0
for a, b, k in E[1:]:
    if a > end: g = a - end; idle += g; gap[prev, k] += g; cnt[prev, k] += 1
    if b > end: end, prev = b, k
print(f"{steps} steps, {(t1 - t0) / 1e6 / steps:.1f} ms a step under nsys, GPU idle {idle / 1e6 / steps:.2f} ms a step, {len(E) // steps} operations a step")
for (p, k), g in gap.most_common(28): print(f"  {g / 1e6 / steps:7.3f} ms a step  {cnt[p, k] / steps:5.1f} x  {p[:44]:44s} -> {k[:44]}")
A = q(f"select nameId, count(*), sum(end - start) from CUPTI_ACTIVITY_KIND_RUNTIME where start > {t0} and end < {t1} group by nameId order by 3 desc limit 12"); print("API calls:"); [print(f"  {S.get(k, '?')[:40]:40s} {c / steps:7.1f} x {d / 1e6 / steps:8.3f} ms a step") for k, c, d in A]
kind = collections.Counter(); [kind.update({(k if k.startswith("[") else "kernels"): b - a}) for a, b, k in E]; print("busy, ms a step:", ", ".join(f"{k} {v / 1e6 / steps:.2f}" for k, v in kind.most_common(8)))
