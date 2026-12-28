"""On the VM: the same photos in the same order with parts of a build switched off: does each step's loss stay the same?
spfast_steps.py CKPT.tar STEPS TAG[:ENV=VAL,...] ...     The first is the reference; "=" as a last argument repeats the reference, which gives the noise of the order of the additions. Needs a build with SS_DATA_SEED and SS_STEP_LOG.
Prints for every variant, in blocks of steps, the rms relative difference and the mean relative difference (bias) of rgb_loss, and the dead splats at refine steps. EXTRA = more flags."""
import json, os, re, shutil, subprocess as sp, sys, tarfile, numpy as np
ck, steps, tags = sys.argv[1], int(sys.argv[2]), sys.argv[3:]; E = os.environ; run = os.path.dirname(ck); at = json.load(tarfile.open(ck).extractfile("state.json")); at = int(at.get("step", at.get("cur_step", 0))); R = {}
if tags[-1] == "=": tags[-1] = tags[0]
for i, t in enumerate(tags):
    p = t.split(":"); n = p[0]; env = dict(E, LD_LIBRARY_PATH=f"/content/spfast/{n}:/usr/lib64-nvidia", XDG_RUNTIME_DIR="/tmp", SS_DATA_SEED="7", SS_STEP_LOG="1"); [env.update([x.split("=", 1)]) for q in p[1:] for x in q.split(",") if x]
    o = f"/content/bench/steps_{i}"; d = o + "/" + os.path.basename(run); shutil.rmtree(o, ignore_errors=True); os.makedirs(d); shutil.copy(run + "/config.json", d); os.link(ck, d + "/" + os.path.basename(ck)); log = f"/content/bench/steps_{i}.log"
    r = sp.run([f"/content/spfast/{n}/spirula", "train", "--resume", d + "/" + os.path.basename(ck), "--num-iterations", str(at + steps), "--steps-per-save", "-1", "--eval-lpips", "0", "--save-full-checkpoint", "0", *E.get("EXTRA", "").split(), "--lang", "en"], env=env, stdout=open(log, "w"), stderr=sp.STDOUT)
    x = {int(a): dict((k, float(v)) for k, v in re.findall(r"(\w+) ([-\d.e+]+)", b)) for a, b in re.findall(r"STEPLOG (\d+)(.*)", open(log, errors="replace").read())}; R[i] = x; shutil.rmtree(o, ignore_errors=True)
    s = sorted(set(x) & set(R[0])); a = np.array([x[k]["rgb_loss"] for k in s]); b = np.array([R[0][k]["rgb_loss"] for k in s]); q = a / b - 1; m = max(1, len(s) // 4)
    print(f"{t:44s} rc {r.returncode} steps {len(s)}  rms " + " ".join(f"{np.sqrt((q[j:j + m] ** 2).mean()):.1e}" for j in range(0, len(q) - m + 1, m)) + "  mean " + " ".join(f"{q[j:j + m].mean():+.1e}" for j in range(0, len(q) - m + 1, m)) + "  first " + " ".join(f"{v:+.0e}" for v in q[:4]) + "  dead " + " ".join(str(int(x[k]["num_dead"])) for k in s if x[k].get("num_dead", 0) and k % 100 == 0)[:60], flush=True)
print("STEPS_DONE")
