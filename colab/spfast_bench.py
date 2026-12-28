"""Speed test of Spirula builds on a Colab L4 (run there, nothing else on the GPU): every build goes on from the same checkpoint for the same steps, densification as in the run.
spfast_bench.py CKPT.tar STEPS TAG[:ENV=VAL,...][:--flag value ...] ...     TAG = "vk" (the Vulkan build) or a folder /content/spfast/TAG with spirula + libcudart.so.12
Env PROFILE=1: per-kernel table (SS_PROFILE; slower, for shares), REPEAT (1). Prints ms per step and per picture of the steps after the first WARM (100); full logs /content/bench/NAME.log."""
import json, os, re, shutil, subprocess as sp, sys, tarfile, time
ck, steps, tags = sys.argv[1], int(sys.argv[2]), sys.argv[3:]; E = os.environ; WARM = int(E.get("WARM", 100)); os.makedirs("/content/bench", exist_ok=True)
run = os.path.dirname(ck); cfg = json.load(open(run + "/config.json")); at = json.load(tarfile.open(ck).extractfile("state.json")); at = int(at.get("step", at.get("cur_step", 0))); print("checkpoint at step", at, flush=True)
for rep in range(int(E.get("REPEAT", 1))):
    for t in tags:
        p = t.split(":"); n = p[0]; env = dict(E, LD_LIBRARY_PATH="/usr/lib64-nvidia:" + E.get("LD_LIBRARY_PATH", ""), XDG_RUNTIME_DIR="/tmp"); fl = []
        for q in p[1:]: fl += q.split() if q.startswith("--") else []; q.startswith("--") or env.update(x.split("=", 1) for x in q.split(",") if x)
        if E.get("PROFILE") == "1": env["SS_PROFILE"] = "1"
        B = "/content/spirula/src/build_vulkan/spirula" if n == "vk" else f"/content/spfast/{n}/spirula"; n != "vk" and env.update(LD_LIBRARY_PATH=f"/content/spfast/{n}:" + env["LD_LIBRARY_PATH"])
        o = f"/content/bench/run_{n}"; shutil.rmtree(o, ignore_errors=True); os.makedirs(o); d = o + "/" + os.path.basename(run); os.makedirs(d); shutil.copy(run + "/config.json", d); os.link(ck, d + "/" + os.path.basename(ck)); name = re.sub(r"[^\w=]+", "_", t) + (f"_{rep}" if rep else "") + ("_prof" if E.get("PROFILE") == "1" else ""); log = f"/content/bench/{name}.log"
        c = [B, "train", "--resume", d + "/" + os.path.basename(ck), "--num-iterations", str(at + steps), "--steps-per-save", "-1", "--eval-lpips", "0", "--save-full-checkpoint", "0", *fl, "--lang", "en"]
        t0 = time.time(); smi = sp.Popen("nvidia-smi --query-gpu=utilization.gpu,memory.used,clocks.sm,power.draw --format=csv,noheader,nounits -l 2", shell=True, stdout=sp.PIPE, text=True, start_new_session=True); r = sp.run(c, env=env, stdout=open(log, "w"), stderr=sp.STDOUT); os.killpg(smi.pid, 15); u = [list(map(float, l.split(","))) for l in smi.stdout.read().splitlines() if l.count(",") == 3]; u = u[len(u) // 3:] or [[0] * 4]
        L = [(int(a), int(h) * 3600 + int(m) * 60 + float(s), x) for a, h, m, s, x in re.findall(r"step\s+(\d+)/\d+.*?elapsed (\d+):(\d+):([\d.]+).*?psnr=([\d.]+)", open(log, errors="replace").read())]; L2 = [x for x in L if x[0] >= at + WARM]
        k = json.load(open(run + "/config.json")).get("max_batch_per_epoch", 800); m = re.search(r"Cameras: (\d+)", open(log, errors="replace").read()); cams = int(m[1]) if m else 0
        ms = (L2[-1][1] - L2[0][1]) / (L2[-1][0] - L2[0][0]) * 1e3 if len(L2) > 1 else float("nan"); print(f"{name:40s} rc {r.returncode} {ms:8.2f} ms/step  ({max(1, cams // k)} pictures per step -> {ms / max(1, cams // k):6.2f} ms/picture)  psnr {L[-1][2] if L else '-'}  gpu {sum(x[0] for x in u) / len(u):.0f}% mem {max(x[1] for x in u):.0f} MiB sm {sum(x[2] for x in u) / len(u):.0f} MHz {sum(x[3] for x in u) / len(u):.0f} W  total {time.time() - t0:.0f} s", flush=True)
print("BENCH_DONE", flush=True)
