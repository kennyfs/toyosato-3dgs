"""Several Spirula trainings on ONE Colab GPU, side by side as long as that raises the total speed (run by colab/multi_ab.sh).
Env: SET, REF (exterior | interior | library: the good run whose settings each arm is compared with, ref_configs/), JOBS (lines NAME|STEPS|CAP|TAR|EXTRA FLAGS; TAR = file name under drive/work/$SET/, or several joined by "+", e.g. photos+masks; the start points are $SITE/$SET/points_NAME.ply when that exists, else points.ply), BG_FLAGS, MAXP (0 = by GPU), HOLD_MIN (wait this long for more lines in
/content/queue.txt when the queue is empty). Each tar goes to its own folder and an arm starts as soon as its tar is there. Results: $SITE/${SET}_out/NAME/ on the workstation.
A line whose settings differ from REF in a way it does not declare (6th field, see queue_check.py) is not started. @TAG among the flags runs the build in /content/spfast/TAG (spfast_pkg.sh) instead of the Vulkan one; %FOLDER goes on from the checkpoint in that folder of the VM (config.json, run.json, scene_transform.json and the .tar of a run of the same name).
Names in /content/cancel.txt (one per line) are cancelled: a waiting line is dropped, a running training is ended by this program, which started it. A corrected line may use the same name again.
From the workstation: scripts/train_queue.sh."""
import os, re, sys, glob, json, time, shutil, subprocess as sp, threading, shlex
E = os.environ; SET, SITE, WS = E["SET"], E["SITE"], E["WS_SSH"]; W = "/content/multi"; B = "/content/spirula/src/build_vulkan/spirula"; os.makedirs(W, exist_ok=True); HOLD = int(E.get("HOLD_MIN", 30)) * 60; QUEUE = E.get("QUEUE", "/content/queue.txt")
def say(*a): print(f"[{time.strftime('%H:%M:%S', time.gmtime(time.time() + 8 * 3600))}] " + " ".join(map(str, a)), flush=True)
def sh(c): return sp.run(c, shell=True, capture_output=True, text=True, executable="/bin/bash")
gpu = sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits").stdout.strip().split(", "); vram = int(gpu[1]); MAXP = int(E.get("MAXP", 0)) or (1 if vram < 17000 else 2 if vram < 30000 else 3 if vram < 50000 else 5); say("GPU", gpu, "at most", MAXP, "side by side;", os.cpu_count(), "CPUs")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import queue_check
Q = []; seen = set(); held = set(); dropped = set(); CANCEL = E.get("CANCEL", "/content/cancel.txt"); ending = threading.Event(); tars = {}; run = {}; done = []; lock = threading.Lock()
def add(text):
    for l in text.strip().splitlines():
        p = [x.strip() for x in l.split("|")]
        if len(p) < 4 or p[0] in seen or l in held or l in dropped: continue
        bad = queue_check.check(l, E["REF"], E.get("BG_FLAGS", ""))[1] if E.get("REF") else []
        if bad: held.add(l); say("HELD", p[0], "not started, correct the line:", "; ".join(bad)); continue
        seen.add(p[0]); Q.append(dict(line=l, n=p[0], steps=int(p[1]), cap=int(p[2]), tar=p[3], tag=next((w[1:] for w in p[4].split() if w[0] == "@"), "") if len(p) > 4 else "", extra=" ".join(w for w in p[4].split() if w[0] not in "@%") if len(p) > 4 else "", ck=next((w[1:] for w in p[4].split() if w[0] == "%"), "") if len(p) > 4 else "")); tars.setdefault(p[3], None)
def cancel():      # only trainings of this queue, by their names
    if not os.path.exists(CANCEL): return
    names = open(CANCEL).read().split(); os.remove(CANCEL)
    if "QUEUE_END" in names: names.remove("QUEUE_END"); ending.set(); say("asked to end: no more waiting once the queue is empty")
    for n in names:
        w = next((j for j in Q if j["n"] == n), None); j = run.get(n)
        if w: Q.remove(w); dropped.add(w["line"]); seen.discard(n); say("CANCELLED", n, "(was waiting)")
        elif j and hasattr(j["p"], "terminate") and j["p"].poll() is None: j["cancelled"] = True; dropped.add(j["line"]); j["p"].terminate(); say("cancelling", n)
        else: say("cannot cancel", n + ": not a waiting or running training of this queue")
def fetcher():
    while True:
        t = next((k for k, v in tars.items() if v is None), None)
        if t is None: time.sleep(5); continue
        d = f"{W}/data_{t[:-4].replace('.tar+', '_')}"; os.makedirs(d, exist_ok=True)
        if os.path.exists(d + "/.ready"): tars[t] = d; say("data", t, "already here"); continue
        t0 = time.time(); r = sh(" && ".join(f"bash /content/code/colab/fetch.sh work/{SET}/{q} {W} && tar xf {W}/{q} -C {d} && rm {W}/{q}" for q in t.split("+"))); tars[t] = d if r.returncode == 0 else "failed"; r.returncode == 0 and open(d + "/.ready", "w").close(); say("data", t, "ready" if r.returncode == 0 else "FAILED " + r.stdout[-200:], f"{(time.time() - t0) / 60:.1f} min,", len(glob.glob(d + "/images*/*/*.*")), "photos")
def sync(): 
    for _ in range(5):
        if sh(f"rsync -a {WS}:{SITE}/{SET}/ {W}/set/").returncode == 0: return
        time.sleep(15)
def start(j):
    sync(); d = f"{W}/d_{j['n']}"; os.makedirs(d, exist_ok=True); src = tars[j["tar"]]
    if not os.path.exists(f"{W}/set/transforms_{j['n']}.json"): say("PROBLEM", j["n"], f"not started: no transforms_{j['n']}.json in {SET}"); return
    for x in sorted(y for y in os.listdir(src) if y.startswith(("images", "masks"))): os.path.lexists(f"{d}/{x}") or os.symlink(f"{src}/{x}", f"{d}/{x}")
    own = f"{W}/set/points_{j['n']}.ply"; shutil.copy(own if os.path.exists(own) else f"{W}/set/points.ply", d + "/points.ply"); say(j["n"], "start points from", os.path.basename(own if os.path.exists(own) else "points.ply")); T = json.load(open(f"{W}/set/transforms_{j['n']}.json")); "ply_file_path" in T or say("PROBLEM", j["n"], "transforms has no ply_file_path: added"); T["ply_file_path"] = "points.ply"; json.dump(T, open(d + "/transforms.json", "w")); j["o"] = f"{W}/out_{j['n']}"; os.makedirs(j["o"], exist_ok=True); j["t0"] = time.time()
    c = [f"/content/spfast/{j['tag']}/spirula" if j["tag"] else B, "train", "3dgs", "--data", d, "--data-format", "nerfstudio", "--output-dir-prefix", f"{W}/runs", "--output-dir-name", j["n"], "--num-iterations", str(j["steps"]), "--cap-max", str(j["cap"]), "--mask-mode", "segment_and_ignore", "--scene-center", "none", "--steps-per-save", E.get("SAVE_EVERY", "3600"), "--disable-viewer", "1", "--keep-viewer-alive", "0", *shlex.split(E.get("BG_FLAGS", "")), *shlex.split(j["extra"]), "--lang", "en"]
    if j.get("ck"):
        r = f"{W}/runs/{j['n']}"; shutil.rmtree(r, ignore_errors=True); shutil.copytree(j["ck"], r); c[2:3] = ["--resume", r]; say(j["n"], "goes on from", j["ck"], [f for f in os.listdir(r) if f.endswith(".tar")])
    j["log"] = f"/content/train_{j['n']}.log"; j["p"] = sp.Popen(c, stdout=open(j["log"], "w"), stderr=sp.STDOUT, env=dict(E, LD_LIBRARY_PATH=f"/content/spfast/{j['tag']}:/usr/lib64-nvidia") if j["tag"] else None); run[j["n"]] = j; say("start", j["n"], "build " + (j["tag"] or "vulkan"), j["extra"] or "(default)", f"{j['steps']} steps, cap {j['cap']}")
def step(j):
    L = glob.glob(f"{W}/d_{j['n']}/logs/train_*.log")
    if not L: return 0
    m = re.findall(r"step\s+(\d+)/", open(max(L, key=os.path.getmtime), errors="replace").read()[-6000:]); return int(m[-1]) if m else 0
ev = threading.Lock()
def seeds(j):      # said once: how the training started
    t = "".join(open(f, errors="replace").read(200000) for f in glob.glob(f"{W}/d_{j['n']}/logs/train_*.log")[-1:]); m = re.search(r"seed points: (\d+)", t)
    if m and not j.get("seeds"):
        ref = f"/content/code/colab/ref_configs/{E.get('REF', '')}.json"; c = f"{W}/runs/{j['n']}/config.json"
        if os.path.exists(c): shutil.copy(c, j["o"] + "/config.json")      # kept with the results
        if E.get("REF") and os.path.exists(ref) and os.path.exists(c): sys.path.insert(0, "/content/code/colab"); import cfg_cmp; say("settings of", j["n"], "against", E["REF"], "->", "; ".join(f"{k}: {x} -> {y}" for k, x, y in cfg_cmp.diff(ref, c)) or "the same")
        else: say("PROBLEM", j["n"], "settings not compared: set REF to exterior, interior or library (ref_configs), or run cfg_cmp.py by hand")
        bg = re.search(r'"background_mode": *"(\w+)"', open(c).read()) if os.path.exists(c) else None; sky = "segment" in " ".join(j["p"].args if hasattr(j["p"], "args") else []); say("PROBLEM" if sky and bg and bg[1] == "black" and E.get("INDOOR") != "1" else "ok", j["n"], "background", bg and bg[1], "(sky masks need --background-mode skybox outdoors)" if bg and bg[1] == "black" else "")
        j["seeds"] = m[1]; say("PROBLEM" if "drawn at random" in t else "ok", j["n"], "seed points", m[1], "RANDOM: the solved points were not read" if "drawn at random" in t else "")
def finish(j):
    if j.get("cancelled"): shutil.rmtree(f"{W}/runs/{j['n']}", ignore_errors=True); seen.discard(j["n"]); say("CANCELLED", j["n"], f"after {(time.time() - j['t0']) / 60:.0f} min, nothing sent back"); return
    rc = j["p"].returncode; n = j["n"]; say("trained", n, "rc", rc, f"{(time.time() - j['t0']) / 60:.0f} min"); f = f"{W}/runs/{n}/run.ply"; f = f if os.path.exists(f) else next(iter(sorted(glob.glob(f"{W}/runs/{n}/**/*.ply", recursive=True), key=os.path.getmtime)[::-1]), "")
    if not f or rc: say("PROBLEM", n, sh(f"tail -c 600 {j['log']}").stdout.replace("\n", " / "))
    if f:
        shutil.copy(f, j["o"] + "/run.ply"); k = glob.glob(f"{W}/runs/{n}/**/background.webp", recursive=True); k and shutil.copy(k[0], j["o"] + "/sky.webp"); d = f"{W}/d_{n}"
        with ev:
            for h, s in (("holdout", 4), ("trainview", 10)):
                r = sh(f"cd /content/code/colab && python eval_ply2.py {j['o']}/run.ply {W}/set/{h}_{n}.json {d} {j['o']}/eval_{'test' if h == 'holdout' else h}.json --save_dir {j['o']}/cmp_{'test' if h == 'holdout' else h} --save_every {s}"); say(n, h, (r.stdout.strip().splitlines() or ["EVAL FAILED " + r.stderr[-300:]])[-1])
        sh(f"mkdir -p /tmp/outdir/{SET}_out && rsync -a /tmp/outdir/{SET}_out {WS}:{SITE}/"); shutil.copy(j["log"], j["o"] + "/train.log")
        for _ in range(5):
            if sh(f"rsync -a {j['o']}/ {WS}:{SITE}/{SET}_out/{n}/").returncode == 0: say("PUSHED_WS", n); break
            time.sleep(20)
    done.append(n)
class Pid:      # a training started by an earlier queue
    def __init__(s, p): s.pid, s.returncode = p, None
    def poll(s):
        try: z = open(f"/proc/{s.pid}/stat").read().rsplit(")", 1)[1].split()[0] == "Z"
        except OSError: z = True
        if z: s.returncode = 0
        return s.returncode
if E.get("ADOPT"):      # one line as in JOBS
    p = [x.strip() for x in E["ADOPT"].split("|")]; q = [c.split("/")[2] for c in glob.glob("/proc/[0-9]*/cmdline") if os.path.exists(c) and f"--data\0{W}/d_{p[0]}\0".encode() in open(c, "rb").read()]
    if q: seen.add(p[0]); run[p[0]] = dict(n=p[0], steps=int(p[1]), cap=int(p[2]), tar=p[3], extra=p[4], o=f"{W}/out_{p[0]}", t0=os.path.getctime(f"/proc/{q[0]}"), log=f"/content/train_{p[0]}.log", p=Pid(int(q[0]))); os.makedirs(run[p[0]]["o"], exist_ok=True); say("took over", p[0], "pid", q[0])
    else: say("PROBLEM: not running:", p[0])
add(E.get("JOBS", "")); threading.Thread(target=fetcher, daemon=True).start(); ths = []; full = MAXP; best = {}; hist = []; idle = None; t_add = 0
while True:
    if os.path.exists(QUEUE): add(open(QUEUE).read())
    cancel()
    for n, j in list(run.items()):
        if j["p"].poll() is not None: run.pop(n); hist.clear(); t = threading.Thread(target=finish, args=(j,)); t.start(); ths.append(t)
    for j in run.values(): seeds(j)
    tot = {n: step(j) for n, j in run.items()}; hist.append((time.time(), dict(tot))); hist = hist[-200:]
    old = next((h for h in hist if hist[-1][0] - h[0] <= 240 and set(h[1]) == set(tot) and all(v > 0 for v in h[1].values())), None); rate = None
    if tot and old and hist[-1][0] - old[0] >= 180: rate = sum(tot[n] - old[1][n] for n in tot) / (hist[-1][0] - old[0]) * 60
    if rate:
        k = len(run); new = k not in best; best[k] = rate
        if new:
            say(f"speed with {k} side by side: {rate:.0f} steps/min in total;", {n: f"{s}/{run[n]['steps']}" for n, s in tot.items()}, sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader").stdout.strip(), "load", os.getloadavg()[0])
            if k > 1 and k - 1 in best and rate < 1.08 * best[k - 1]: full = k - 1; say("no gain: from now on", full, "side by side")
    ready = next((j for j in Q if str(tars[j["tar"]]).startswith("/")), None); free = int(sh("nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits").stdout or 0)
    if ready and len(run) < full and (not run or (len(run) in best and free > 1.35 * (vram - free) / len(run))): Q.remove(ready); hist.clear(); start(ready)
    for j in [j for j in Q if tars[j["tar"]] == "failed"]: Q.remove(j); say("PROBLEM no data for", j["n"])
    if not Q and not run and not any(t.is_alive() for t in ths):
        if idle is None: idle = time.time(); say("queue empty: waiting", HOLD // 60, "min for more in /content/queue.txt")
        if time.time() - idle > HOLD or ending.is_set(): break
    else: idle = None
    time.sleep(10)
say("all done:", done); print("CHAIN_DONE", flush=True)
