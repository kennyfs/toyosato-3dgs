"""On the VM (through spfast_quiet.py): does a resumed run relocate as many splats as one that was not stopped? spfast_resume.py TAG CKPT.tar
Goes on from CKPT with a full checkpoint every 150 steps, keeps the first one and runs over two more refines; then resumes from the kept one over the same refines. Prints the dead splats of every refine step."""
import json, os, re, shutil, subprocess as sp, sys, tarfile, time
t, ck = sys.argv[1:3]; D = "/content/spfast/" + t; R = "/content/bench/run_resume"; step = lambda f: json.load(tarfile.open(f).extractfile("state.json"))["step"]; s0 = step(ck); shutil.rmtree(R, ignore_errors=True)
def run(name, src, end, keep=None):
    d = f"{R}/{name}/r"; os.makedirs(d); shutil.copy(os.path.dirname(ck) + "/config.json", d); f = d + "/r.tar"; os.link(src, f); ino = os.stat(f).st_ino; log = f"{R}/{name}.log"
    p = sp.Popen([D + "/spirula", "train", "--resume", f, "--num-iterations", "9000", "--steps-per-save", "150", "--eval-lpips", "0", "--save-full-checkpoint", "1", "--split-batch", "1", "--lang", "en"], env=dict(os.environ, LD_LIBRARY_PATH=D + ":/usr/lib64-nvidia", XDG_RUNTIME_DIR="/tmp", SS_STEP_LOG="1", SS_DATA_SEED="7"), stdout=open(log, "w"), stderr=sp.STDOUT); t0 = time.time()
    while p.poll() is None and time.time() - t0 < 80:
        x = open(log, errors="replace").read(); L = [int(a) for a in re.findall(r"STEPLOG (\d+)", x)]
        if keep and not os.path.exists(keep) and os.path.exists(f) and os.stat(f).st_ino != ino:
            time.sleep(1); os.link(f, keep); print("kept step", step(keep))
        if L and L[-1] >= end: break
        time.sleep(.2)
    p.poll() is None and p.terminate(); p.wait(); x = open(log, errors="replace").read(); print(t, name, "rc", p.returncode, "steps", L[:1], L[-1:], "dead:", [(int(a), int(float(b))) for a, b in re.findall(r"STEPLOG (\d+)[^\n]*?num_dead (\S+)", x) if int(a) % 100 == 0], "" if L else x[-600:], flush=True)
os.makedirs(R); run("on", ck, s0 + 305, R + "/kept.tar"); run("resumed", R + "/kept.tar", s0 + 305); shutil.rmtree(R)
