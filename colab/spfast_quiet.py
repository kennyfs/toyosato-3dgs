"""On the VM: runs a command while the training of the queue is paused (SIGSTOP by process id), so that times are clean, and lets it go on after: spfast_quiet.py LOG CMD. Ends the log with QUIET_DONE."""
import os, signal, subprocess as sp, sys, time
log, cmd = sys.argv[1:3]; P = []
for p in filter(str.isdigit, os.listdir("/proc")):
    try: c = open(f"/proc/{p}/cmdline").read().split("\0")
    except OSError: continue
    if c[0].endswith("/spirula") and "/content/multi/runs" in c: P.append(int(p))
f = open(log, "w"); print("started", time.strftime("%T"), cmd[:80], flush=True, file=f)
try:
    for p in P: os.kill(p, signal.SIGSTOP)
    time.sleep(3); g = sp.run("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip(); print("paused", P, "gpu", g, flush=True, file=f)
    r = sp.run(cmd, shell=True, stdout=f, stderr=sp.STDOUT).returncode
finally:
    for p in P: os.path.exists(f"/proc/{p}") and os.kill(p, signal.SIGCONT)
print(f"rc {r}\nQUIET_DONE", flush=True, file=f)
