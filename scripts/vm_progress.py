# Runs ON a Colab VM (scripts/train_progress.sh, scripts/arm_watch.sh): one line about the newest Spirula training there. Spirula writes a step line with
# its ETA every 100 steps to DATA/logs/train_*.log; its stdout, through our pipes, is not a reliable source.
import glob, os, re, time
L = sorted(glob.glob("/content/*/data/logs/train_*.log") + glob.glob("/content/**/logs/train_*.log", recursive=True), key=os.path.getmtime)
if L:
    with open(L[-1], "rb") as f:
        f.seek(max(0, os.path.getsize(L[-1]) - 20000)); t = f.read().decode("utf8", "replace")
    m = re.findall(r"step\s+(\d+)/(\d+).*?ETA (\d+):(\d+):(\d+)[^\n]*?(psnr=[\d.]+)?\s+num_added", t)
    if m:
        s, n, h, mi, se, p = m[-1]; eta = os.path.getmtime(L[-1]) + int(h) * 3600 + int(mi) * 60 + int(se)
        print(f"train {int(s) * 100 // int(n)}% step {s}/{n}, training ends about {time.strftime('%H:%M', time.gmtime(eta + 8 * 3600))} Taiwan time {p}, last line {int(time.time() - os.path.getmtime(L[-1]))} s ago")
    elif re.search("Training complete", t): print("train finished")
    else: print("train starting")
else: print("no training log yet")
