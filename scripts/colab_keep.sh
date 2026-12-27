#!/usr/bin/env bash
# Keep a Colab session in use (one empty exec every 4 min) and show new lines of its job logs (read over ssh every 2 min); the session stays up between jobs.
# Usage: COLAB_ACCOUNT=<name> colab_keep.sh SESSION [IDLE_MIN]     stops the session itself after IDLE_MIN (45) minutes without GPU use; ends when it is gone.
# Prints the new milestone lines ("[...]", errors) of /content/*.log.
set -uo pipefail
cd "$(dirname "$0")/.."; S=$1; IDLE=${2:-45}; q=$(mktemp); trap 'rm -f $q' EXIT; busy=$(date +%s); fails=0; seen=""
cat > $q <<'PY'
import glob, os, re, subprocess
u = subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.strip()
print("GPU", u)
for f in sorted(glob.glob("/content/*.log"), key=os.path.getmtime)[-4:]:
    L = [l.strip()[:230] for l in open(f, errors="replace") if re.search(r"^\[|DONE|FAILED|PROBLEM|Traceback|Error|PUSHED", l)]
    for l in L[-3:]: print("L", os.path.basename(f), l)
PY
n=0; ok=$(date +%s)
while true; do
  [ $((n++ % 2)) = 0 ] && { echo 'print("ALIVE")' | timeout 45 scripts/colabw exec -s "$S" --timeout 30 2>/dev/null | grep -q ALIVE && ok=$(date +%s); }
  [ $(( $(date +%s) - ok )) -gt 900 ] && { echo "$(date +%H:%M) no keep-alive exec has worked for 15 min"; ok=$(date +%s); }
  d=$(scripts/colab_py.sh "$S" $q 40 2>/dev/null | grep -E '^(GPU|L) ')
  if [ -z "$d" ]; then
    fails=$((fails+1)); [ $fails -ge 3 ] && { scripts/colabw sessions 2>&1 | grep -q "\[$S\]" || { echo "$(date +%H:%M) SESSION GONE: $S"; exit 1; }; }
    [ $((fails % 5)) = 0 ] && echo "$(date +%H:%M) no answer ${fails}x"; sleep 45; continue
  fi
  fails=0; g=$(echo "$d" | sed -n 's/^GPU \([0-9]*\), *\([0-9]*\).*/\1 \2/p'); set -- $g; { [ "${1:-0}" -gt 5 ] || [ "${2:-0}" -gt 600 ]; } && busy=$(date +%s)
  while IFS= read -r l; do case "$seen" in *"|$l|"*) ;; *) echo "$(date +%H:%M) ${l#L }"; seen="${seen: -6000}|$l|";; esac; done < <(echo "$d" | grep '^L ')
  [ $(( $(date +%s) - busy )) -gt $((IDLE * 60)) ] && { echo "$(date +%H:%M) idle for $IDLE min: stopping $S"; scripts/colabw stop -s "$S" 2>&1 | tail -1; exit 0; }
  sleep 120
done
