#!/usr/bin/env bash
# Watch colab/arm_ab.sh on a Colab session: every IV s one short exec reads the job's milestones, the last Spirula
# step line (vm_progress.py) and the GPU (the read also keeps a busy session from being reclaimed as idle). Prints changes; on
# CHAIN_DONE it stops the session (STOP=1, default) so nothing idles, and prints the remaining compute units.
# Usage: COLAB_ACCOUNT=... [JOBLOG=/content/top_job.log] arm_watch.sh SESSION [IV=300]   (JOBLOG: another job's log with the same markers)
# EXPECT="FILE ..." (workstation paths): the session is stopped at CHAIN_DONE only if all of them exist and are not
# empty. Otherwise it is LEFT RUNNING for HOLD_MIN minutes (default 25) so the failed step can be fixed and rerun in
# place (data and compiled kernels are still there); the watcher exits with code 2, and a detached timer (PID in
# systemd timer colab-hold-SESSION: stop it to keep the session longer) stops the session when the time is up.
. "$(dirname "$0")/../env.sh"; : "${COLAB_ACCOUNT:?set COLAB_ACCOUNT}"; export COLAB_ACCOUNT
S=$1; IV=${2:-300}; fails=0; last=""
q=$(mktemp); cat > $q <<'PY'
import subprocess
print(subprocess.run(r'''grep -aE "^\[|TRAIN_RC|NO_PLY|SPIRULA_MISSING|CHAIN_DONE|PUSHED|Traceback|psnr" /content/arm_ab.log 2>/dev/null | tail -2 | tr "\n" " "; echo;
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader''', shell=True, capture_output=True, text=True, executable="/bin/bash").stdout)
PY
cat "$(dirname "$0")/vm_progress.py" >> $q      # "train 35% step 5040/14400, training ends about 17:58 ..."
[ -n "${JOBLOG:-}" ] && sed -i "s#/content/arm_ab.log#$JOBLOG#" $q
while true; do
  d=$(timeout 90 scripts/colabw exec -s $S --timeout 60 < $q 2>/dev/null | grep -v '^\[colab\]' | tr '\n' ' ')
  if [ -z "${d// }" ]; then
    fails=$((fails+1))
    if [ $fails -ge 2 ]; then
      scripts/colabw sessions 2>&1 | grep -q "\[$S\]" || { echo "$(date +%H:%M) SESSION GONE: $S"; exit 1; }
      echo "$(date +%H:%M) exec failed ${fails}x (session still listed)"
    fi
    sleep 60; continue
  fi
  fails=0
  m=$(echo "$d" | grep -oE '\[[^]]*\]' | tail -1)
  p=$(echo "$d" | grep -oE 'train [0-9]+%' | grep -oE '[0-9]+'); m="$m ${p:+$((p / 5))}"      # a new milestone or another 5 % of the training
  [ "$m" != "$last" ] && { echo "$(date +%H:%M) $d"; last="$m"; }
  if echo "$d" | grep -q 'CHAIN_DONE\|SPIRULA_MISSING'; then
    echo "$(date +%H:%M) $d"
    # keep the end of the job log: it dies with the session, and a failed step shows only there
    printf 'import subprocess\nprint(subprocess.run("tail -c 5000 %s", shell=True, capture_output=True, text=True).stdout)\n' "${JOBLOG:-/content/arm_ab.log}" \
      | timeout 90 scripts/colabw exec -s $S --timeout 60 2>/dev/null | grep -v '^\[colab\]' | sed 's/^/  | /'
    miss=""; for f in ${EXPECT:-}; do [ -s "$f" ] || miss="$miss $f"; done
    if [ -n "$miss" ] && [ "${STOP:-1}" = 1 ]; then
      echo "$(date +%H:%M) OUTPUT MISSING:$miss"; echo "SESSION $S LEFT RUNNING for ${HOLD_MIN:-25} min (then stopped by the timer)"
      # own transient unit: a background child of this script dies with the caller's systemd unit (12/17: a session was
      # then left idle until Colab reclaimed it). Stop it early with: systemctl --user stop colab-hold-$S.timer
      systemd-run --user --unit=colab-hold-$S --on-active=$(( ${HOLD_MIN:-25} * 60 )) --working-directory="$PWD" -E PATH="$PATH" \
        -E COLAB_ACCOUNT="$COLAB_ACCOUNT" bash -c "scripts/colabw stop -s $S" > /dev/null 2>&1 \
        || { echo "hold timer failed: stopping now"; scripts/colabw stop -s $S 2>&1 | tail -1; }
      exit 2
    fi
    if [ "${STOP:-1}" = 1 ]; then scripts/colabw stop -s $S 2>&1 | tail -1; scripts/colabw usage 2>&1 | grep -i balance; fi
    exit 0
  fi
  sleep $IV
done
