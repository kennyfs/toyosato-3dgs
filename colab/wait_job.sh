#!/usr/bin/env bash
# Hold a fresh Colab GPU until the workstation has the job's input, then run the job: waits (up to WAIT_MIN, default 60)
# for $SITE/$SET/READY in the rrsync landing zone, then runs colab/$NEXT (default arm_ab.sh) with the same environment.
# Log: /content/wait_job.log. The caller keeps the session alive (e.g. scripts/arm_watch.sh execs every few minutes).
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
end=$(( $(date +%s) + ${WAIT_MIN:-60}*60 ))
{ echo "[wait $(date +%T)] for $SITE/${SET:?}/READY"
  until rsync -q $WS_SSH:$SITE/$SET/READY /content/READY_$SET 2>/dev/null; do
    [ "$(date +%s)" -ge "$end" ] && { echo "[wait timeout $(date +%T)]"; echo "[wait gave up] CHAIN_DONE" >> /content/arm_ab.log; exit 1; }
    sleep 30; done
  echo "[ready $(date +%T)]"; } > /content/wait_job.log 2>&1
exec bash /content/code/colab/${NEXT:-arm_ab.sh}
