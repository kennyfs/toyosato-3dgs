#!/usr/bin/env bash
# distill.py on the VM after shrink.sh (uses /content/shrink). Env: JOBS="TAG:SHARE ...", STEPS, LR, LOG (name of the log, default distill), AFTER (wait for the end of that log first). Results to $SITE/shrink/. Log /content/distill.log, ends with DISTILL_DONE.
set -a; . /content/code/vm.env; set +a; K=/content/xfer_key
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"; W=/content/shrink; LOG=/content/${LOG:-distill}.log
[ -z "${AFTER:-}" ] || while ! grep -q DISTILL_DONE /content/$AFTER.log; do sleep 5; done
{
for J in $JOBS; do T=${J%%:*}; S=${J##*:}; echo "[$T $S $(date +%T)]"; while [ ! -s $W/out_$T/score.npy ]; do sleep 3; done
  (cd /content/code/colab && python -u distill.py $W/$T.ply $W/$T.json $W/out_$T $S --steps ${STEPS:-6000} --lr ${LR:-1}) 2>&1 || { echo "DISTILL_FAILED $J"; continue; }
  rsync -a $W/out_$T $WS_SSH:$SITE/shrink/ && rsync -a $W/${T}_s$S.ply $WS_SSH:$SITE/shrink/ && echo "[$J pushed $(date +%T)]"; done
} > $LOG 2>&1
echo DISTILL_DONE >> $LOG
