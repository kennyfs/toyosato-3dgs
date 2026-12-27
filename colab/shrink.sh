#!/usr/bin/env bash
# shrink.py on the VM beside other work. $SITE/shrink/{TAG.ply,TAG.json} -> $SITE/shrink/out_TAG/, TAG_t*.ply. Env: TAGS, THR, WRITE. Log /content/shrink.log, ends with SHRINK_DONE.
set -a; . /content/code/vm.env; set +a; K=/content/xfer_key
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"; W=/content/shrink; mkdir -p $W
{
for T in $TAGS; do echo "[$T $(date +%T)]"; rsync -a $WS_SSH:$SITE/shrink/$T.ply $WS_SSH:$SITE/shrink/$T.json $W/ || { echo "FETCH_FAILED $T"; continue; }
  (cd /content/code/colab && python -u shrink.py $W/$T.ply $W/$T.json $W/out_$T --thr ${THR:-0.5,1,2,4,8} --write "${WRITE:-}") 2>&1 || echo "SHRINK_FAILED $T"
  rsync -a $W/out_$T $WS_SSH:$SITE/shrink/; ls $W/${T}_t*.ply > /dev/null 2>&1 && rsync -a $W/${T}_t*.ply $WS_SSH:$SITE/shrink/; echo "[$T pushed $(date +%T)]"; done
} > /content/shrink.log 2>&1
echo SHRINK_DONE >> /content/shrink.log
