#!/usr/bin/env bash
# Held-out renders with alpha for several models (colab/render_rgba.py), no training: fetches $SITE/$SET/{holdout.json,
# <ARM>.ply} from the workstation landing zone, renders each arm into out/<ARM>/, pushes $SITE/$SET/out/ back.
# Env: SET, ARMS, EVERY. Log: /content/rgba_job.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
SET=${SET:?}; W=/content/rgba; mkdir -p $W/out
{
echo "[start $(date +%T)] SET=$SET ARMS=$ARMS"
bash /content/code/colab/setup_vm.sh 2>&1 | tail -2
for i in 1 2 3 4 5; do rsync -a $WS_SSH:$SITE/$SET/holdout.json $W/ && break; sleep 20; done
for A in $ARMS; do
  for i in 1 2 3 4 5; do rsync -a $WS_SSH:$SITE/$SET/$A.ply $W/ && break; sleep 20; done
  python /content/code/colab/render_rgba.py $W/$A.ply $W/holdout.json $W/out/$A --every ${EVERY:-5} 2>&1 | tail -3
  echo "[$A rc=${PIPESTATUS[0]} $(date +%T)]"; rm -f $W/$A.ply
done
for i in 1 2 3; do rsync -a $W/out $WS_SSH:$SITE/$SET/ && { echo "PUSHED_WS $SET"; break; }; sleep 20; done
bash /content/code/colab/gsplat_cache.sh save
echo "[done $(date +%T)]"
echo CHAIN_DONE
} > /content/rgba_job.log 2>&1
