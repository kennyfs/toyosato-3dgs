#!/usr/bin/env bash
# Top-down maps (colab/top_view.py) of a finished arm, without training: fetches run.ply and the arm's transforms from the
# workstation, renders one map per cut height and pushes them back.
# Env: SET, V (arm), ZCUTS (default "0.6"), TOP_EXTRA (other top_view.py options).
# Output: $SITE/${SET}_out/$V/top_z<ZCUT>.jpg + .json on the workstation. Log: /content/top_job.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
SET=${SET:?}; V=${V:?}; W=/content/top; mkdir -p $W
{
echo "[start $(date +%T)] SET=$SET V=$V ZCUTS=${ZCUTS:-0.6}"
bash /content/code/colab/setup_vm.sh 2>&1 | tail -2
for i in 1 2 3 4 5; do rsync -a $WS_SSH:$SITE/${SET}_out/$V/run.ply $W/ && rsync -a $WS_SSH:$SITE/$SET/transforms_$V.json $W/ && break; sleep 20; done
echo "[data $(date +%T)] $(ls -la $W | tr '\n' ' ')"
cd /content/code/colab
for z in ${ZCUTS:-0.6}; do
  python top_view.py $W/run.ply $W/top_z$z.jpg --cams $W/transforms_$V.json --zcut $z ${TOP_EXTRA:-} 2>&1 | tail -25
  echo "[top z=$z rc=${PIPESTATUS[0]} $(date +%T)]"
done
for i in 1 2 3; do rsync -a --include='top_z*' --exclude='*' $W/ $WS_SSH:$SITE/${SET}_out/$V/ && { echo "PUSHED_WS $V"; break; }; sleep 20; done
bash /content/code/colab/gsplat_cache.sh save
echo "[done $(date +%T)]"
echo CHAIN_DONE
} > /content/top_job.log 2>&1
