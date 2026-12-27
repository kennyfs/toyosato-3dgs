#!/usr/bin/env bash
# Review renders from an explicit camera list (colab/render_cams.py), without training: fetches $SITE/$SET/scene.ply and
# $SITE/$SET/cams.json from the workstation landing zone, renders, pushes $SITE/$SET/out/ back.
# Env: SET, CAM_EXTRA (other render_cams.py options). Log: /content/cams_job.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
SET=${SET:?}; W=/content/cams; mkdir -p $W
{
echo "[start $(date +%T)] SET=$SET"
bash /content/code/colab/setup_vm.sh 2>&1 | tail -2
for i in 1 2 3 4 5; do rsync -a $WS_SSH:$SITE/$SET/scene.ply $WS_SSH:$SITE/$SET/cams.json $W/ && break; sleep 20; done
echo "[data $(date +%T)] $(ls -la $W | tr '\n' ' ')"
python /content/code/colab/render_cams.py $W/scene.ply $W/cams.json $W/out ${CAM_EXTRA:-} 2>&1 | tail -25
echo "[render rc=${PIPESTATUS[0]} $(date +%T)]"
for i in 1 2 3; do rsync -a $W/out $WS_SSH:$SITE/$SET/ && { echo "PUSHED_WS $SET"; break; }; sleep 20; done
bash /content/code/colab/gsplat_cache.sh save
echo "[done $(date +%T)]"
echo CHAIN_DONE
} > /content/cams_job.log 2>&1
