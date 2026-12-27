#!/usr/bin/env bash
# Off-path renders (colab/offpath_render.py) of finished arms, without training: fetches each arm's run.ply and one
# holdout json from the workstation, renders, pushes back. Can run next to a training job (own folder and log).
# Env: SET, ARMS, VIEWS (indices into the holdout frames), HO (arm whose holdout json is used, default first arm),
#      UNIT (scene units per metre, default 1), OFF_EXTRA (other options), CODE (dir with offpath_render.py, default /content/code/colab).
# Output: $SITE/${SET}_out/offpath/<ARM>/ on the workstation. Log: /content/offpath_job.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
SET=${SET:?}; ARMS=${ARMS:?}; W=/content/offpath; mkdir -p $W; HO=${HO:-${ARMS%% *}}
{
echo "[start $(date +%T)] SET=$SET ARMS=$ARMS VIEWS=${VIEWS:?}"
for i in 1 2 3 4 5; do rsync -a $WS_SSH:$SITE/$SET/holdout_$HO.json $W/holdout.json && break; sleep 20; done
for V in $ARMS; do
  for i in 1 2 3 4 5; do rsync -a $WS_SSH:$SITE/${SET}_out/$V/run.ply $W/run_$V.ply && break; sleep 20; done
  python ${CODE:-/content/code/colab}/offpath_render.py $W/run_$V.ply $W/holdout.json $W/out/$V --views $VIEWS --unit ${UNIT:-1} ${OFF_EXTRA:-} 2>&1 | tail -8
  echo "[$V rc=${PIPESTATUS[0]} $(date +%T)]"; rm -f $W/run_$V.ply
  for i in 1 2 3; do rsync -a $W/out/$V $WS_SSH:$SITE/${SET}_out/offpath/ && { echo "PUSHED_WS $V"; break; }; sleep 20; done
done
echo "[done $(date +%T)]"
echo CHAIN_DONE
} > /content/offpath_job.log 2>&1
