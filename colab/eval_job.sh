#!/usr/bin/env bash
# Score finished arms on ANOTHER test list, without training (colab/eval_ply2.py): fetches each arm's run.ply and the
# holdout json from the workstation. The images must already be in DATA (a session where arm_ab.sh fetched them);
# can run next to a training job (own folder and log).
# Env: SET, ARMS, HO (the test list is $SITE/$SET/holdout_$HO.json), TAG (output names, default $HO),
#      DATA (default /content/arm/data), SAVE_EVERY (default 15), CODE (dir with eval_ply2.py, default /content/code/colab),
#      LOG (default /content/eval_job.log, ends with CHAIN_DONE).
# Output: $SITE/${SET}_out/<ARM>/eval_<TAG>.json and cmp_<TAG>/ on the workstation.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
SET=${SET:?}; ARMS=${ARMS:?}; HO=${HO:?}; TAG=${TAG:-$HO}; D=${DATA:-/content/arm/data}; W=/content/evaljob; mkdir -p $W
{
echo "[start $(date +%T)] SET=$SET ARMS=$ARMS HO=$HO"
for i in 1 2 3 4 5; do rsync -a $WS_SSH:$SITE/$SET/holdout_$HO.json $W/holdout_$HO.json && break; sleep 20; done
cd ${CODE:-/content/code/colab}
for V in $ARMS; do
  P=/content/arm/out_$V/run.ply; O=$W/$V; mkdir -p $O
  if [ ! -s $P ]; then P=$W/run_$V.ply; for i in 1 2 3 4 5; do rsync -a $WS_SSH:$SITE/${SET}_out/$V/run.ply $P && break; sleep 20; done; fi
  python eval_ply2.py $P $W/holdout_$HO.json $D $O/eval_$TAG.json --save_dir $O/cmp_$TAG --save_every ${SAVE_EVERY:-15} 2>&1 | tail -1
  echo "[$V rc=${PIPESTATUS[0]} $(date +%T)]"; rm -f $W/run_$V.ply
  for i in 1 2 3; do rsync -a $O/ $WS_SSH:$SITE/${SET}_out/$V/ && { echo "PUSHED_WS $V"; break; }; sleep 20; done
done
echo "[done $(date +%T)]"
echo CHAIN_DONE
} > ${LOG:-/content/eval_job.log} 2>&1
