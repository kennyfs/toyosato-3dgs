#!/usr/bin/env bash
# Fine-tune a finished model with colab/clip_tune.py (one-sided loss on clipped colours, floor slabs), one run per arm, then render and score
# all models with colab/cams_multi_job.sh. Env: SET (landing zone $SITE/$SET: transforms_P.json, clip.json, slab.npz), START (PLY under $SITE),
# ARMS ("P1 P2"), TUNE_<ARM> (options of clip_tune.py), STEPS, TARS (drive/work paths to fetch), REV (render set: $SITE/$REV/cams.json; the new
# models go to $SITE/$REV/<ARM>.ply), REV_ARMS, EVAL_SET. Log: /content/clip_job.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
W=/content/clip; mkdir -p $W/data
{
echo "[start $(date +%T)] SET=$SET ARMS=$ARMS STEPS=$STEPS"
bash /content/code/colab/setup_vm.sh 2>&1 | tail -2
for i in $(seq 30); do rsync -a $WS_SSH:$SITE/$SET/ $W/set/ && rsync -a $WS_SSH:$SITE/$START $W/start.ply && break; sleep 30; done
for t in $TARS; do bash /content/code/colab/fetch.sh $t $W >/dev/null; tar xf $W/$(basename $t) -C $W/data && rm $W/$(basename $t) || echo "FETCH_FAILED $t"; done
echo "[data $(date +%T)] $(find $W/data -name '*.jpg' | wc -l) images"
for A in $ARMS; do
  O=/tmp/outdir/$A; mkdir -p $O; XV=TUNE_$A
  if rsync -q $WS_SSH:$SITE/$REV/$A.ply $O/run.ply 2>/dev/null; then echo "[$A is already on the workstation]"; continue; fi
  [ -e $W/smoke_ok ] || { python /content/code/colab/clip_tune.py $W/start.ply $W/set/transforms_P.json $W/set/clip.json $W/data /tmp/smoke --steps 60 ${!XV:-} > /content/clip_smoke.log 2>&1 && touch $W/smoke_ok || { tail -8 /content/clip_smoke.log; echo SMOKE_FAILED; break; }; grep "step 60" /content/clip_smoke.log; }
  python /content/code/colab/clip_tune.py $W/start.ply $W/set/transforms_P.json $W/set/clip.json $W/data $O --steps $STEPS ${!XV:-} 2>&1 | tee /content/clip_$A.log | grep --line-buffered -E "step [0-9]*000/|DONE|Error"
  [ -s $O/run.ply ] && for i in $(seq 30); do rsync -a $O/run.ply $WS_SSH:$SITE/$REV/$A.ply && { echo "PUSHED $A $(date +%T)"; break; }; sleep 30; done
  rsync -a /content/clip_$A.log $WS_SSH:$SITE/$REV/
done
rm -rf $W/data
SET=$REV ARMS="$REV_ARMS" bash /content/code/colab/cams_multi_job.sh; grep -E "rc=|PUSHED|rror" /content/cams_job.log
echo CHAIN_DONE
} > /content/clip_job.log 2>&1
