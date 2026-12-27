#!/usr/bin/env bash
# Local repair of a finished model: fine-tune only the Gaussians inside one ball (clip_tune.py --region) on the photos that see it, then render cameras of
# several models. Env: SET (landing zone $SITE/$SET: START.ply, fill.json, clip.json, cams.json), START, OUT (names without .ply), REGION=x,y,z,r, STEPS, TARS,
# ARMS (models to render, usually START, OUT and the model before the repair), CAM_EXTRA. Log /content/region_job.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
W=/content/region; D=$W/data; mkdir -p $D
{
echo "[start $(date +%T)] SET=$SET $START -> $OUT"
bash /content/code/colab/setup_vm.sh 2>&1 | tail -2
for i in $(seq 20); do rsync -a $WS_SSH:$SITE/$SET/{$START.ply,fill.json,clip.json} $W/ && break; sleep 20; done
for t in $TARS; do bash /content/code/colab/fetch.sh $t $W >/dev/null; tar xf $W/$(basename $t) -C $D && rm $W/$(basename $t) || echo "FETCH_FAILED $t"; done
echo "[data $(date +%T)]"
python /content/code/colab/clip_tune.py $W/$START.ply $W/fill.json $W/clip.json $D $W/tuned --steps $STEPS --region=$REGION --workers $(nproc) 2>&1 | grep --line-buffered -E "Gaussians|step [0-9]*000/|DONE|rror" | sed -u 's/^\(.*\)$/[tune \1]/'
[ -s $W/tuned/run.ply ] || { echo "[TUNE_FAILED] CHAIN_DONE"; exit 1; }
for i in $(seq 20); do rsync -a $W/tuned/run.ply $WS_SSH:$SITE/$SET/$OUT.ply && { echo "PUSHED_WS $OUT"; break; }; sleep 20; done
bash /content/code/colab/cams_multi_job.sh; grep -E "rc=|PUSHED|rror" /content/cams_job.log
echo CHAIN_DONE
} > /content/region_job.log 2>&1
