#!/usr/bin/env bash
# Old library L: remove static people by multi-view voting (ply_vote.py, the deployed library's step that the new training
# skipped), push $SITE/inLrev/LV.ply, then render the library review cameras for it (cams_multi_job.sh, arm LV).
# Needs $SITE/inL/fill.json, $SITE/inL/masks_vote.tar, $SITE/inLrev/L.ply. Env: FRAC (0.5). Log /content/lvote.log.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
B=/content/lvote; mkdir -p $B
{
echo "[start $(date +%T)]"
bash /content/code/colab/setup_vm.sh 2>&1 | tail -2
for f in inL/fill.json inL/masks_vote.tar inLrev/L.ply; do for i in 1 2 3; do rsync -a $WS_SSH:$SITE/$f $B/ && break; sleep 20; done; done
tar xf $B/masks_vote.tar -C $B && rm $B/masks_vote.tar; echo "vote masks $(find $B/masks_vote -name '*.png' | wc -l)"
cd /content/code && python3 colab/ply_vote.py $B/L.ply $B/fill.json $B/masks_vote $B/LV.ply --frac ${FRAC:-0.5} || { echo VOTE_FAILED; echo LVOTE_DONE; exit 1; }
cp $B/LV.ply.vote.json $B/vote.json
for i in 1 2 3; do rsync -a $B/LV.ply $B/vote.json $WS_SSH:$SITE/inLrev/ && { echo PUSHED_LV; break; }; sleep 20; done
rm -f $B/L.ply $B/LV.ply
echo "[vote done $(date +%T)]"
} > /content/lvote.log 2>&1
SET=inLrev ARMS=LV CAM_EXTRA_LV="--use_gain 1" bash /content/code/colab/cams_multi_job.sh
cat /content/cams_job.log >> /content/lvote.log; echo LVOTE_DONE >> /content/lvote.log
