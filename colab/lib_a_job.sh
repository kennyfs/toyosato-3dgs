#!/usr/bin/env bash
# Old library from the camera's own photos (plan A, 12/24): one Spirula arm (colab/arm_ab.sh, random background against
# see-through splats), then the multi-view person vote (ply_vote.py with the deployed library's vote masks) -> ${ARM}V.ply.
# Env: SET (inLa), ARM (La), TARS (images/, masks/, images_h/, masks_h/), VOTE_TAR ($SITE path of masks_vote.tar), STEPS, CAP,
# FRAC (vote share, 0.5), TRAIN_TIMEOUT. Log /content/lib_a_job.log, ends with CHAIN_DONE. Results $SITE/${SET}_out/$ARM/.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
W=/content/arm; D=$W/data; mkdir -p $D
{
echo "[start $(date +%T)] SET=$SET ARM=$ARM"
bash /content/code/colab/setup_vm.sh 2>&1 | tail -2
for t in $TARS; do bash /content/code/colab/fetch.sh $t $W >/dev/null; tar xf $W/$(basename $t) -C $D && rm $W/$(basename $t) || echo "FETCH_FAILED $t"; done
echo "[data $(date +%T)] $(find $D/images -name '*.jpg' | wc -l) images"
touch $D/.got_views_$ARM $D/.got_masks_$ARM $D/.got_views_h $D/.got_masks_h
SEGS="$ARM h" ARMS=$ARM bash /content/code/colab/arm_ab.sh; grep -aE "^\[|TRAIN_RC|PUSHED|psnr|rror" /content/arm_ab.log
O=$W/out_$ARM
if [ -s $O/run.ply ] && [ -n "${VOTE_TAR:-}" ]; then
  for i in 1 2 3; do rsync -a $WS_SSH:$SITE/$VOTE_TAR $W/ && break; sleep 20; done; tar xf $W/masks_vote.tar -C $W && rm $W/masks_vote.tar
  (cd /content/code && python3 colab/ply_vote.py $O/run.ply $D/transforms_$ARM.json $W/masks_vote $O/${ARM}V.ply --frac ${FRAC:-0.5} 2>&1 | tail -3)
  for i in 1 2 3; do rsync -a $O/${ARM}V.ply $O/${ARM}V.ply.vote.json $WS_SSH:$SITE/${SET}_out/$ARM/ && { echo PUSHED_VOTE; break; }; sleep 20; done
fi
echo "[done $(date +%T)]"
echo CHAIN_DONE
} > /content/lib_a_job.log 2>&1
