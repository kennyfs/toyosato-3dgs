#!/usr/bin/env bash
# Exterior with a learned skybox: sky masks on the GPU (colab/sky_masks.py: people 0, sky 192, keep 255), then one Spirula arm
# (colab/arm_ab.sh, --mask-mode segment_and_ignore --background-mode skybox). The landing zone $SITE/$SET holds transforms_<ARM>.json
# (mask_path masks_seg/...), holdout_<ARM>.json, trainview_<ARM>.json, points.ply; TARS hold images/, masks_train/ and scene.json
# (frames: image, mask) for sky_masks.py.
# Env: SET, ARM, TARS (a tar with masks_seg/ skips the sky masks), STEPS, CAP, BG_FLAGS. Log /content/ext_job.log, ends with CHAIN_DONE. Results: $SITE/${SET}_out/$ARM/ (run.ply, sky.webp, evals).
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
W=/content/arm; D=$W/data; mkdir -p $D
{
echo "[start $(date +%T)] SET=$SET ARM=$ARM"
bash /content/code/colab/setup_vm.sh 2>&1 | tail -2
for t in $TARS; do bash /content/code/colab/fetch.sh $t $W >/dev/null; tar xf $W/$(basename $t) -C $D && rm $W/$(basename $t) || echo "FETCH_FAILED $t"; done
echo "[data $(date +%T)] $(find $D/images -name '*.jpg' | wc -l) images"
if [ -n "$(ls $D/masks_seg 2>/dev/null)" ]; then echo "[sky masks come with the views: $(find $D/masks_seg -name '*.png' | wc -l)]"; else
python -c "import transformers" 2>/dev/null || pip install -q transformers
python /content/code/colab/sky_masks.py $D --out masks_seg --min_prob 0.8 --erode 12 2>&1 | grep -v Warning | tail -3
echo "[sky $(date +%T)] $(find $D/masks_seg -name '*.png' | wc -l) masks"
mkdir -p /tmp/outdir/${SET}_out && rsync -a /tmp/outdir/${SET}_out $WS_SSH:$SITE/; rsync -a $D/masks_seg/_sheet.jpg $WS_SSH:$SITE/${SET}_out/sky_sheet.jpg
(cd $D && tar cf /content/masks_seg.tar masks_seg) && for i in 1 2 3; do rsync -a /content/masks_seg.tar $WS_SSH:$SITE/${SET}_out/ && break; sleep 20; done   # kept for the fused fine-tune
fi
touch $D/.got_views_$ARM $D/.got_masks_$ARM $D/.got_views_h $D/.got_masks_h
# BG_FLAGS: "... --background-transparency-suppression random" keeps random backgrounds off the sky segments (Spirula: segment regions
# are not drawn), so the skybox still learns there while the ground and windows must be opaque (none left them see-through, 12/24)
MASK_MODE=segment_and_ignore BG_FLAGS="${BG_FLAGS:---background-mode skybox --background-transparency-suppression none}" SEGS="$ARM h" ARMS=$ARM \
  bash /content/code/colab/arm_ab.sh; grep -aE "^\[|TRAIN_RC|PUSHED|psnr|rror" /content/arm_ab.log
echo CHAIN_DONE
} > /content/ext_job.log 2>&1
