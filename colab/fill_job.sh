#!/usr/bin/env bash
# clip_fill.py on all training photos, then train one arm on them from scratch (colab/arm_ab.sh), then render the review cameras (colab/cams_multi_job.sh).
# Env: SET (landing zone $SITE/$SET: transforms_<ARM>.json, fill.json = the same frames with the input paths, clip.json, holdout_, trainview_, points.ply), ARM,
# FILL_PLY (under $SITE; TUNE_STEPS > 0: first fine-tuned on these photos with clip_tune.py), TARS (photos and masks to unpack), STEPS, CAP, REV, EVAL_SET, CAM_EXTRA_<ARM>. Log /content/fill_job.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
W=/content/arm; D=$W/data; mkdir -p $D
{
echo "[start $(date +%T)] SET=$SET ARM=$ARM"
bash /content/code/colab/setup_vm.sh 2>&1 | tail -2
for i in $(seq 20); do rsync -a $WS_SSH:$SITE/$SET/ $W/set/ && rsync -a $WS_SSH:$SITE/$FILL_PLY $W/fill.ply && break; sleep 20; done
for t in $TARS; do bash /content/code/colab/fetch.sh $t $W >/dev/null; tar xf $W/$(basename $t) -C $D && rm $W/$(basename $t) || echo "FETCH_FAILED $t"; done
echo "[data $(date +%T)]"
if [ "${TUNE_STEPS:-0}" -gt 0 ]; then
  python /content/code/colab/clip_tune.py $W/fill.ply $W/set/fill.json $W/set/clip.json $D $W/tuned --steps $TUNE_STEPS --workers $(nproc) 2>&1 | tee /content/clip_tune.log | grep --line-buffered -E "step [0-9]*000/|DONE|Error" | sed -u 's/^\(.*\)$/[tune \1]/'
  [ -s $W/tuned/run.ply ] && mv $W/tuned/run.ply $W/fill.ply || { echo "[TUNE_FAILED] CHAIN_DONE"; exit 1; }
fi
python /content/code/colab/clip_fill.py $W/fill.ply $W/set/fill.json $W/set/clip.json $D images_f --workers $(nproc) 2>&1 | grep --line-buffered -E "^\[|rror"
[ "$(find $D/images_f -name '*.jpg' | wc -l)" = "$(python -c "import json;print(len(json.load(open('$W/set/fill.json'))['frames']))")" ] || { echo "[FILL_FAILED] CHAIN_DONE"; exit 1; }
rm -rf $D/images_n $D/images_s $W/fill.ply; touch $D/.got_views_$ARM $D/.got_masks_$ARM
python - <<PY
import glob, random
from PIL import Image
p = sorted(glob.glob("$D/images_f/L1L/*.jpg")); S = Image.new("RGB", (1500, 600))
for i, q in enumerate(p[::max(1, len(p) // 10)][:10]): S.paste(Image.open(q).resize((300, 300)), (i % 5 * 300, i // 5 * 300))
S.save("/content/fill_sheet.jpg")
PY
rsync -a /content/fill_sheet.jpg $WS_SSH:$SITE/$REV/
SEGS="$ARM h" ARMS=$ARM bash /content/code/colab/arm_ab.sh; grep -aE "^\[|TRAIN_RC|PUSHED|psnr|rror" /content/arm_ab.log
[ -s $W/out_$ARM/run.ply ] && for i in $(seq 20); do rsync -a $W/out_$ARM/run.ply $WS_SSH:$SITE/$REV/$ARM.ply && break; sleep 20; done
SET=$REV ARMS=$ARM bash /content/code/colab/cams_multi_job.sh; grep -E "rc=|PUSHED|rror" /content/cams_job.log
echo CHAIN_DONE
} > /content/fill_job.log 2>&1
