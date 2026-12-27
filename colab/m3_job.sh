#!/usr/bin/env bash
# Fused version of the arm-S-recipe parts (interior T, exterior E, old library L), the deployed way (separately trained parts,
# then trained together) but in linear light: evidence sweep on each part's own views (merge2.py), start = carve rules,
# joint fine-tune with densification (m2_tune.py --hdr, settings of c2_joint.sh). Each part's photos keep their own curve and
# scale (E: LSE common units per unit, the exterior photos' exposure reference is 5.2 stops darker); blown-out interior pixels
# only ask for "at least this bright".
# Env: NAME (m3), STEPS (8000), LSE (28.75), HDR (1; 2 = per-view colour mapping, ownership boxes $SITE/m3cfg/own_boxes.json and the
# exterior's learned sky), EXTRA (more m2_tune args). Log /content/m3_NAME.log; results $SITE/m3_NAME/.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
NAME=${NAME:-m3}; B=/content/m3; M=$B/$NAME; R=$B/d
{
echo "[start $(date +%T)] NAME=$NAME"
bash /content/code/colab/setup_vm.sh 2>&1 | tail -2
mkdir -p $M $R/T $R/E $R/L
fetch() { bash /content/code/colab/fetch.sh $1 $B >/dev/null; tar xf $B/$(basename $1) -C $2 && rm $B/$(basename $1) || echo "FETCH_FAILED $1"; }
for t in work/inS/views_S.tar work/inO/masks_O.tar work/inS/masks_fix2.tar work/inT/door.tar work/inT/views_h.tar work/inT/masks_h.tar; do fetch $t $R/T; done
fetch work/inE/views_E.tar $R/E
for t in work/inL/views_L.tar work/inL/views_h.tar work/inL/masks_h.tar; do fetch $t $R/L; done
for i in 1 2 3; do rsync -a $WS_SSH:$SITE/inE_out/masks_seg.tar $B/ && break; sleep 20; done; tar xf $B/masks_seg.tar -C $R/E && rm $B/masks_seg.tar
for s in inT inE inL; do for i in 1 2 3; do rsync -a $WS_SSH:$SITE/$s/ $B/$s/ && break; sleep 20; done; done
for p in T E L; do for i in 1 2 3; do rsync -a $WS_SSH:$SITE/in${p}_out/$p/run.ply $B/$p.ply && break; sleep 20; done; done
for f in inE_out/E/sky.webp m3cfg/own_boxes.json; do for i in 1 2 3; do rsync -a $WS_SSH:$SITE/$f $B/ && break; sleep 20; done; done
H2=""; [ "${HDR:-1}" = 2 ] && H2="--own_box $B/own_boxes.json --sky $B/sky.webp"
echo "[data $(date +%T)]"; ls -la $B/*.ply
cd /content/code
python3 colab/ns2scene.py $R/T $B/inT/fill.json --holdout $B/inT/holdout_T.json --clip $B/inT/clip.json
python3 colab/ns2scene.py $R/E $B/inE/transforms_E.json --holdout $B/inE/holdout_E.json --mask_dir masks_seg
python3 colab/ns2scene.py $R/L $B/inL/fill.json --holdout $B/inL/holdout_L.json --clip $B/inL/clip.json
python3 - <<PY
import json; I = [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]
json.dump({"parts": [{"name": "T", "ply": "$B/T.ply", "data": "$R/T", "sim3": I, "mask_dir": "masks_train"},
                     {"name": "E", "ply": "$B/E.ply", "data": "$R/E", "sim3": I, "mask_dir": "masks_seg", "exterior": True, "lin_scale": float("${LSE:-28.75}")},
                     {"name": "L", "ply": "$B/L.ply", "data": "$R/L", "sim3": I, "mask_dir": "masks_train"}]}, open("$M/cfg.json", "w"), indent=1)
PY
C=$M/cfg.json; D=${DROP:-through,sky,dup,unseen}
[ -f $M/stats.pt ] || python3 colab/merge2.py $C $M sweep --sat 0.96 --ev_maxscale 1.0 --ev_far 60 > /content/m3_sweep_$NAME.log 2>&1 || { echo SWEEP_FAILED; tail -20 /content/m3_sweep_$NAME.log; }
echo "[sweep $(date +%T)]"
python3 colab/m2_tune.py $C $M $M/start --steps 0 --drop $D --zones 0 --hdr ${HDR:-1} $H2 --workers 4 > /content/m3_start_$NAME.log 2>&1; grep EVAL /content/m3_start_$NAME.log
python3 colab/m2_tune.py $C $M $M/joint --steps ${STEPS:-8000} --eval_every 2000 --prune_every 1000 --drop $D --zones 0 --densify 0.6 --cap 1.0 \
  --lr_means 5e-5 --lr_opac 2e-2 --opac_decay 0.1 --batch 2 --workers 10 --hdr ${HDR:-1} $H2 ${EXTRA:-} > /content/m3_joint_$NAME.log 2>&1 || { echo JOINT_FAILED; tail -20 /content/m3_joint_$NAME.log; }
grep -E "EVAL|layer|TUNE_DONE" /content/m3_joint_$NAME.log
mkdir -p /tmp/outdir/m3_$NAME && rsync -a /tmp/outdir/m3_$NAME $WS_SSH:$SITE/
cp /content/m3_*_$NAME.log $M/; cp $M/start/tune_eval.json $M/start_eval.json; cp $M/joint/tune_eval.json $M/joint_eval.json
rsync -a $M/*.log $M/*_eval.json $WS_SSH:$SITE/m3_$NAME/ 2>/dev/null
for f in scene_int.ply scene_ext.ply; do for i in 1 2 3; do rsync -a $M/joint/$f $WS_SSH:$SITE/m3_$NAME/ && break; sleep 20; done; done
echo "[done $(date +%T)]"
echo CHAIN_DONE
} > /content/m3_$NAME.log 2>&1
