#!/usr/bin/env bash
# Refine a Spirula exterior model the way the deployed parts were trained (gsplat, colab/m2_tune.py with the settings of
# c2_joint.sh): 0.8 L1 + 0.2 D-SSIM on kept pixels, random background, alpha -> 0 on sky pixels (masks_seg 128-250), start
# = carve rules (merge2.py sweep: through, sky, dup, unseen), densification, every Gaussian's largest axis capped (CAP m).
# Spirula's skybox does not penalise semi-transparent sky-coloured Gaussians in front of the sky; this stage does.
# For each ARM in $ARMS: data drive work/in$ARM/views_$ARM.tar (images + masks_seg), $SITE/in$ARM/ (transforms_, holdout_),
# $SITE/in${ARM}_out/$ARM/run.ply. Pushes $SITE/refine/$ARM/{scene.ply, tune_eval.json, logs}.
# Env: ARMS (Eb Ea), RUNS (per arm, after one shared sweep: 'base' = plain, 'G' = + per-second training gain --bin_gain 1;
# 'S' = from the finished 'base' model, with the pixels next to the sky mask given back to the sky (--sky_rim 48);
# default 'base'; results $SITE/refine/$ARM, ${ARM}G, ${ARM}S), STEPS (8000), CAP (1.0), DROP (through,sky,dup,unseen),
# RUNS_<ARM> (that arm only), EXTRA (more m2_tune args for every run). Log /content/refine.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
B=/content/refine; mkdir -p $B
get() { for i in 1 2 3 4 5; do rsync -a $WS_SSH:$SITE/$1 $2 && return 0; sleep 20; done; echo "FETCH_FAILED $1"; return 1; }
{
echo "[start $(date +%T)] ARMS=${ARMS:-Eb Ea} STEPS=${STEPS:-8000} CAP=${CAP:-1.0}"
bash /content/code/colab/setup_vm.sh 2>&1 | tail -2
for A in ${ARMS:-Eb Ea}; do
  D=$B/d_$A; M=$B/$A; mkdir -p $D $M
  if [ -n "$(ls -A $D/images 2>/dev/null)" ]; then echo "[$A data already here]"
  else bash /content/code/colab/fetch.sh work/in$A/views_$A.tar $B >/dev/null && tar xf $B/views_$A.tar -C $D && rm $B/views_$A.tar || { echo "[$A FETCH_FAILED views]"; continue; }; fi
  touch $D/masks_seg/_sheet.jpg   # m2_tune uses masks_seg only when this marker of a finished mask set exists
  get in$A/ $B/in$A/ && get in${A}_out/$A/run.ply $B/$A.ply || continue
  echo "[$A data $(date +%T)] $(find $D/images -name '*.jpg' | wc -l) images, $(find $D/masks_seg -name '*.png' | wc -l) masks"
  cd /content/code
  python3 colab/ns2scene.py $D $B/in$A/transforms_$A.json --holdout $B/in$A/holdout_$A.json --mask_dir masks_seg || { echo "[$A NS2SCENE_FAILED]"; continue; }
  python3 - <<PY
import json; I = [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]
json.dump({"parts": [{"name": "$A", "ply": "$B/$A.ply", "data": "$D", "sim3": I, "mask_dir": "masks_seg", "exterior": True}]}, open("$M/cfg.json", "w"), indent=1)
PY
  C=$M/cfg.json; DR=${DROP:-through,sky,dup,unseen}
  [ -f $M/stats.pt ] || python3 colab/merge2.py $C $M sweep --sat 0.96 --ev_maxscale 1.0 --ev_far 60 > $M/sweep.log 2>&1 || { echo "[$A SWEEP_FAILED]"; tail -20 $M/sweep.log; continue; }
  echo "[$A sweep $(date +%T)]"
  python3 colab/m2_tune.py $C $M $M/start --steps 0 --drop $DR --zones 0 --workers 4 > $M/start.log 2>&1; grep EVAL $M/start.log
  ok=1
  RL=RUNS_$A; for R in ${!RL:-${RUNS:-base}}; do   # RUNS_<arm> overrides RUNS for that arm
    case $R in base) J=joint; T=$A; X="";; G) J=jointG; T=${A}G; X="--bin_gain 1";;
      S) J=jointS; T=${A}S; get refine/$A/scene.ply $B/${A}_ref.ply || { ok=0; continue; }; X="--sky_rim 48 --init_ply $B/${A}_ref.ply";; *) echo "[$A unknown run $R]"; continue;; esac
    python3 colab/m2_tune.py $C $M $M/$J --steps ${STEPS:-8000} --eval_every 2000 --prune_every 1000 --drop $DR --zones 0 --densify 0.6 --cap ${CAP:-1.0} \
      --lr_means 5e-5 --lr_opac 2e-2 --opac_decay 0.1 --batch 2 --workers 10 $X ${EXTRA:-} > $M/$J.log 2>&1 || { echo "[$T TUNE_FAILED]"; tail -20 $M/$J.log; ok=0; continue; }
    grep -E "EVAL|TUNE_DONE" $M/$J.log
    [ -s $M/$J/scene.ply ] || { echo "[$T NO scene.ply]"; ok=0; continue; }
    cp $M/sweep.log $M/start.log $M/$J.log $M/$J/ 2>/dev/null
    pushed=0; for i in 1 2 3 4 5; do rsync -a $M/$J/scene.ply $M/$J/*.json $M/$J/*.log $WS_SSH:$SITE/refine/$T/ && { echo "[$T PUSHED $(date +%T)]"; pushed=1; break; }; sleep 20; done
    [ $pushed = 1 ] || ok=0
  done
  [ $ok = 1 ] && rm -rf $D $B/$A.ply
done
echo "[done $(date +%T)]"
echo CHAIN_DONE
} > /content/refine.log 2>&1
