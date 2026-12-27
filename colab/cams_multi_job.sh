#!/usr/bin/env bash
# Like cams_job.sh, for several models with one camera list: fetches $SITE/$SET/cams.json and $SITE/$SET/<ARM>.ply for each
# ARM in $ARMS, renders each into out/<ARM>/ (colab/render_cams.py), pushes $SITE/$SET/out/ back.
# Env: SET, ARMS, CAM_EXTRA, CAM_EXTRA_<ARM> (one model only, e.g. CAM_EXTRA_N="--use_gain 1"); EVAL_SET (e.g. inO: also score every model
# on $SITE/$EVAL_SET/holdout_*.json with views_h/masks_h.tar staged as drive/work/$EVAL_SET/, needs colab/eval_ply2.py). Log: /content/cams_job.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
SET=${SET:?}; W=/content/cams; mkdir -p $W/out
{
echo "[start $(date +%T)] SET=$SET ARMS=$ARMS"
bash /content/code/colab/setup_vm.sh 2>&1 | tail -2
for i in $(seq 60); do rsync -a $WS_SSH:$SITE/$SET/cams.json $W/ && break; sleep 30; done
for A in $ARMS; do
  [ -s $W/out/$A/alpha.json ] && { echo "[$A already rendered]"; continue; }
  SRC=${PLY_OF:-}; SRC=$(echo " $SRC " | grep -o " $A=[^ ]*" | cut -d= -f2)   # PLY_OF="E0=E L0=L": arm E0 renders E.ply (no second download)
  if [ -n "$SRC" ] && [ -s $W/$SRC.ply ]; then ln -f $W/$SRC.ply $W/$A.ply; else for i in $(seq 60); do rsync -a $WS_SSH:$SITE/$SET/$A.ply $W/ && break; sleep 30; done; fi
  XV=CAM_EXTRA_$A
  python /content/code/colab/render_cams.py $W/$A.ply $W/cams.json $W/out/$A ${CAM_EXTRA:-} ${!XV:-} 2>&1 | tail -3
  echo "[$A rc=${PIPESTATUS[0]} $(date +%T)]"; echo " ${PLY_OF:-} " | grep -q "=$A " || rm -f $W/$A.ply
done
for i in $(seq 60); do rsync -a $W/out $WS_SSH:$SITE/$SET/ && { echo "PUSHED_WS $SET"; break; }; sleep 30; done
if [ -n "${EVAL_SET:-}" ]; then
  python -c "import lpips" 2>/dev/null || pip install -q lpips
  for k in views masks; do bash /content/code/colab/fetch.sh work/$EVAL_SET/${k}_h.tar $W >/dev/null; tar xf $W/${k}_h.tar -C $W && rm $W/${k}_h.tar; done
  rsync -a "$WS_SSH:$SITE/$EVAL_SET/holdout_${EVAL_SET#in}.json" $W/holdout.json
  for A in $ARMS; do [ -s $W/$A.ply ] || for i in $(seq 60); do rsync -a $WS_SSH:$SITE/$SET/$A.ply $W/ && break; sleep 30; done
    (cd /content/code/colab && python eval_ply2.py $W/$A.ply $W/holdout.json $W $W/out/$A/eval_test.json --save_dir $W/out/$A/cmp_test --save_every 10 | tail -1); rm -f $W/$A.ply; done
  for i in $(seq 60); do rsync -a $W/out $WS_SSH:$SITE/$SET/ && { echo "PUSHED_EVAL $SET"; break; }; sleep 30; done
fi
bash /content/code/colab/gsplat_cache.sh save
echo "[done $(date +%T)]"
echo CHAIN_DONE
} > /content/cams_job.log 2>&1
