#!/usr/bin/env bash
# On the VM: models of the same place, all scored on arm HOLD's holdout photos after a fitted tone curve (eval_ply2.py --tone), whatever their training photos looked like. The photos must be there already (arm HOLD trained here).
# Env: SET, HOLD, JOBS="NAME=PLY[=HOLDOUT_JSON] ..." (paths below $SITE; HOLDOUT_JSON: the same photos with that model's own poses), EVERY. -> $SITE/${SET}_out/tone_$HOLD/NAME.json + NAME/*.jpg; log /content/tone_eval.log, ends with TONE_DONE.
set -a; . /content/code/vm.env; set +a; K=/content/xfer_key; chmod 600 $K; export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
W=/content/tone_$HOLD; mkdir -p $W; {
python3 -c "import gsplat, lpips" 2>/dev/null || { bash /content/code/colab/setup_vm.sh 2>&1 | tail -2; pip install -q lpips; }
D=$(ls -d /content/multi/d_$HOLD /content/multi/data_${HOLD}_* 2>/dev/null | head -1); [ -n "$D" ] || { echo "NO_PHOTOS of $HOLD"; JOBS=; }; echo "photos in $D"
for J in $JOBS; do IFS== read -r N P H <<< "$J"; H=${H:-$SET/holdout_$HOLD.json}
  rsync -a $WS_SSH:$SITE/$P $W/$N.ply && rsync -a $WS_SSH:$SITE/$H $W/h_$N.json || { echo "FETCH_FAILED $N"; continue; }
  (cd /content/code/colab && python3 eval_ply2.py $W/$N.ply $W/h_$N.json $D $W/$N.json --tone --save_dir $W/$N --save_every ${EVERY:-4}) > $W/$N.log 2>&1; echo "$N rc $? $(date +%T) $(tail -n 1 $W/$N.log | cut -c1-300)"
  rsync -a --mkpath $W/$N.json $WS_SSH:$SITE/${SET}_out/tone_$HOLD/$N.json && rsync -a --mkpath $W/$N/ $WS_SSH:$SITE/${SET}_out/tone_$HOLD/$N/ || echo "PUSH_FAILED $N"; done; } > /content/tone_eval.log 2>&1; echo TONE_DONE >> /content/tone_eval.log
