#!/usr/bin/env bash
# On the VM: models of the same place whose photos were converted differently, all scored on one set of holdout photos (eval_ply2.py --light). Env: SET, HOLD (arm whose holdout_*.json and tar hold the
# neutral photos), TARS ("R.tar masks.tar"), JOBS="NAME:XM ..." -> $SITE/${SET}_out/NAME/light_$HOLD.json; log /content/light_eval.log, ends with LIGHT_DONE.
set -a; . /content/code/vm.env; set +a; K=/content/xfer_key; chmod 600 $K; export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
W=/content/light_$HOLD; mkdir -p $W/p; {
python3 -c "import gsplat, lpips" 2>/dev/null || { bash /content/code/colab/setup_vm.sh 2>&1 | tail -2; pip install -q lpips; }
D=$(ls -d /content/multi/data_${HOLD}_* 2>/dev/null | head -1); [ -n "$D" ] && [ -e $D/.ready ] || { D=$W/d; mkdir -p $D; for t in $TARS; do [ -e $W/$t.ok ] || { bash /content/code/colab/fetch.sh work/$SET/$t $W && tar xf $W/$t -C $D && rm $W/$t && touch $W/$t.ok; }; done; }
rsync -a $WS_SSH:$SITE/$SET/holdout_$HOLD.json $W/ || echo FETCH_FAILED
for J in $JOBS; do N=${J%%:*}; P=/content/multi/out_$N/run.ply; [ -s $P ] || { P=$W/p/$N.ply; [ -s $P ] || rsync -a $WS_SSH:$SITE/${SRC:-${SET}_out/$N/run.ply} $P || { echo "no model $N"; continue; }; }
  (cd /content/code/colab && python3 eval_ply2.py $P $W/holdout_$HOLD.json $D $W/$N.json --light ${J#*:} --save_dir $W/cmp_$N --save_every ${EVERY:-6}) 2>&1 | tail -1 | sed "s|^|$N |"
  rsync -a $W/$N.json $WS_SSH:$SITE/${SET}_out/$N/light_$HOLD.json; rsync -a $W/cmp_$N/ $WS_SSH:$SITE/${SET}_out/$N/cmp_light_$HOLD/; done; } > /content/light_eval.log 2>&1; echo LIGHT_DONE >> /content/light_eval.log
