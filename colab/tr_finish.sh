#!/usr/bin/env bash
# On the VM, after the own-exposure model of a whole part (Tr) is trained: its photos' exposures, its colours baked to the viewer's curve, then its scores in light beside older models.
# Env: N (arm), SET, STEPS and GAIN (bake), OTHERS ("NAME:XM:PLY under $SITE ..."). Log /content/tr_finish.log, ends with FINISH_DONE.
set -a; . /content/code/vm.env; set +a; K=/content/xfer_key; export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"; O=/content/multi/out_$N; {
python3 - $N <<'P' && rsync -a --mkpath /content/ppisp.npy $WS_SSH:$SITE/${SET}_out/$N/ppisp.npy || echo PPISP_FAILED
import json, os, sys, tarfile
n = sys.argv[1]; f = max((p for p in (f"/content/multi/runs/{n}/{n}.tar", f"/content/ck/{n}F/{n}.tar") if os.path.exists(p)), key=os.path.getmtime); t = tarfile.open(f); print("checkpoint", f, "step", json.load(t.extractfile("state.json"))["step"]); open("/content/ppisp.npy", "wb").write(t.extractfile("eng.ppisp.params.npy").read())
P
ln -sfn $(ls -d /content/multi/data_${N}*_* | head -1) /content/multi/data_${N}_all      # light_eval.sh looks for that name
python3 /content/code/colab/bake_curve.py $O/run.ply /content/multi/set/transforms_$N.json /content/${N}C.ply --steps ${STEPS:-5000} --lr .002 --gain ${GAIN:-.5} --save /content/bake_$N 2>&1 | grep --line-buffered -v Warn; [ -s /content/${N}C.ply ] && rsync -a /content/${N}C.ply $WS_SSH:$SITE/${SET}_out/$N/${N}C.ply && rsync -a /content/bake_$N/ $WS_SSH:$SITE/${SET}_out/$N/bake/ && echo "BAKED_PUSHED $(date +%T)" || echo BAKE_FAILED
for J in $N:srgb:- $OTHERS; do IFS=: read -r a xm p <<< "$J"; SRC=$p; [ "$p" = - ] && SRC=${SET}_out/$a/run.ply; SET=$SET HOLD=$N TARS="$TARS" JOBS="$a:$xm" SRC=$SRC EVERY=${EVERY:-6} bash /content/code/colab/light_eval.sh; grep -v "^LIGHT_DONE" /content/light_eval.log | tail -2; done
} > /content/tr_finish.log 2>&1; echo FINISH_DONE >> /content/tr_finish.log
