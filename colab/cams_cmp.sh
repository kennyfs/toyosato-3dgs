#!/usr/bin/env bash
# Render several PLYs at the same cameras beside a training. $SITE/$DIR/{cams.json,TAG.ply} -> $SITE/$DIR/out/TAG/. Env: DIR, TAGS, RARGS (render_cams.py options). Log /content/cams_cmp.log, ends with CAMS_CMP_DONE.
set -a; . /content/code/vm.env; set +a; K=/content/xfer_key
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"; W=/content/cmp_$(basename $DIR); mkdir -p $W/out
{
echo "[start $(date +%T)] $TAGS"; rsync -a $WS_SSH:$SITE/$DIR/cams.json $W/ || echo FETCH_FAILED cams
for T in $TAGS; do
  rsync -a $WS_SSH:$SITE/$DIR/$T.ply $W/ || { echo "FETCH_FAILED $T"; continue; }
  (cd /content/code/colab && python render_cams.py $W/$T.ply $W/cams.json $W/out/$T ${RARGS:---w 960 --h 720}) 2>&1 | tail -2; rm -f $W/$T.ply
  rsync -a $W/out/$T $WS_SSH:$SITE/$DIR/out/ && echo "[$T pushed $(date +%T)]"
done
} > /content/cams_cmp.log 2>&1
echo CAMS_CMP_DONE >> /content/cams_cmp.log
