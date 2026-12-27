#!/usr/bin/env bash
# The same views of several models, to compare them off the filmed path (render_cams.py). Env: CAMS and PLYS (space separated), both below $SITE/shrink/; OUT (folder). Pictures: $SITE/cams_ab/OUT/NAME/. Log /content/cams_ab.log, ends with CAMS_DONE.
set -a; . /content/code/vm.env; set +a; K=/content/xfer_key
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"; W=/content/cams_ab; mkdir -p $W /tmp/outdir/cams_ab/$OUT
{
python3 -c "import gsplat" 2>/dev/null || bash /content/code/colab/setup_vm.sh 2>&1 | tail -3
rsync -a $WS_SSH:$SITE/shrink/$CAMS $W/ || echo FETCH_FAILED; rsync -a /tmp/outdir/cams_ab $WS_SSH:$SITE/
for p in $PLYS; do n=$(basename $p .ply); rsync -a $WS_SSH:$SITE/shrink/$p $W/ && python3 /content/code/colab/render_cams.py $W/$p $W/$CAMS /tmp/outdir/cams_ab/$OUT/$n && rsync -a /tmp/outdir/cams_ab/$OUT/$n $WS_SSH:$SITE/cams_ab/$OUT/ && echo "[$n pushed]" || echo "FAILED $n"; done
} > /content/cams_ab.log 2>&1
echo CAMS_DONE >> /content/cams_ab.log
