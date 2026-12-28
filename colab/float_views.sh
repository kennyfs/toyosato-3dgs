#!/usr/bin/env bash
# ${TOOL:-float_views}.py on the VM. Env: CAMS (below $SITE), JOBS="NAME=PLY(below $SITE) ...", DIR (below $SITE, for the results). Log /content/float_views.log, ends with FLOAT_DONE.
set -a; . /content/code/vm.env; set +a; K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"; W=/content/fviews; mkdir -p $W
{
echo "[start $(date +%T)]"; python3 -c "import gsplat" 2>/dev/null || bash /content/code/colab/setup_vm.sh 2>&1 | tail -3
rsync -a $WS_SSH:$SITE/$CAMS $W/cams.json || echo FETCH_FAILED
for J in $JOBS; do N=${J%%=*}; [ -s $W/$N.ply ] || rsync -a $WS_SSH:$SITE/${J#*=} $W/$N.ply || { echo "FETCH_FAILED $N"; continue; }
  (cd /content/code/colab && python3 -u ${TOOL:-float_views}.py $W/$N.ply $W/cams.json $W/$N.npz) 2>&1 | tail -3; rsync -a $W/$N.npz $WS_SSH:$SITE/$DIR/ && echo "[$N pushed $(date +%T)]"; done
} > /content/${TOOL:-float_views}.log 2>&1
echo FLOAT_DONE >> /content/${TOOL:-float_views}.log
