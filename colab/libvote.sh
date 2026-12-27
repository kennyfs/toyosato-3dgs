#!/usr/bin/env bash
# Delete sitting people from a library model by votes (ply_vote.py). $SITE/shrink/{${VT:-masks_vote}.tar}, $SITE/$SET/{TAG.ply path in PLY} -> $SITE/shrink/OUT.ply (+ .vote.json).
# Env: VT (vote mask tar, masks_vote), PLY (below $SITE), TF (transforms, below $SITE), OUT, FRAC (0.5). Log /content/libvote.log, ends with LIBVOTE_DONE.
set -a; . /content/code/vm.env; set +a; K=/content/xfer_key
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"; W=/content/libvote; mkdir -p $W
{
echo "[start $(date +%T)]"; python3 -c "import gsplat" 2>/dev/null || bash /content/code/colab/setup_vm.sh 2>&1 | tail -3; rsync -a $WS_SSH:$SITE/$PLY $W/in.ply && rsync -a $WS_SSH:$SITE/$TF $W/tf.json || echo FETCH_FAILED
[ -d $W/masks_vote ] || { rsync -a $WS_SSH:$SITE/shrink/${VT:-masks_vote}.tar $W/ && tar xf $W/${VT:-masks_vote}.tar -C $W && rm $W/${VT:-masks_vote}.tar; }; echo "vote masks $(find $W/masks_vote -name '*.png' | wc -l)"
cd /content/code && python3 -u colab/ply_vote.py $W/in.ply $W/tf.json $W/masks_vote $W/$OUT.ply --scale 2 --frac ${FRAC:-0.5} && rsync -a $W/$OUT.ply $W/$OUT.ply.vote.json $W/$OUT.ply.votes.npz $WS_SSH:$SITE/shrink/ && echo "[$OUT pushed $(date +%T)]" || echo LIBVOTE_FAILED
} > /content/libvote.log 2>&1
echo LIBVOTE_DONE >> /content/libvote.log
