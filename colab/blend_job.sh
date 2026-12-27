#!/usr/bin/env bash
# Render cameras in a packed Blender world on the Colab GPU, push the EXRs to the landing zone, then hand over to colab/wait_job.sh so the same
# session trains on them. Env: BSET (landing zone $SITE/$BSET: world.blend, render_cams.py, rest.json; results go to $SITE/$BSET/exr/), SPP,
# BTAR (drive/work path of the Blender tar), plus everything wait_job.sh / arm_ab.sh need (SET, ARMS, ...). Log /content/arm_ab.log until the training starts.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
W=/content/blend; mkdir -p $W/set $W/exr
{
echo "[render start $(date +%T)]"
apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libegl1 libxkbcommon0 libsm6 >/dev/null 2>&1
bash /content/code/colab/fetch.sh $BTAR $W >/dev/null; tar xf $W/$(basename $BTAR) -C $W && rm $W/$(basename $BTAR)
for i in $(seq 20); do rsync -a --exclude exr $WS_SSH:$SITE/$BSET/ $W/set/ && break; sleep 20; done
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}
( while [ ! -e $W/stop ]; do sleep 45; rsync -a --exclude '.tmp*' $W/exr/ $WS_SSH:$SITE/$BSET/exr/ 2>/dev/null; done ) & P=$!
$W/blender-4.2.3-linux-x64/blender -b $W/set/world.blend -P $W/set/render_cams.py -- $W/set/rest.json $W/exr --device ${BDEV:-OPTIX} --spp ${SPP:-32} > $W/blender.log 2>&1 &
R=$!
for i in $(seq 60); do sleep 5; grep -qE "^device (OPTIX|CUDA)|WARNING: no GPU|rror" $W/blender.log && break; done
if ! grep -qE "^device (OPTIX|CUDA)" $W/blender.log; then kill $R; grep -E "device|no |WARNING|rror" $W/blender.log | head -5; echo "[BLENDER_HAS_NO_GPU] CHAIN_DONE"; exit 1; fi
grep -E "^device" $W/blender.log
while kill -0 $R 2>/dev/null; do sleep 30; echo "[render $(date +%T)] $(grep -a 'per camera' $W/blender.log | tail -1)"; done
grep -aE "RENDER_DONE|rror" $W/blender.log | tail -3; touch $W/stop; wait $P
for i in $(seq 10); do rsync -a --exclude '.tmp*' $W/exr/ $WS_SSH:$SITE/$BSET/exr/ && { echo "[PUSHED_EXR $(date +%T)]"; break; }; sleep 20; done
rsync -a $W/blender.log $WS_SSH:$SITE/$BSET/exr/
rm -rf $W
} > /content/arm_ab.log 2>&1
[ -e $W ] || exec bash /content/code/colab/wait_job.sh
