#!/usr/bin/env bash
# Colour fit of a trained model to prepared crops, then the VM stays ready for viewer checks. Env: PLY, TF, PPISP, CROPS, MASKS (tars in the landing zone), CLIP, OUT (all under $SITE unless a tar), STEPS, FITARGS. Log /content/viewfix.log.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K; export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"; W=/content/fit; mkdir -p $W/data
{
echo "[start $(date +%T)]"
( pip install -q playwright; apt-get install -y -qq libegl1 libgles2 fonts-noto-cjk; python -m playwright install --with-deps chromium ) > /content/pw_install.log 2>&1 &
bash /content/code/colab/setup_vm.sh 2>&1 | tail -2
for f in $PLY $TF $PPISP $CLIP; do rsync -a $WS_SSH:$SITE/$f $W/; done
for t in $CROPS $MASKS; do bash /content/code/colab/fetch.sh $t $W && tar xf $W/$(basename $t) -C $W/data && rm $W/$(basename $t); done; ls $W $W/data; echo "[data $(date +%T)]"
python /content/code/colab/colour_fit.py $W/$(basename $PLY) $W/$(basename $TF) $W/$(basename $PPISP) - $W/data $W/$(basename $OUT) --crops $W/data/crops --clip $W/$(basename $CLIP) --steps $STEPS $FITARGS --save $W/pics 2>&1 | grep --line-buffered -v -i warn
[ -s $W/$(basename $OUT) ] && rsync -a $W/$(basename $OUT) $WS_SSH:$SITE/$OUT && rsync -a --mkpath $W/pics/ $WS_SSH:$SITE/${OUT%.ply}_pics/ && echo "FIT_PUSHED $(date +%T)" || echo "FIT_FAILED"
wait; tail -1 /content/pw_install.log; echo JOB_DONE
} > /content/viewfix.log 2>&1
