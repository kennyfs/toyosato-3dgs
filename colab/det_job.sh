#!/usr/bin/env bash
# People and bags in the training photos (det_people.py). Env: SETS="NAME:TAR[:k/n] ..." (TAR = drive/work path with images/VIEW/KEY.jpg).
# Results: $SITE/det/NAME[_k].jsonl.gz, pushed after every set. Log /content/det_job.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
W=/content/det; mkdir -p $W /tmp/outdir/det
{
echo "[start $(date +%T)] $SETS"
pip install -q ultralytics open_clip_torch 2>&1 | tail -2
cd $W
for s in $SETS; do IFS=: read -r NM TAR PT <<< "$s"; PT=${PT:-0/1}; O=/tmp/outdir/det/$NM$([ "$PT" = 0/1 ] || echo _${PT%/*}).jsonl.gz
  rm -rf $W/img; mkdir -p $W/img; bash /content/code/colab/fetch.sh $TAR $W || continue
  tar xf $W/$(basename $TAR) -C $W/img --wildcards 'images/*' && rm $W/$(basename $TAR); echo "[$NM photos ready $(date +%T)] $(find $W/img -name '*.jpg' | wc -l)"
  python /content/code/colab/det_people.py $W/img/images $O --part $PT > /content/det_$NM.log 2>&1; echo "[$NM rc=$? $(date +%T)] $(tail -n 1 /content/det_$NM.log)"
  for i in $(seq 20); do rsync -a /tmp/outdir/det $WS_SSH:$SITE/ && { echo "PUSHED $NM $(date +%T)"; break; }; sleep 20; done
done
echo CHAIN_DONE
} > /content/det_job.log 2>&1
