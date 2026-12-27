#!/usr/bin/env bash
# Model light meter for the viewer auto exposure (colab/meter_cams.py): cube faces at every auto exposure point, rendered
# from the model of the point's cell. In: $SITE/meter/cams_{0,1,2}.json (viewer_cells2/meter_prep.py); models
# 0 = inEb_out/Eb/run.ply, 1 = inT_out/T/run.ply, 2 = inLb_out/Lb/LbV.ply. Out: $SITE/meter/res_{cell}.json.
# Log /content/meter.log, ends with METER_DONE (or METER_FAILED lines).
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
B=/content/meter; mkdir -p $B
get() { for i in 1 2 3 4 5; do rsync -a $WS_SSH:$SITE/$1 $2 && return 0; sleep 20; done; echo "FETCH_FAILED $1"; return 1; }
{
echo "[meter start $(date +%T)]"
bash /content/code/colab/setup_vm.sh 2>&1 | tail -1
cd /content/code
for c in 0 1 2; do
  case $c in 0) S=inEb_out/Eb/run.ply;; 1) S=inT_out/T/run.ply;; 2) S=inLb_out/Lb/LbV.ply;; esac
  get meter/cams_$c.json $B/ && get $S $B/m$c.ply || { echo "METER_FAILED fetch $c"; continue; }
  python3 colab/meter_cams.py $B/m$c.ply $B/cams_$c.json $B/res_$c.json 2>&1 | tail -3 || echo "METER_FAILED render $c"
  [ -s $B/res_$c.json ] && for i in 1 2 3; do rsync -a $B/res_$c.json $WS_SSH:$SITE/meter/ && break; sleep 20; done
  rm -f $B/m$c.ply
done
echo "[meter done $(date +%T)]"
echo METER_DONE
} > /content/meter.log 2>&1
