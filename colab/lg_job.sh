#!/usr/bin/env bash
# Learned matching of upright views on a GPU (lg_pairs.py). Env: SET (landing zone $SITE/$SET with v.tar), OUT (name of the result, .npz). Log /content/lg_job.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
W=/content/lg; mkdir -p $W/v
{
echo "[start $(date +%T)] SET=$SET"
which rsync >/dev/null || (apt-get -qq update && apt-get -qq install -y rsync) >/dev/null 2>&1
[ -d /content/LightGlue ] || git clone -q --depth 1 https://github.com/cvg/LightGlue.git /content/LightGlue; pip install -q kornia 2>&1 | tail -1
for i in $(seq 20); do rsync -a $WS_SSH:$SITE/$SET/v.tar $W/ && break; sleep 20; done
tar xf $W/v.tar -C $W/v; echo "[data $(date +%T) $(ls $W/v | wc -l) files]"
python /content/code/colab/lg_pairs.py $W/v $W/$OUT.npz 2>&1 | grep -v Warning
for i in $(seq 20); do rsync -a $W/$OUT.npz $WS_SSH:$SITE/$SET/ && { echo "PUSHED_WS $OUT"; break; }; sleep 20; done
echo CHAIN_DONE
} > /content/lg_job.log 2>&1
