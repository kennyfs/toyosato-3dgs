#!/usr/bin/env bash
# Fetch training data ahead of colab/multi_ab.sh: every tar of $TARS (under drive/work/$SET/) -> /content/multi/data_<name without .tar> with a .ready mark. Log /content/prefetch.log, ends with PREFETCH_DONE.
set -a; . /content/code/vm.env; set +a; K=/content/xfer_key; W=/content/multi; mkdir -p $W
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
{
for t in $TARS; do D=$W/data_${t%.tar}; [ -f $D/.ready ] && continue; mkdir -p $D; echo "[$t $(date +%T)]"
  bash /content/code/colab/fetch.sh work/$SET/$t $W > /dev/null && tar xf $W/$t -C $D && rm $W/$t && touch $D/.ready && echo "[$t ready $(date +%T)]" || echo "FETCH_FAILED $t"; done
} > /content/prefetch.log 2>&1
echo PREFETCH_DONE >> /content/prefetch.log
