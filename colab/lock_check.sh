#!/usr/bin/env bash
# lock_check.py on the VM. Env: VDIR (site under $SITE/). Pictures to $SITE/${VDIR}_lock/. Log /content/lock_check.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a; export RSYNC_RSH="ssh -i /content/xfer_key -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15" LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}
{ rsync -a --delete $WS_SSH:$SITE/$VDIR/ /content/locksite/; timeout 900 python /content/code/colab/lock_check.py /content/locksite /content/lockshots 2>&1; echo "exit $?"
cp /content/lock_check.log /content/lockshots/log.txt; rsync -a /content/lockshots/ $WS_SSH:$SITE/${VDIR}_lock/ && echo PUSHED_WS; echo CHAIN_DONE; } > /content/lock_check.log 2>&1
