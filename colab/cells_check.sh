#!/usr/bin/env bash
# Run cells_check.py on the VM. Env: VDIR (site under the landing zone $SITE/), SCENE (one or several ids), POSES (json in $SITE/). Screenshots go to $SITE/${VDIR}_shots/${SUB:-}. Log /content/cells_check.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K; export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
{
echo "[start $(date +%T)] $VDIR $SCENE"; rm -rf /content/shots
for i in $(seq 20); do rsync -a $WS_SSH:$SITE/$VDIR/ /content/site/ && rsync -a $WS_SSH:$SITE/$POSES /content/poses.json && break; sleep 15; done
python -c "import playwright" 2>/dev/null || pip install -q playwright
apt-get install -y -qq libegl1 libgles2 > /dev/null 2>&1; python -m playwright install --with-deps chromium > /content/pw_install.log 2>&1 || tail -5 /content/pw_install.log
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}
[ -s /content/site/index.html ] && [ -s /content/poses.json ] || { echo "[PULL_FAILED] CHAIN_DONE"; exit 1; }
cp -r /content/site/index.html /content/index.orig; for sc in $SCENE; do cp /content/index.orig /content/site/index.html; python /content/code/colab/cells_check.py /content/site /content/poses.json /content/shots/$sc $sc 2>&1; done
cp /content/cells_check.log /content/shots/log.txt; for i in 1 2 3 4 5; do rsync -a --mkpath /content/shots/ $WS_SSH:$SITE/${VDIR}_shots/${SUB:-} && { echo PUSHED_WS; break; }; sleep 15; done
echo "[done $(date +%T)]"; echo CHAIN_DONE
} > /content/cells_check.log 2>&1
