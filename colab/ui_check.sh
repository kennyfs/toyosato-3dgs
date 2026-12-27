#!/usr/bin/env bash
# Run viewer/tools/ui_check.py on the VM. Env: VDIR (site under the landing zone $SITE/), SCENE (a scene with view cells, optional), PLAIN (a scene without, optional), ONLY (desktop,phone,cells,picture,bench; default all). Screenshots and log.txt go to $SITE/${VDIR}_ui/. Log /content/ui_check.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K; export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
{
echo "[start $(date +%T)] $VDIR"
for i in $(seq 20); do rsync -a $WS_SSH:$SITE/$VDIR/ /content/site/ && break; sleep 15; done
python -c "import playwright" 2>/dev/null || pip install -q playwright
apt-get install -y -qq libegl1 libgles2 fonts-noto-cjk > /dev/null 2>&1; python -m playwright install --with-deps chromium > /content/pw_install.log 2>&1 || tail -5 /content/pw_install.log
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}
[ -s /content/site/index.html ] || { echo "[PULL_FAILED] CHAIN_DONE"; exit 1; }
timeout 3000 python /content/code/viewer/tools/ui_check.py /content/site /content/ui ${SCENE:+--scene $SCENE} ${PLAIN:+--plain $PLAIN} ${ONLY:+--only $ONLY} 2>&1; echo "ui_check exit $?"
cp /content/ui_check.log /content/ui/log.txt; for i in 1 2 3 4 5; do rsync -a /content/ui/ $WS_SSH:$SITE/${VDIR}_ui/ && { echo PUSHED_WS; break; }; sleep 15; done
echo "[done $(date +%T)]"; echo CHAIN_DONE
} > /content/ui_check.log 2>&1
