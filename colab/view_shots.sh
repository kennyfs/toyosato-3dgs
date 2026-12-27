#!/usr/bin/env bash
# view_shots.py on the VM. Env: VDIR (site with shots.json under $SITE/), SCENES. Pictures to $SITE/${VDIR}_shots/. Log /content/view_shots_$TAG.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K; export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
{
for i in 1 2 3 4 5; do rsync -a --delete $WS_SSH:$SITE/$VDIR/ /content/vsite/ && break; sleep 10; done
python -c "import playwright" 2>/dev/null || pip install -q playwright
[ -d /root/.cache/ms-playwright ] || { apt-get install -y -qq libegl1 libgles2 fonts-noto-cjk > /dev/null 2>&1; python -m playwright install --with-deps chromium > /content/pw_install.log 2>&1 || tail -5 /content/pw_install.log; }
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}; rm -rf /content/vshots
timeout 1500 python /content/code/colab/view_shots.py /content/vsite /content/vshots $SCENES 2>&1; echo "exit $?"
for i in 1 2 3 4 5; do rsync -a /content/vshots/ $WS_SSH:$SITE/${VDIR}_shots/ && { echo PUSHED_WS; break; }; sleep 10; done; echo CHAIN_DONE
} > /content/view_shots.log 2>&1
