#!/usr/bin/env bash
# jump_check.py on the VM. Env: BUILDS (site folders under $SITE/, space separated; named by the folder). Pictures and log to $SITE/jump/. Log /content/jump_check.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a; export RSYNC_RSH="ssh -i /content/xfer_key -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
{ chmod 600 /content/xfer_key; for b in $BUILDS; do rsync -a --delete $WS_SSH:$SITE/$b/ /content/$b/ & done; ( python -c "import playwright" 2>/dev/null || pip install -q playwright; [ -d /root/.cache/ms-playwright ] || { apt-get install -y -qq libegl1 libgles2 fonts-noto-cjk > /dev/null 2>&1; python -m playwright install --with-deps chromium > /content/pw_install.log 2>&1 || tail -5 /content/pw_install.log; } ) & wait
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}; rm -rf /content/jump; mkdir -p /content/jump
timeout 900 python -u /content/code/colab/jump_check.py /content/jump $(for b in $BUILDS; do echo $b=/content/$b; done) 2>&1; echo "exit $?"
cp /content/jump_check.log /content/jump/log.txt; rsync -a /content/jump/ $WS_SSH:$SITE/jump/ && echo PUSHED_WS; echo CHAIN_DONE; } > /content/jump_check.log 2>&1
