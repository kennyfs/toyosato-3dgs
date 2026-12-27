#!/usr/bin/env bash
# vis_check.py on the VM. Env: VDIR (site with shots.json under $SITE/), REFS, NEW, Q. Pictures to $SITE/vfast/check/. Log /content/vis_check.log, ends with CHECK_DONE.
set -a; . /content/code/vm.env; set +a; export RSYNC_RSH="ssh -i /content/xfer_key -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
{ rsync -a --delete $WS_SSH:$SITE/$VDIR/ /content/vfsite/; python -c "import playwright" 2>/dev/null || pip install -q playwright
[ -d /root/.cache/ms-playwright ] || { apt-get install -y -qq libegl1 libgles2 fonts-noto-cjk > /dev/null 2>&1; python -m playwright install --with-deps chromium > /content/pw_install.log 2>&1 || tail -5 /content/pw_install.log; }
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}; rm -rf /content/vfout; timeout 500 python /content/${PYF:-code/colab/vis_check.py} /content/vfsite /content/vfout ${REFS:-v0} ${NEW:-v1} "${Q:-}" "${RQ:-}" ${DPR:-1}; echo "exit $?"; rsync -a /content/vfout/ $WS_SSH:$SITE/vfast/check/; } > /content/vis_check.log 2>&1; echo CHECK_DONE >> /content/vis_check.log
