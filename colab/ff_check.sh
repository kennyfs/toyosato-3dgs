#!/usr/bin/env bash
# Prepare a Colab VM for viewer/tools/ff_check.py: Firefox (Mozilla's own build), geckodriver, selenium, Chromium for comparison, and the
# viewer folder $SITE/$VDIR -> /content/site. Then runs ff_check.py with $FF_ARGS when set. Log /content/ff_check.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K; export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
{
echo "[start $(date +%T)] $VDIR"
( for i in $(seq 10); do rsync -a --delete $WS_SSH:$SITE/$VDIR/ /content/site/ && break; sleep 15; done; [ -s /content/site/index.html ] || echo PULL_FAILED ) &
( apt-get -qq update > /dev/null 2>&1; apt-get install -y -qq libegl1 libgles2 libgl1-mesa-dri libgtk-3-0 libdbus-glib-1-2 libxt6 libasound2 xvfb fonts-noto-cjk > /content/apt.log 2>&1 || apt-get install -y -qq libegl1 libgles2 libgl1-mesa-dri libgtk-3-0t64 libdbus-glib-1-2 libxt6 libasound2t64 xvfb fonts-noto-cjk > /content/apt.log 2>&1 || tail -3 /content/apt.log
  python -m pip install -q selenium playwright 2>&1 | tail -1; python -m playwright install --with-deps chromium > /content/pw_install.log 2>&1 || tail -3 /content/pw_install.log ) &
( curl -fsSL -o /content/firefox.tar "https://download.mozilla.org/?product=firefox-latest-ssl&os=linux64&lang=en-US" && tar xf /content/firefox.tar -C /content && /content/firefox/firefox --version || echo "FIREFOX MISSING"
  V=$(curl -fsSL -o /dev/null -w '%{url_effective}' https://github.com/mozilla/geckodriver/releases/latest | sed 's|.*/||'); curl -fsSL "https://github.com/mozilla/geckodriver/releases/download/$V/geckodriver-$V-linux64.tar.gz" | tar xz -C /usr/local/bin && geckodriver --version | head -1 || echo "GECKODRIVER MISSING" ) &
wait; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; ls /usr/lib64-nvidia/ 2>/dev/null | grep -i -E "egl|gles" | tr '\n' ' '
echo "SETUP_OK $(date +%T)"
[ -n "${FF_ARGS:-}" ] && timeout 1500 python /content/code/viewer/tools/ff_check.py $FF_ARGS 2>&1
echo CHAIN_DONE
} > /content/ff_check.log 2>&1
