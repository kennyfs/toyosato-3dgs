#!/usr/bin/env bash
# gsplat's JIT-compiled CUDA extension, cached per GPU architecture: ${GD}work/env/torch_ext_gsplat_<TAG>.tgz, read on the VM
# from the workstation landing zone (drive/work/env/, colab/fetch.sh; no rclone on the VM, google-colab-cli issue 364)
# Usage (on the VM): gsplat_cache.sh restore | save      (save uploads only when the Drive has no file for this GPU)
set -uo pipefail
[ -f /content/code/vm.env ] && { set -a; . /content/code/vm.env; set +a; }
export RCLONE_CONFIG=${RCLONE_CONFIG:-/content/rclone.conf}
case "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" in
  *L4*) TAG=sm89;; *T4*) TAG=sm75;; *A100*) TAG=sm80;; *) TAG=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr -c 'A-Za-z0-9\n' '_');; esac
F=torch_ext_gsplat_$TAG.tgz; R=${GD:-gd:}work/env
if [ "$1" = restore ]; then
  [ -d /root/.cache/torch_extensions ] && exit 0
  FETCH_TRIES=1 bash /content/code/colab/fetch.sh work/env/$F /content >/dev/null
  [ -s /content/$F ] && { mkdir -p /root/.cache && tar xzf /content/$F -C /root/.cache && echo "gsplat cache restored ($TAG)"; }
  S=$(python3 -c "import importlib.util as u; print(u.find_spec('gsplat').submodule_search_locations[0])") && cp /content/code/colab/gsplat_csrc.py $S/csrc.py
  python3 -c "import torch; from gsplat import csrc" 2>&1 | tail -1 | grep . && { echo "the cached gsplat does not load: it will compile"; rm -f $S/csrc.py; }
else
  ls /root/.cache/torch_extensions/*/gsplat_cuda/*.so > /dev/null 2>&1 || exit 0
  K=/content/xfer_key; RS="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes"
  rsync -e "$RS" -q "$WS_SSH:drive/work/env/$F" /tmp/ 2>/dev/null && exit 0   # already staged
  tar czf /content/$F -C /root/.cache torch_extensions && rsync -e "$RS" -q /content/$F "$WS_SSH:drive/work/env/"; echo "gsplat cache saved ($TAG; on the workstation: copy it to the Drive)"
fi
exit 0
