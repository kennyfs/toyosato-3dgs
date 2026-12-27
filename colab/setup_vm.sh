#!/usr/bin/env bash
# Common Colab VM setup (idempotent). Expects /content/rclone.conf, /content/xfer_key, /content/code.tar (scripts/colab_launch.sh).
# vm.env gives SITE and GD (the site's rclone remote, e.g. ${GD:-gd:} or gk:).
set -uo pipefail
mkdir -p /root/.config/rclone && cp -f /content/rclone.conf /root/.config/rclone/rclone.conf; chmod 600 /root/.config/rclone/rclone.conf
# no rclone on the VM: Colab revokes a runtime soon after a process named rclone runs (google-colab-cli issue 364,
# since 2026-12-12); jobs fetch files from the workstation with colab/fetch.sh
mkdir -p /root/.ssh && cp /content/xfer_key /root/.ssh/xfer && chmod 600 /root/.ssh/xfer
mkdir -p /content/code && tar xf /content/code.tar -C /content/code
[ -f /content/code/vm.env ] && { set -a; . /content/code/vm.env; set +a; }
if [ "${NEED_DETECT:-0}" = 1 ]; then
  python -c "import ultralytics" 2>/dev/null || pip install -q ultralytics open_clip_torch 2>&1 | tail -1
  mkdir -p /content/models && [ -f /content/models/yolo11l-seg.pt ] || curl -fsSL -o /content/models/yolo11l-seg.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11l-seg.pt
fi
[ "${NO_GSPLAT:-0}" = 1 ] && { echo SETUP_OK; exit 0; }
python -c "import gsplat" 2>/dev/null || pip install -q gsplat==1.5.3 2>&1 | tail -1
# gsplat JIT cache per GPU architecture (a compile takes ~270 s on an L4 VM and ~15 min on a 2-core T4 VM):
# restored here when the Drive has one; colab/gsplat_cache.sh saves it after the first compile on a new GPU type.
bash /content/code/colab/gsplat_cache.sh restore
python -c "import tyro, torchmetrics, tensorly" 2>/dev/null || pip install -q tyro torchmetrics ninja tensorly 2>&1 | tail -1  # simple_trainer deps (not in the Colab image)
echo SETUP_OK
