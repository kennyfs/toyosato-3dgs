#!/usr/bin/env bash
# Encode recentred PLY parts to SOG v2 ($SITE/sogv2/rc/$TAG_*.ply -> $SITE/sogv2/sog/), wait until the workstation has built
# the viewer scene (marker file $SITE/$VDIR/$READY), then browser shots (view_job.sh: VDIR, GROUPS_V).
# Log /content/scene.log; ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
export RSYNC_RSH="ssh -i /content/xfer_key -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"; chmod 600 /content/xfer_key
ST=/content/st/node_modules/.bin/splat-transform; W=/content/sogv2; mkdir -p $W/in $W/sog
{
echo "[start $(date +%T)] $TAG"
[ -f /etc/vulkan/icd.d/nvidia_icd.json ] || { apt-get -qq update >/dev/null; apt-get -qq install -y libvulkan1 >/dev/null 2>&1; mkdir -p /etc/vulkan/icd.d
  echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json; }
command -v node >/dev/null || { curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >/dev/null && apt-get -qq install -y nodejs >/dev/null; }
[ -x $ST ] || { mkdir -p /content/st && cd /content/st && npm init -y >/dev/null && npm install --silent @playcanvas/splat-transform; }
for i in 1 2 3; do rsync -a --include="${TAG}_*.ply" --exclude='*' $WS_SSH:$SITE/sogv2/rc/ $W/in/ && break; sleep 20; done
for f in $W/in/${TAG}_*.ply; do b=$(basename $f .ply); timeout 20m $ST -w --sog-version 2 $f $W/sog/$b.sog > $W/sog/$b.log 2>&1 && [ -s $W/sog/$b.sog ] && rsync -a $W/sog/$b.sog $WS_SSH:$SITE/sogv2/sog/ && echo "$b ok" || { echo "SOG_FAILED $b"; tail -3 $W/sog/$b.log; }; done
echo "[encoded $(date +%T)]"
for i in $(seq 60); do rsync -a $WS_SSH:$SITE/$VDIR/$READY /content/ 2>/dev/null && break; sleep 10; done
[ -f /content/$READY ] || echo "SCENE_NOT_READY"
} > /content/scene.log 2>&1
[ -f /content/$READY ] && bash /content/code/colab/view_job.sh && grep -v CHAIN_DONE /content/view.log >> /content/scene.log
echo "[done $(date +%T)] CHAIN_DONE" >> /content/scene.log
