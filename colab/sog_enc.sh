#!/usr/bin/env bash
# Encode viewer parts that sog_nearfar.py + sog_recenter.py cut on the workstation: $SITE/sogv2/rc/TAG_*.ply -> $SITE/sogv2/sog/TAG_*.sog (splat-transform, SOG v2: Spark 2.4 reads only v1/v2).
# Runs beside a training. Env: TAGS. Log /content/sog_enc.log, ends with SOG_ENC_DONE.
set -a; . /content/code/vm.env; set +a; K=/content/xfer_key
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15" LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-} XDG_RUNTIME_DIR=/tmp
{
echo "[start $(date +%T)] $TAGS"; ST=/content/st/node_modules/.bin/splat-transform; W=/content/enc; mkdir -p $W/sog
mkdir -p /etc/vulkan/icd.d; [ -s /etc/vulkan/icd.d/nvidia_icd.json ] || echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json   # k-means runs on the GPU
ldconfig -p | grep -q libvulkan.so.1 || { apt-get -qq update >/dev/null; apt-get -qq install -y libvulkan1 >/dev/null 2>&1; }
command -v node >/dev/null || { curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >/dev/null && apt-get -qq install -y nodejs >/dev/null; }
[ -x $ST ] || { mkdir -p /content/st && cd /content/st && npm init -y >/dev/null && npm install --silent @playcanvas/splat-transform; }
for T in $TAGS; do
  rsync -a "$WS_SSH:$SITE/sogv2/rc/${T}_*.ply" $W/ || { echo "FETCH_FAILED $T"; continue; }
  for f in $W/${T}_*.ply; do n=$(basename $f .ply); $ST -w --sog-version 2 $f $W/sog/$n.sog > $W/$n.log 2>&1 && [ -s $W/sog/$n.sog ] || { echo "SOG_FAILED $n"; tail -3 $W/$n.log; }; rm -f $f; done
  rsync -a $W/sog/${T}_*.sog $WS_SSH:$SITE/sogv2/sog/ && echo "[$T pushed $(date +%T)]"
done
} > /content/sog_enc.log 2>&1
echo SOG_ENC_DONE >> /content/sog_enc.log
