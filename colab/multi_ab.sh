#!/usr/bin/env bash
# Several Spirula trainings side by side on one GPU: colab/multi_ab.py (its docstring lists the settings). Log $LOG (/content/multi_ab.log), ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K; export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"; W=/content/arm; LOG=${LOG:-/content/multi_ab.log}; mkdir -p $W
{
B=/content/spirula/src/build_vulkan/spirula; mkdir -p /etc/vulkan/icd.d
[ -s /etc/vulkan/icd.d/nvidia_icd.json ] || echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-} XDG_RUNTIME_DIR=/tmp
( bash /content/code/colab/setup_vm.sh 2>&1 | tail -1; python -c "import lpips" 2>/dev/null || pip install -q lpips ) &
if [ ! -x $B ]; then
  bash /content/code/colab/fetch.sh work/spirula_build.tar $W; apt-get -qq update >/dev/null; apt-get -qq install -y libvulkan1 >/dev/null 2>&1
  mkdir -p /content/spirula/src && tar xf $W/spirula_build.tar -C /content/spirula/src && rm $W/spirula_build.tar
fi
$B --help > /dev/null 2>&1 || { echo SPIRULA_MISSING; echo CHAIN_DONE; exit 1; }
python -u /content/code/colab/multi_ab.py
bash /content/code/colab/gsplat_cache.sh save
} > $LOG 2>&1
grep -q CHAIN_DONE $LOG || echo CHAIN_DONE >> $LOG
