#!/usr/bin/env bash
# First job of a session for speed work on Spirula: Vulkan build, packages, profiler check. Log /content/setup.log, ends with SETUP_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K; export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"; W=/content/arm; mkdir -p $W /etc/vulkan/icd.d
{
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm,clocks.max.mem --format=csv,noheader; nproc; free -g | sed -n 2p; df -h /content | tail -1; ldd --version | head -1
which nvcc nsys ncu; nvcc --version | tail -2; ls -d /usr/local/cuda* /opt/nvidia/*; cat /proc/driver/nvidia/params 2>/dev/null | grep -i -E "Restrict|Profil"
[ -s /etc/vulkan/icd.d/nvidia_icd.json ] || echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json
( bash /content/code/colab/setup_vm.sh 2>&1 | tail -1; python -c "import lpips" 2>/dev/null || pip install -q lpips ) &
bash /content/code/colab/fetch.sh work/spirula_build.tar $W; apt-get -qq update >/dev/null; apt-get -qq install -y libvulkan1 >/dev/null 2>&1
mkdir -p /content/spirula/src && tar xf $W/spirula_build.tar -C /content/spirula/src && rm $W/spirula_build.tar
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-} XDG_RUNTIME_DIR=/tmp; /content/spirula/src/build_vulkan/spirula --help 2>&1 | head -2
wait; echo "[setup] SETUP_DONE"
} > /content/setup.log 2>&1
