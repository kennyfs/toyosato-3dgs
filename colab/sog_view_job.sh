#!/usr/bin/env bash
# Viewer SOG files for scenes the workstation built as SPZ. For each TAG=SRC in $MODELS (SRC: PLY path under $SITE): fetch the PLY,
# drop Gaussians beyond 2000 m (as the SPZ build), k-d split into ceil(n/750000) parts (scripts/ply_split.py: the same parts as the
# SPZ files), PlayCanvas SOG v2 per part (splat-transform -w --sog-version 2: Spark 2.4 reads only SOG v1/v2), then check the
# compression: decode the SOG parts (and the SPZ parts $SITE/$SPZ_DIR/TAG_i.spz now in use) back to PLY and render
# $SITE/$SET/cams_TAG.json from the PLY, the SPZ and the SOG (render_cams.py --use_gain 1).
# Pushes $SITE/$SET/sog/TAG_i.sog, TAG.json (part sizes) and $SITE/$SET/out/TAG/{ply,spz,sog}/. Env: SET, MODELS, SPZ_DIR (dl_ST/scenes).
# Log /content/sogv.log, ends with SOGV_DONE.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
export LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH XDG_RUNTIME_DIR=/tmp
W=/content/sogv; mkdir -p $W/sog $W/out; ST=/content/st/node_modules/.bin/splat-transform; SPZ_DIR=${SPZ_DIR:-dl_ST/scenes}
get() { for i in 1 2 3 4 5; do rsync -a $WS_SSH:$SITE/$1 $2 && return 0; sleep 20; done; echo "FETCH_FAILED $1"; return 1; }
push() { for i in 1 2 3 4 5 6; do rsync -a "$@" && return 0; sleep 20; done; echo "PUSH_FAILED $*"; return 1; }
{
echo "[start $(date +%T)] SET=$SET MODELS=$MODELS"
bash /content/code/colab/setup_vm.sh 2>&1 | tail -2
# splat-transform -w needs a Vulkan driver for WebGPU (a VM that never built Spirula has none)
[ -f /etc/vulkan/icd.d/nvidia_icd.json ] || { apt-get -qq update >/dev/null; apt-get -qq install -y libvulkan1 >/dev/null 2>&1; mkdir -p /etc/vulkan/icd.d
  echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json; }
command -v node >/dev/null || { curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >/dev/null && apt-get -qq install -y nodejs >/dev/null; }
[ -x $ST ] || { mkdir -p /content/st && cd /content/st && npm init -y >/dev/null && npm install --silent @playcanvas/splat-transform; }
$ST --version 2>&1 | head -1
for M in $MODELS; do
  T=${M%%=*}; SRC=${M#*=}; D=$W/$T; mkdir -p $D; echo "[$T fetch $(date +%T)] $SRC"
  get $SRC $D/src.ply || continue; get $SET/cams_$T.json $D/cams.json || continue
  cd /content/code && python3 - "$D" <<'EOF' || { echo "[$T CLEAN_FAILED]"; continue; }
import sys, numpy as np; sys.path.insert(0, "scripts"); from gs_xform import read_ply, write_ply
d = sys.argv[1]; hd, _, X = read_ply(d + "/src.ply"); k = (np.abs(X[:, :3]) < 2000).all(1); write_ply(d + "/clean.ply", hd, X[k])
print("n", len(X), "dropped beyond 2000 m", int((~k).sum()))
EOF
  rm -f $D/src.ply; N=$(grep -a -m1 '^element vertex' $D/clean.ply | awk '{print $3}'); KP=$(( (N + 749999) / 750000 ))
  python3 scripts/ply_split.py $D/clean.ply $KP $D/part || { echo "[$T SPLIT_FAILED]"; continue; }
  cp $D/part.json $W/sog/$T.json; ok=1; sogs=""; spzs=""
  for i in $(seq 0 $((KP - 1))); do
    t0=$(date +%s); $ST -w --sog-version 2 $D/part_$i.ply $W/sog/${T}_$i.sog > $D/st_$i.log 2>&1; rc=$?
    [ $rc -eq 0 ] && [ -s $W/sog/${T}_$i.sog ] || { echo "[$T part $i SOG_FAILED rc=$rc]"; tail -5 $D/st_$i.log; ok=0; break; }
    echo "  $T part $i: $(stat -c %s $W/sog/${T}_$i.sog) bytes, $(( $(date +%s) - t0 )) s"; rm -f $D/part_$i.ply; sogs="$sogs $W/sog/${T}_$i.sog"
    get $SPZ_DIR/${T}_$i.spz $D/ && spzs="$spzs $D/${T}_$i.spz"
  done
  [ $ok = 1 ] || continue
  push $W/sog/${T}_*.sog $W/sog/$T.json $WS_SSH:$SITE/$SET/sog/ && echo "[$T PUSHED_SOG $(date +%T)]"
  # compression check: the same cameras through the PLY, the SPZ in use and the SOG (each decoded by splat-transform)
  $ST -w $sogs $D/sogdec.ply > $D/dec.log 2>&1 || { echo "[$T SOG decode failed]"; tail -3 $D/dec.log; }
  [ -n "$spzs" ] && { $ST -w $spzs $D/spzdec.ply > $D/dec2.log 2>&1 || { echo "[$T SPZ decode failed]"; tail -3 $D/dec2.log; }; }
  for v in clean:ply spzdec:spz sogdec:sog; do
    [ -s $D/${v%%:*}.ply ] || continue
    python3 colab/render_cams.py $D/${v%%:*}.ply $D/cams.json $W/out/$T/${v#*:} --w 960 --h 540 --fov 90 --use_gain 1 2>&1 | tail -1
  done
  push $W/out/$T $WS_SSH:$SITE/$SET/out/ && echo "[$T PUSHED_RENDERS $(date +%T)]"
  rm -rf $D
done
echo "[done $(date +%T)]"
} > /content/sogv.log 2>&1
echo SOGV_DONE >> /content/sogv.log; echo CHAIN_DONE >> /content/sogv.log
