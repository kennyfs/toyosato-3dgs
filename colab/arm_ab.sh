#!/usr/bin/env bash
# Capture/route experiment with Spirula: several training sets ("arms") scored on ONE fixed test set.
# Input on the workstation (rrsync landing zone): $SITE/$SET/ with transforms_<ARM>.json, holdout_<ARM>.json,
# trainview_<ARM>.json, points.ply; image and mask tars staged as drive/work/$SET/{views,masks}_<SEG>.tar (scripts/xfer_stage.sh).
# Output: $SITE/${SET}_out/<ARM>/ (run.ply, eval_test.json, eval_trainview.json, cmp_test/) on the workstation.
# No rclone on the VM (Colab revokes the runtime, google-colab-cli issue 364): files come via colab/fetch.sh.
# FLOOR values that start with "-" must use --opt=value (argparse). Env: ARMS (default "A B"), STEPS (default 4800 = 6 passes: Spirula uses views/800 images per step), CAP (1000000),
#      MASK_MODE (ignore; segment_and_ignore with colab/sky_masks.py), BG_FLAGS ("--background-mode skybox --background-transparency-suppression none" for exteriors),
#      SEGS (tars to fetch), FLOOR (optional "--floor_z Z --box x0,y0,x1,y1" for eval_ply2.py), SP_EXTRA (all arms),
#      EVAL_PLYS ("B=lib1_out/B/run.ply ...": also score these older models on holdout.json), SP_EXTRA_<ARM> (one arm only, e.g. SP_EXTRA_F="--floater-suppression moderate").
#      STEPS_<ARM>, CAP_<ARM> (one arm only), TRAIN_TIMEOUT (default 3h, per arm), SAVE_EVERY (steps between checkpoints: a run that hits the timeout keeps the last one).
#      TOPVIEW (set to "on" or "on --zcut 0.6 --cell 0.05 ...": also a top-down map top.jpg per arm, colab/top_view.py).
# Log: /content/arm_ab.log, ends with CHAIN_DONE. A *.done file per arm lets a restarted job skip finished arms.
set -a; . /content/code/vm.env; set +a
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
export RCLONE_CONFIG=/content/rclone.conf
SET=${SET:?}; STEPS=${STEPS:-4800}; CAP=${CAP:-1000000}; W=/content/arm; D=$W/data; LOG=/content/arm_ab.log
{
echo "[start $(date +%T)] SET=$SET STEPS=$STEPS CAP=$CAP ARMS=${ARMS:-A B}"
bash /content/code/colab/setup_vm.sh 2>&1 | tail -2
mkdir -p $D
for i in 1 2 3 4 5; do rsync -a $WS_SSH:$SITE/$SET/ $D/ && break; sleep 20; done
for s in ${SEGS:?}; do
  for kind in views masks; do
    [ -f $D/.got_${kind}_$s ] && continue
    for t in $(seq 1 40); do   # the workstation may still be uploading (masks come last): wait up to 20 min
      bash /content/code/colab/fetch.sh work/$SET/${kind}_$s.tar $W >/dev/null
      [ -s $W/${kind}_$s.tar ] && break; sleep 30; done
    tar xf $W/${kind}_$s.tar -C $D && rm $W/${kind}_$s.tar && touch $D/.got_${kind}_$s
  done
done
echo "[data $(date +%T)] $(find $D/images -name '*.jpg' | wc -l) images, $(find $D/masks -name '*.png' | wc -l) masks"
B=/content/spirula/src/build_vulkan/spirula
mkdir -p /etc/vulkan/icd.d
[ -s /etc/vulkan/icd.d/nvidia_icd.json ] || echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=/usr/lib64-nvidia:${LD_LIBRARY_PATH:-} XDG_RUNTIME_DIR=/tmp
if [ ! -x $B ]; then
  bash /content/code/colab/fetch.sh work/spirula_build.tar $W
  apt-get -qq update >/dev/null; apt-get -qq install -y libvulkan1 >/dev/null 2>&1
  mkdir -p /content/spirula/src && tar xf $W/spirula_build.tar -C /content/spirula/src && rm $W/spirula_build.tar
fi
$B --help > /dev/null 2>&1 || { echo SPIRULA_MISSING; echo CHAIN_DONE; exit 1; }
python -c "import gsplat" 2>/dev/null || pip install -q gsplat==1.5.3
python -c "import lpips" 2>/dev/null || pip install -q lpips
for V in ${ARMS:-A B}; do
  O=$W/out_$V; R=$W/runs; TL=/content/arm_train_$V.log
  [ -f $O/.done ] && { echo "[$V already done]"; continue; }
  mkdir -p $O
  if [ -s $O/run.ply ]; then echo "[$V has run.ply: eval only]"; else
  rm -rf "$R/${V:?}"
  cp $D/transforms_$V.json $D/transforms.json
  XV=SP_EXTRA_$V; XTRA=${!XV:-}; [ -n "$XTRA" ] && echo "[$V extra flags: $XTRA]"
  SV=STEPS_$V; ST=${!SV:-$STEPS}; [ "$ST" != "$STEPS" ] && echo "[$V steps: $ST]"
  CV=CAP_$V; CP=${!CV:-$CAP}; [ "$CP" != "$CAP" ] && echo "[$V cap: $CP]"
  echo "[$V train $(date +%T)] $(python -c "import json;print(len(json.load(open('$D/transforms.json'))['frames']))") views"
  # no kai_spguard here: it matches processes by --data DIR, which every arm shares, so it killed the NEXT arm;
  # the viewer is disabled, and timeout is the safety net if Spirula ever lingers
  timeout ${TRAIN_TIMEOUT:-3h} $B train 3dgs --data $D --data-format nerfstudio --output-dir-prefix $R --output-dir-name $V \
     --num-iterations $ST --cap-max $CP --mask-mode ${MASK_MODE:-ignore} --scene-center none \
     ${BG_FLAGS:---background-transparency-suppression random} --steps-per-save ${SAVE_EVERY:-100000} --disable-viewer 1 --keep-viewer-alive 0 \
     ${SP_EXTRA:-} ${XTRA:-} --lang en 2>&1 | stdbuf -oL tr '\r' '\n' | grep --line-buffered -vE "^\s*$" \
     | sed -unE '1~40{p;b}; /rror|nan|NaN|aved|xport|omplete|ailed|emory/p' > $TL
  echo "[$V TRAIN_RC=${PIPESTATUS[0]} $(date +%T)]"; tail -2 $TL
  PLY=$R/$V/run.ply; [ -s $PLY ] || PLY=$(find $R/$V -name "*.ply" -size +1M | sort | tail -1)
  [ -s "$PLY" ] || { echo "NO_PLY $V"; continue; }
  cp $PLY $O/run.ply
  SKYW=$(find $R/$V -name background.webp | head -1); [ -n "$SKYW" ] && cp $SKYW $O/sky.webp   # skybox (BG_FLAGS --background-mode skybox): the viewer draws it
  fi
  cd /content/code/colab
  python eval_ply2.py $O/run.ply $D/holdout_$V.json $D $O/eval_test.json --save_dir $O/cmp_test --save_every 15 ${FLOOR:-} | tail -1
  python eval_ply2.py $O/run.ply $D/trainview_$V.json $D $O/eval_trainview.json --save_dir $O/cmp_trainview --save_every 30 ${FLOOR:-} | tail -1
  echo "[$V eval done $(date +%T)]"
  [ -n "${TOPVIEW:-}" ] && python top_view.py $O/run.ply $O/top.jpg --cams $D/transforms_$V.json ${TOPVIEW#on} 2>&1 | tail -6
  mkdir -p /tmp/outdir/${SET}_out && rsync -a /tmp/outdir/${SET}_out $WS_SSH:$SITE/   # rrsync cannot create missing parents
  for i in 1 2 3 4 5; do rsync -a $O/ $WS_SSH:$SITE/${SET}_out/$V/ && { echo "PUSHED_WS $V"; break; }; sleep 30; done
  touch $O/.done
done
for q in ${EVAL_PLYS:-}; do   # score models trained earlier on this set's holdout (NAME=path under $SITE in the landing zone)
  V=${q%%=*}; O=$W/out_$V; mkdir -p $O; for i in 1 2 3 4 5; do rsync -a $WS_SSH:$SITE/${q#*=} $O/run.ply && break; sleep 20; done
  (cd /content/code/colab && python eval_ply2.py $O/run.ply $D/holdout.json $D $O/eval_test.json --save_dir $O/cmp_test --save_every 15 ${FLOOR:-} | tail -1); rm -f $O/run.ply
  for i in 1 2 3 4 5; do rsync -a $O/ $WS_SSH:$SITE/${SET}_out/$V/ && { echo "PUSHED_EVAL $V"; break; }; sleep 20; done
done
bash /content/code/colab/gsplat_cache.sh save
echo "[done $(date +%T)]"
echo CHAIN_DONE
} > $LOG 2>&1
