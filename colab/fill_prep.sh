#!/usr/bin/env bash
# Only the window filling of colab/fill_job.sh: tune the present model on these photos (clip_tune.py), fill blown-out colours (clip_fill.py), then stop so that the result can be looked at.
# The photos end up in /content/multi/data_<TAR without .tar>/images_f with a .ready mark, where colab/multi_ab.py trains on them without fetching again.
# Env: SET (landing zone: fill.json with the poses FILL_PLY was trained on, clip.json), FILL_PLY (under $SITE), TAR (under drive/work/$SET/), TUNE_STEPS. Log /content/fill_prep.log, ends with CHAIN_DONE.
set -a; . /content/code/vm.env; set +a; set -uo pipefail
K=/content/xfer_key; chmod 600 $K; export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
W=/content/multi; D=$W/data_${TAR%.tar}; mkdir -p $D $W/set
{
echo "[start $(date +%T)]"; bash /content/code/colab/setup_vm.sh 2>&1 | tail -1
for i in $(seq 10); do rsync -a $WS_SSH:$SITE/$SET/ $W/set/ && rsync -a $WS_SSH:$SITE/$FILL_PLY $W/fill.ply && break; sleep 15; done
bash /content/code/colab/fetch.sh work/$SET/$TAR $W > /dev/null && tar xf $W/$TAR -C $D && rm $W/$TAR || { echo "FETCH_FAILED CHAIN_DONE"; exit 1; }
echo "[data $(date +%T)]"
python /content/code/colab/clip_tune.py $W/fill.ply $W/set/fill.json $W/set/clip.json $D $W/tuned --steps $TUNE_STEPS --workers $(nproc) > /content/clip_tune.log 2>&1 || { tail -5 /content/clip_tune.log; echo "TUNE_FAILED CHAIN_DONE"; exit 1; }
echo "[tuned $(date +%T)]"; tail -2 /content/clip_tune.log
python /content/code/colab/clip_fill.py $W/tuned/run.ply $W/set/fill.json $W/set/clip.json $D images_f --workers $(nproc) > /content/clip_fill.log 2>&1; tail -2 /content/clip_fill.log
[ "$(find $D/images_f -name '*.jpg' | wc -l)" = "$(python -c "import json;print(len(json.load(open('$W/set/fill.json'))['frames']))")" ] || { echo "FILL_FAILED CHAIN_DONE"; exit 1; }
echo "[filled $(date +%T)]"
D=$D python - <<'PY'
import glob, os, random, numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
D = os.environ["D"]; random.seed(3); P = random.sample(sorted(p[len(D) + 10:] for p in glob.glob(D + "/images_f/*/*.jpg")), 2500); L = lambda s, p, n: np.asarray(Image.open(f"{D}/{s}/{p}").convert("RGB").resize((n, n)))
c = lambda p: (float((np.abs(L("images_f", p, 180).astype(int) - L("images_s", p, 180)).max(2) > 12).mean()), p)
with ThreadPoolExecutor(12) as x: R = sorted(x.map(c, P), reverse=True)
print("changed share p50/90/99", np.percentile([r[0] for r in R], [50, 90, 99]).round(3)); os.makedirs("/content/fill_out", exist_ok=True)
S = R[:4] + R[40:44] + R[150:154] + R[400:404]; open("/content/fill_out/list.txt", "w").write("\n".join(f"{a:.3f} {p}" for a, p in S))
for k in range(4): Image.fromarray(np.vstack([np.hstack([L(s, p, 620) for _, p in S[4 * k:4 * k + 4]]) for s in ("images_s", "images_f")])).save(f"/content/fill_out/sheet{k}.jpg", quality=92)
PY
rsync -a /content/fill_out/ $WS_SSH:$SITE/${SET}_fill/ && echo SHEETS_PUSHED; touch $D/.ready; rsync -a $W/tuned/run.ply $WS_SSH:$SITE/${SET}_fill/tuned.ply
tar cf $W/filled.tar -C $D images_f && rsync -a $W/filled.tar $WS_SSH:drive/work/$SET/filled.tar && rm $W/filled.tar && echo "FILLED_PUSHED $(date +%T)"
bash /content/code/colab/gsplat_cache.sh save; echo CHAIN_DONE
} > /content/fill_prep.log 2>&1
