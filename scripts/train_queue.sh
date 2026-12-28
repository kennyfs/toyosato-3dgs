#!/usr/bin/env bash
# The training queue (colab/multi_ab.sh) of a Colab session, from the workstation. Settings are checked before anything is sent.
# Usage: COLAB_ACCOUNT=<name> [REF=interior] PHOTOS="transforms.json [holdout.json]" [SET=in2F: big photo tars are split for a faster download] train_queue.sh SESSION add FILE        lines NAME|STEPS|CAP|TAR|EXTRA FLAGS|MEANT (colab/queue_check.py)
#        COLAB_ACCOUNT=<name> train_queue.sh SESSION cancel NAME [NAME ...]         names given in "add"; the queue ends its own training
#        COLAB_ACCOUNT=<name> train_queue.sh SESSION end                            the queue program ends itself when nothing runs or waits (e.g. to start a newer one)
#        COLAB_ACCOUNT=<name> train_queue.sh SESSION log [LINES]
set -euo pipefail; cd "$(dirname "$0")/.."; S=$1 C=$2; shift 2; t=$(mktemp --suffix=.py); trap 'rm -f "$t"' EXIT
case $C in
  add) python3 colab/queue_check.py "${REF:?set REF to exterior, interior or library}" "$1" || { echo "nothing queued"; exit 1; }
       python3 scripts/turn_gaps.py ${PHOTOS:?set PHOTOS to the transforms.json (and holdout.json) of the photos to train on} || { echo "nothing queued"; exit 1; }   # blurred photos of the turns stay in
       [ "$(grep -c '|' "$1")" -le 3 ] || { echo "more than three runs at a time: nothing queued"; exit 1; }
       [ -z "${SET:-}" ] || cut -d'|' -f4 "$1" | tr '+' '\n' | sort -u | sed "s#^#work/$SET/#" | xargs -r scripts/xfer_parts.sh
       python3 - "$1" > "$t" <<'P'
import sys; L = [l for l in open(sys.argv[1]).read().splitlines() if "|" in l]
print(f"import os\np = '/content/queue.txt'; o = open(p).read().splitlines() if os.path.exists(p) else []\nnew = [l for l in {L!r} if l not in o]\nopen(p, 'a').write(''.join(l + chr(10) for l in new)); print(len(new), 'queued')")
P
       ;;
  cancel) printf '%s\n' "$@" | grep -qvE '^[A-Za-z0-9_]+$' && { echo "names only"; exit 1; }; echo "open('/content/cancel.txt', 'a').write('$*'.replace(' ', chr(10)) + chr(10)); print('asked the queue to cancel: $*')" > "$t" ;;
  end) echo "open('/content/cancel.txt', 'a').write('QUEUE_END' + chr(10)); print('asked the queue to end when it is empty')" > "$t" ;;
  log) echo "print(''.join(open('/content/multi_ab.log').readlines()[-${1:-15}:]))" > "$t" ;;
  *) sed -n 2,7p "$0"; exit 1 ;;
esac
scripts/colab_py.sh "$S" "$t" 40 2>&1 | grep -v "Permanently added"
