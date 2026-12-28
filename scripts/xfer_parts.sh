#!/usr/bin/env bash
# Split big files of the landing zone so that colab/fetch.sh can bring them in eight parallel streams (about 4x faster than one).
# Usage: xfer_parts.sh RELPATH...   ($XFER/drive/RELPATH -> RELPATH.parts/00..07 + size; skipped below 150 MB or when up to date)
# The parts take as much space again: delete RELPATH.parts when no session needs the file any more.
set -euo pipefail; cd "$(dirname "$0")/.."; [ -n "${XFER:-}" ] || . ./env.sh >/dev/null
for r in "$@"; do
  f=$XFER/drive/$r; d=$f.parts; [ -s "$f" ] || { echo "missing: $r"; exit 1; }; n=$(stat -c %s "$f"); [ "$n" -ge 150000000 ] || continue
  [ -s "$d/size" ] && [ "$d/size" -nt "$f" ] && [ "$(cat "$d/size")" = "$n" ] && continue
  rm -rf "$d.tmp" "$d"; mkdir "$d.tmp"; split -n 8 -d "$f" "$d.tmp/"; echo "$n" > "$d.tmp/size"; mv "$d.tmp" "$d"; echo "split: $r ($((n >> 20)) MB)"
done
