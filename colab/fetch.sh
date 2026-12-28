#!/usr/bin/env bash
# fetch.sh RELPATH DESTDIR: copy one file that the jobs used to read from the site's Drive (${GD}RELPATH) to DESTDIR,
# from the workstation landing zone (drive/RELPATH there) over rsync/ssh. Since 2026-12-12 Colab revokes a runtime soon
# after a process named rclone runs on it (google-colab-cli issue 364), so nothing on the VM runs rclone any more;
# scripts/xfer_stage.sh puts the files in the landing zone. Retries for up to 20 min (the workstation may still be staging).
set -uo pipefail
[ -f /content/code/vm.env ] && { set -a; . /content/code/vm.env; set +a; }
K=/content/xfer_key; chmod 600 $K
export RSYNC_RSH="ssh -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
mkdir -p "$2"
# One ssh stream brings about 5 MB/s, eight about 23 MB/s: files split by scripts/xfer_parts.sh (NAME.parts/00..07 + size) come in parallel.
b=$(basename "$1"); p="$2/.$b.parts"
if rsync -a "$WS_SSH:drive/$1.parts/size" "$p/" 2>/dev/null; then
  for i in 0 1 2 3 4 5 6 7; do (for t in 1 2 3; do rsync -a --partial "$WS_SSH:drive/$1.parts/0$i" "$p/" 2>/dev/null && exit 0; sleep 5; done; exit 1) & done; wait
  cat "$p"/0? > "$2/$b.tmp" 2>/dev/null; n=$(stat -c %s "$2/$b.tmp" 2>/dev/null); w=$(cat "$p/size"); rm -rf "$p"
  [ "$n" = "$w" ] && mv "$2/$b.tmp" "$2/$b" && exit 0
  rm -f "$2/$b.tmp"; echo "parts of $1 incomplete ($n of $w bytes): one stream instead"
fi
for t in $(seq 1 ${FETCH_TRIES:-40}); do rsync -a --partial "$WS_SSH:drive/$1" "$2/" 2>/dev/null && [ -s "$2/$(basename "$1")" ] && exit 0; sleep 30; done
echo "FETCH_FAILED $1"; exit 1
