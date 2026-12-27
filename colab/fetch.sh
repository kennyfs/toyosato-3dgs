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
for t in $(seq 1 ${FETCH_TRIES:-40}); do rsync -a --partial "$WS_SSH:drive/$1" "$2/" 2>/dev/null && [ -s "$2/$(basename "$1")" ] && exit 0; sleep 30; done
echo "FETCH_FAILED $1"; exit 1
