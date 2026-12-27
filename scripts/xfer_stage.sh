#!/usr/bin/env bash
# Stage files for Colab jobs in the landing zone: $XFER/drive/RELPATH = ${GD}RELPATH (colab/fetch.sh reads them there).
# Usage: xfer_stage.sh RELPATH [LOCAL_FILE]   (with LOCAL_FILE: hard link/copy it; without: download it from ${GD}RELPATH)
set -uo pipefail
cd "$(dirname "$0")/.." && . ./env.sh >/dev/null
R=$1; D=$XFER/drive/$(dirname "$R"); mkdir -p "$D"; F=$D/$(basename "$R")
[ -s "$F" ] && { echo "staged already: $R"; exit 0; }
if [ -n "${2:-}" ]; then ln -f "$2" "$F" 2>/dev/null || cp "$2" "$F"
else rclone copy "${GD}$R" "$D/" 2>&1 | grep -v client_id; fi
[ -s "$F" ] && echo "staged: $R ($(du -h "$F" | cut -f1))" || { echo "STAGE_FAILED $R"; exit 1; }
