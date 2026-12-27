#!/usr/bin/env bash
# Diagnostic renders on one VM: gsplat renders of several models at fixed cameras (cams_multi_job.sh for each SET in $SETS,
# arms "<SET>:<ARM> ..." in $ARMS_OF_<SET>), then browser shots of viewer scenes (cells_check.sh). Env: SETS, ARMS_<SET>,
# CAM_EXTRA_<ARM>, VDIR, SCENE, POSES. Log /content/diag.log, ends with DIAG_DONE CHAIN_DONE.
{
echo "[start $(date +%T)]"
[ -n "${SCENE:-}" ] && { bash /content/code/colab/cells_check.sh; grep -v "^\s*$" /content/cells_check.log | grep -v CHAIN_DONE | tail -40; }   # browser shots first (quick to look at)
for S in ${SETS:-}; do V=ARMS_$S; SET=$S ARMS="${!V}" bash /content/code/colab/cams_multi_job.sh; tail -4 /content/cams_job.log | grep -v CHAIN_DONE; mv /content/cams /content/cams_$S; done
echo "[done $(date +%T)]"
} > /content/diag.log 2>&1
echo "DIAG_DONE CHAIN_DONE" >> /content/diag.log   # the watcher stops the session at CHAIN_DONE: only here
