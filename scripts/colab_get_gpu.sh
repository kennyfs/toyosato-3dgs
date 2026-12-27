#!/usr/bin/env bash
# Try to get a Colab GPU session periodically (each attempt <= ~60 s, user rule). On success launch a job.
# Usage: [ONLY_ACCOUNTS="A"] [SOLO_MIN=30] colab_get_gpu.sh SESSION GPU[,GPU...] MAX_MIN INTERVAL_S colab/JOB.sh [ENV=VAL ...]
# (GPUs tried in order each round; MAX_MIN must exceed SOLO_MIN for the second account to be tried at all)
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd); [ -f "$here/../local.env" ] && . "$here/../local.env"
S=$1; GPU=$2; MAXMIN=$3; IV=$4; JOB=$5; shift 5
# Account order: ONLY_ACCOUNTS (as given) or all COLAB_ACCOUNTS sorted by compute-unit balance, richest first.
# For the first SOLO_MIN minutes (default 30) only the first account is tried, so the other one stays free for a
# second GPU later; after that every account is tried each round and the first one that gets a GPU is used.
if [ -n "${ONLY_ACCOUNTS:-}" ]; then ACCTS=$ONLY_ACCOUNTS; else
  ACCTS=$(for acct in ${COLAB_ACCOUNTS:?set COLAB_ACCOUNTS in local.env}; do
    b=$(COLAB_ACCOUNT=$acct timeout 60 $here/colabw usage 2>/dev/null | grep -i balance | grep -oE '[0-9]+(\.[0-9]+)?' | head -1)
    echo "${b:-0} $acct"; done | sort -rn | awk '{printf "%s ", $2}')
  echo "accounts by balance: $ACCTS"
fi
start=$(date +%s); end=$(( start + MAXMIN*60 )); solo_end=$(( start + ${SOLO_MIN:-30}*60 ))
while [ "$(date +%s)" -lt "$end" ]; do
  if [ "$(date +%s)" -lt "$solo_end" ]; then try=${ACCTS%% *}; else try=$ACCTS; fi
  for g in ${GPU//,/ }; do
  for acct in $try; do
    out=$(COLAB_ACCOUNT=$acct COLAB_CLI_ASSIGN_RETRIES=0 COLAB_CLI_REQUEST_TIMEOUT=55 timeout 70 $here/colabw new -s "$S" --gpu "$g" 2>&1 | tail -1)
    echo "$(date +%H:%M:%S) $g $acct: ${out: -60}"
    if COLAB_ACCOUNT=$acct $here/colabw sessions 2>&1 | grep -q "\[$S\]"; then
      echo "GOT $g on $acct"; COLAB_ACCOUNT=$acct $here/colab_launch.sh "$S" "$JOB" "$@"; echo "ACCOUNT=$acct GPU=$g"; exit 0
    fi
  done
  done
  sleep "$IV"
done
echo "NO_GPU after $MAXMIN min"; exit 1
