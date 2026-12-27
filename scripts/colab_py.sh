#!/usr/bin/env bash
# Run a local Python file on a Colab session: over `colab ssh` (does not queue behind the kernel, seldom drops), else through `exec`.
# Usage: COLAB_ACCOUNT=<name> colab_py.sh SESSION FILE.py [SECONDS]
set -uo pipefail; cd "$(dirname "$0")/.."; S=$1 F=$2 T=${3:-40}; o=$(mktemp); trap 'rm -f $o' EXIT
exec 9> /tmp/colab_ssh_$(id -u)_${COLAB_ACCOUNT:-x}_$S.lock; flock -w 90 9      # Colab allows one ssh connection per session (HTTP 429)
for i in 1 2 3; do timeout $((T + 10)) scripts/colabw ssh -s "$S" -- "cd /content && timeout $T python3 - && echo COLAB_PY_OK" < "$F" > "$o" 2> "$o.err"; grep -q COLAB_PY_OK "$o" && { grep -v COLAB_PY_OK "$o"; rm -f "$o.err"; exit 0; }
  grep -q Traceback "$o.err" && { cat "$o" "$o.err"; rm -f "$o.err"; exit 1; }; sleep 4; done      # an error of the script itself: do not run it again
tail -n 2 "$o.err" >&2; rm -f "$o.err"; timeout $((T + 20)) scripts/colabw exec -s "$S" --timeout "$T" -f "$F" 2>&1 | grep -v '^\[colab\]'
