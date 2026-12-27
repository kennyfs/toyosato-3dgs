#!/usr/bin/env bash
# Progress of every running Colab training: scripts/train_progress.sh
cd "$(dirname "$0")/.." && . ./env.sh > /dev/null 2>&1
for a in ${COLAB_ACCOUNTS:?}; do
  L=$(COLAB_ACCOUNT=$a timeout 60 scripts/colabw sessions 2>/dev/null | grep -oE '^\[[^]]+\]' | tr -d '[]' | grep -vx colab)
  for s in $L; do (o=$(COLAB_ACCOUNT=$a timeout 80 scripts/colabw exec -s "$s" --timeout 60 -f scripts/vm_progress.py 2>&1 | grep -v '^\[colab\]' | grep . | tail -n 1); echo "$s: ${o:-no answer}") & done
done; wait
