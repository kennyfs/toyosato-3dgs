#!/usr/bin/env bash
# Several browser checks (cells_check.sh) of one viewer folder in one launch. Env: VDIR, GROUPS_V = "NAME|POSES.json|SCENE SCENE;NAME|...".
# Screenshots: $SITE/${VDIR}_shots/NAME/SCENE/. Log /content/view.log, ends with VIEW_DONE CHAIN_DONE.
{
echo "[start $(date +%T)]"
IFS=';' read -ra G <<< "$GROUPS_V"
for g in "${G[@]}"; do IFS='|' read -r n p s <<< "$g"
  SUB="$n/" POSES=$p SCENE=$s bash /content/code/colab/cells_check.sh
  echo "== $n"; grep -v "^\s*$" /content/cells_check.log | grep -v CHAIN_DONE; done
echo "[done $(date +%T)]"
} > /content/view.log 2>&1
echo "VIEW_DONE CHAIN_DONE" >> /content/view.log   # the watcher stops the session at CHAIN_DONE: only here
