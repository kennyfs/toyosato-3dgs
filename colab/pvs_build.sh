#!/usr/bin/env bash
# Visibility lists (pvs_build.py) for the models TAGS (order of TAGS). $SITE/sogv2/{sog/TAG_*.sog,in/TAG.json}, $SITE/vfast/lattice.* -> $SITE/vfast/pvs_TAG.npz. Log /content/pvs_build.log, ends with PVS_DONE.
set -a; . /content/code/vm.env; set +a; export RSYNC_RSH="ssh -i /content/xfer_key -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"; W=/content/vf; mkdir -p $W; chmod 600 /content/xfer_key
{ python3 -c "import gsplat.csrc" 2>/dev/null || bash /content/code/colab/setup_vm.sh 2>&1 | tail -2; rsync -a "$WS_SSH:$SITE/vfast/lattice.*" $W/; cd /content/code
for T in $TAGS; do rsync -a "$WS_SSH:$SITE/sogv2/sog/${T}_*.sog" $WS_SSH:$SITE/sogv2/in/$T.json $W/ && python3 -u colab/pvs_build.py $T $W $ARGS; echo "RC=$? $T"; rsync -a $W/pvs_$T.npz $WS_SSH:$SITE/vfast/${OUT:-}; done; } > /content/pvs_build.log 2>&1; echo PVS_DONE >> /content/pvs_build.log
