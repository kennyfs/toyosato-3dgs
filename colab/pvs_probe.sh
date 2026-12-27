#!/usr/bin/env bash
# pvs_probe.py on the three models of the current scene. Log /content/pvs_probe.log, ends with PROBE_DONE. Result $SITE/vfast/probe.json.
set -a; . /content/code/vm.env; set +a; export RSYNC_RSH="ssh -i /content/xfer_key -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"; W=/content/vf; mkdir -p $W
{ chmod 600 /content/xfer_key
( python3 -c "import gsplat.csrc" 2>/dev/null || bash /content/code/colab/setup_vm.sh 2>&1 | tail -2 ) & for f in shrink/TV.ply shrink/EfS.ply shrink/LfP.ply inT/transforms_T.json inEe/transforms_Ef.json inLe/transforms_Lh.json; do rsync -a $WS_SSH:$SITE/$f $W/ & done; wait; ls -la $W; cd /content/code
python3 -u colab/pvs_probe.py $W/probe.json TV=$W/TV.ply=$W/transforms_T.json EfS=$W/EfS.ply=$W/transforms_Ef.json LfP=$W/LfP.ply=$W/transforms_Lh.json; echo RC=$?; rsync -a $W/probe.json $WS_SSH:$SITE/vfast/; } > /content/pvs_probe.log 2>&1; echo PROBE_DONE >> /content/pvs_probe.log
