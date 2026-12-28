#!/usr/bin/env bash
# On the VM (through spfast_quiet.py): spfast_ncu.sh TAG CKPT.tar KERNEL_REGEX COUNT SKIP OUT: hardware counters of COUNT launches of the matching kernels in a real training step, going on from the checkpoint.
D=/content/spfast/$1; R=/content/bench/run_ncu/A; rm -rf /content/bench/run_ncu; mkdir -p $R; cp $(dirname $2)/config.json $R/; ln $2 $R/A.tar
export LD_LIBRARY_PATH=$D:/usr/lib64-nvidia
timeout 240 ncu --target-processes application-only --kernel-name "regex:$3" --launch-skip $5 --launch-count $4 --section SpeedOfLight --section Occupancy --section LaunchStats --section WarpStateStats --section SchedulerStats --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Tables --section InstructionStats --section SourceCounters --import-source no -f -o /content/bench/$6 $D/spirula train --resume $R/A.tar --num-iterations ${ITERS:-4804} --steps-per-save -1 --eval-lpips 0 --save-full-checkpoint 0 --lang en ${EXTRA:-} > /content/bench/$6.log 2>&1
echo "ncu rc $?"; tail -5 /content/bench/$6.log; ls -la /content/bench/$6*
