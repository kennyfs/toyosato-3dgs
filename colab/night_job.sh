#!/usr/bin/env bash
# Run several jobs one after another in one launch (one GPU, and a second launch would unpack the code over a running
# script): NIGHT="meter_job.sh refine_job.sh" (default), each from colab/, with the launch's environment. Each job writes
# its own log; this one writes /content/night.log.
for j in ${NIGHT:-meter_job.sh refine_job.sh}; do
  echo "[$(date +%T)] $j" >> /content/night.log
  bash /content/code/colab/$j; echo "[$(date +%T)] $j rc=$?" >> /content/night.log
done
