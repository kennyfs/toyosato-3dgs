#!/usr/bin/env bash
# On the VM: Spirula's own parity tools: reference values from the untouched build (package "ref"), compared by a new one: spfast_parity.sh TAG TOOL...
N=/content/spfast/$1 O=/content/spfast/ref; shift; L=/usr/lib64-nvidia
for t in "$@"; do
  [ -s /tmp/ref_$t.bin ] || LD_LIBRARY_PATH=$O:$L timeout 100 $O/$t dump /tmp/ref_$t.bin > /tmp/$t.dump 2>&1 || { echo "$t: no reference"; tail -3 /tmp/$t.dump; rm -f /tmp/ref_$t.bin; continue; }
  LD_LIBRARY_PATH=$N:$L timeout 100 $N/$t compare /tmp/ref_$t.bin > /tmp/$t.log 2>&1; rc=$?; echo "$t compare rc $rc: $(tail -1 /tmp/$t.log)"; [ $rc = 0 ] || grep -iE "fail|violat|mismatch" /tmp/$t.log | head -8
done
echo PARITY_DONE
