#!/usr/bin/env bash
# On the VM (through spfast_quiet.py): instructions, L2 and DRAM traffic of every kernel of about two training steps: spfast_energy.sh TAG CKPT.tar [FLAGS...]. The L4 is held back by its power limit, so what counts is work done, not idle time.
T=$1 C=$2; shift 2; D=/content/spfast/$T; R=/content/bench/run_en/A; rm -rf /content/bench/run_en; mkdir -p $R; cp $(dirname $C)/config.json $R/; ln $C $R/A.tar
S=$(tar xOf $C state.json | python3 -c 'import json,sys; print(json.load(sys.stdin)["step"])'); export LD_LIBRARY_PATH=$D:/usr/lib64-nvidia
timeout 200 ncu --target-processes application-only --launch-skip ${SKIP:-420} --launch-count ${COUNT:-130} --metrics smsp__inst_executed.sum,smsp__thread_inst_executed.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,gpu__time_duration.sum --csv --print-units base $D/spirula train --resume $R/A.tar --num-iterations $((S + 14)) --steps-per-save -1 --eval-lpips 0 --save-full-checkpoint 0 --lang en "$@" > /content/bench/en_$T.csv 2> /content/bench/en_$T.err; echo "ncu rc $?"
python3 - /content/bench/en_$T.csv <<'P'
import csv, sys, collections
L = open(sys.argv[1], errors="replace").read().splitlines(); i = next(k for k, l in enumerate(L) if l.startswith('"ID"')); R = csv.DictReader(L[i:]); D = collections.defaultdict(lambda: collections.Counter()); N = collections.defaultdict(set)
for r in R:
    n = r.get("Kernel Name", "") or "?"
    try: v = float(r["Metric Value"].replace(",", ""))
    except (ValueError, AttributeError): continue
    if v == v: D[n][r["Metric Name"]] += v; N[n].add(r["ID"])
steps = max([1] + [len(v) for k, v in N.items() if "fused_projection_bwd_optimizer" in k]); print(f"{steps} steps; per picture (a third of a step)"); q = lambda d, k: d[k] / steps / 3e6
print(f"{'kernel':52s} {'x':>5s} {'M warp inst':>12s} {'lanes':>6s} {'DRAM MB':>9s} {'L2 MB':>8s} {'ms (ncu)':>9s}")
for n, d in sorted(D.items(), key=lambda t: -t[1]["gpu__time_duration.sum"])[:30]: print(f"{n[:52]:52s} {len(N[n]) / steps:5.1f} {q(d, 'smsp__inst_executed.sum'):12.1f} {d['smsp__thread_inst_executed.sum'] / max(1, d['smsp__inst_executed.sum']):6.1f} {q(d, 'dram__bytes_read.sum') + q(d, 'dram__bytes_write.sum'):9.1f} {q(d, 'lts__t_bytes.sum'):8.1f} {q(d, 'gpu__time_duration.sum'):9.3f}")
t = collections.Counter(); [t.update(d) for d in D.values()]; print(f"{'total':58s} {q(t, 'smsp__inst_executed.sum'):12.1f} {'':6s} {q(t, 'dram__bytes_read.sum') + q(t, 'dram__bytes_write.sum'):9.1f} {q(t, 'lts__t_bytes.sum'):8.1f} {q(t, 'gpu__time_duration.sum'):9.3f}")
P
