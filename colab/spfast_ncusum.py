"""On the VM: summary of an Nsight Compute report: spfast_ncusum.py REPORT [LINES]. Per kernel launch: time, cycles, issue rate, occupancy, lanes, stall reasons; per kernel the source lines with the most warp instructions and the most stall samples (needs -lineinfo)."""
import collections, glob, os, sys
sys.path[:0] = glob.glob("/usr/local/cuda/nsight-compute*/extras/python") + glob.glob("/opt/nvidia/nsight-compute/*/extras/python")
import ncu_report
rep, top = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 25; ctx = ncu_report.load_report(rep); per = collections.defaultdict(list)
def v(a, n, d=float("nan")):
    try: m = a.metric_by_name(n); return m.value() if m else d
    except Exception: return d
for r in ctx:
    for a in r: per[a.name()].append(a)
for k, A in per.items():
    print(f"\n=== {k}  {len(A)} launches")
    for a in A[:6]:
        print(f"  {v(a, 'gpu__time_duration.sum') / 1e6:7.2f} ms at {v(a, 'smsp__cycles_elapsed.avg.per_second') / 1e6:5.0f} MHz  cycles {v(a, 'smsp__cycles_elapsed.max') / 1e6:6.2f} M active {v(a, 'smsp__cycles_active.avg') / 1e6:6.2f} M  issue {v(a, 'smsp__issue_active.avg.pct_of_peak_sustained_active'):4.1f} %  lanes {v(a, 'smsp__thread_inst_executed_per_inst_executed.ratio'):4.1f}/{v(a, 'smsp__thread_inst_executed_pred_on_per_inst_executed.ratio'):4.1f}  warps/sched {v(a, 'smsp__warps_active.avg.per_cycle_active') if v(a, 'smsp__warps_active.avg.per_cycle_active') == v(a, 'smsp__warps_active.avg.per_cycle_active') else v(a, 'sm__warp_occupancy_per_warp_slots.avg') if False else v(a, 'smsp__warps_active.sum.per_cycle_active'):4.1f}  regs {v(a, 'launch__registers_per_thread'):.0f} shared {v(a, 'launch__sm_shared_mem_static_per_block', v(a, 'launch__shared_mem_static_per_block')):.0f}  warp inst {v(a, 'smsp__inst_executed.sum') / 1e6:7.1f} M  dram {v(a, 'dram__bytes_read.sum') / 1e6:.0f}+{v(a, 'dram__bytes_write.sum') / 1e6:.0f} MB")
    I, S, Th = collections.Counter(), collections.Counter(), collections.Counter()
    for a in A:
        for name, C in (("inst_executed", I), ("smsp__pcsamp_sample_buffer_full", None), ("smsp__pcsamp_warps_issue_stalled", None), ("thread_inst_executed", Th)):
            if C is None: continue
            m = a.metric_by_name(name)
            if not m or not m.has_correlation_ids(): continue
            ids = m.correlation_ids()
            for i in range(m.num_instances()):
                s = a.source_info(ids.as_uint64(i)); C[(os.path.basename(s.file_name()), s.line()) if s else ("?", 0)] += m.as_uint64(i)
        tot = a.metric_by_name("smsp__pcsamp_sample_count") or a.metric_by_name("group:smsp__pcsamp_warp_stall_reasons")
        for n in a.metric_names():
            if n.startswith("smsp__pcsamp_warps_issue_stalled_") and n.endswith("_not_issued"):
                m = a.metric_by_name(n)
                if not m.has_correlation_ids(): continue
                ids = m.correlation_ids(); why = n[len("smsp__pcsamp_warps_issue_stalled_"):-len("_not_issued")]
                for i in range(m.num_instances()):
                    s = a.source_info(ids.as_uint64(i)); S[((os.path.basename(s.file_name()), s.line()) if s else ("?", 0), why)] += m.as_uint64(i)
    R = collections.Counter()
    for (l, w), n in S.items(): R[w] += n
    q = sum(R.values()) or 1; print("  waiting for:", ", ".join(f"{w} {n / q:.0%}" for w, n in R.most_common(8)))
    ti = sum(I.values()) or 1; L = collections.Counter()
    for (l, w), n in S.items(): L[l] += n
    print("  line: share of warp instructions, lanes, share of the waiting (main reason)")
    for l, n in I.most_common(top):
        w = max(((x, y) for ((ll, x), y) in S.items() if ll == l), key=lambda z: z[1], default=("-", 0))[0]; print(f"    {l[0]}:{l[1]:<5d} {n / ti:6.1%}  {Th[l] / max(1, n):4.1f}  {L[l] / q:6.1%}  {w}")
