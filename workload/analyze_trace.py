"""Phase 2 demo: compute size-normalized FCT and goodput on a trace.

There is no simulator yet, so completion times are filled in with the
contention-free ideal baseline (FCT = (F + P) timeslots).  This produces
nFCT = 1.0 in every bucket and goodput equal to the offered load - the
expected lower-bound chart.  When we plug in a real simulator in Phase 3,
the same script will produce the size-bucketed 99.9% FCT chart that is
the common figure shape across the Shale and Sirius papers.
"""

from __future__ import annotations
import argparse
import csv
import os
import sys
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
import random
from metrics import (FlowRecord, ideal_completion_time_s,
                     synthetic_congestion_completion_time_s,
                     bucketed_nfct, normalized_goodput,
                     SHALE_SIZE_BUCKETS)


def load_trace(path: str, completion: str = "ideal",
               seed: int = 0) -> list[FlowRecord]:
    flows: list[FlowRecord] = []
    rng = random.Random(seed)
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            t = float(row["arrival_time_s"])
            sz = int(row["size_bytes"])
            if completion == "ideal":
                ct = ideal_completion_time_s(t, sz)
            elif completion == "synthetic":
                ct = synthetic_congestion_completion_time_s(t, sz, rng)
            else:
                raise ValueError(f"unknown completion mode {completion!r}")
            flows.append(FlowRecord(
                arrival_time_s=t,
                src=int(row["src"]),
                dst=int(row["dst"]),
                size_bytes=sz,
                completion_time_s=ct,
            ))
    return flows


def print_table(label: str, stats):
    print(f"\n=== {label} ===")
    print(f"{'bucket':>12} {'count':>8} {'p50':>8} {'p99':>8} "
          f"{'p99.9':>8} {'mean':>8} {'max':>8}")
    for b in stats:
        print(f"{b.label:>12} {b.count:>8} {b.p50_nfct:>8.3f} "
              f"{b.p99_nfct:>8.3f} {b.p999_nfct:>8.3f} "
              f"{b.mean_nfct:>8.3f} {b.max_nfct:>8.3f}")


def plot_bucketed(stats_by_workload: dict, out_path: str,
                  log_y: bool = True, title_suffix: str = ""):
    labels = [b[2] for b in SHALE_SIZE_BUCKETS]
    x = list(range(len(labels)))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 99.9% nFCT
    ax = axes[0]
    all_vals = []
    for name, (stats, color) in stats_by_workload.items():
        ys = [s.p999_nfct if s.count else float("nan") for s in stats]
        ax.plot(x, ys, marker="o", label=name, color=color, lw=2)
        all_vals.extend(v for v in ys if v == v)  # drop NaN
    ax.axhline(1.0, color="grey", ls=":", lw=1, label="contention-free bound")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("99.9% size-normalized FCT")
    ax.set_title(f"Per-bucket tail FCT{title_suffix}")
    if log_y and all_vals and max(all_vals) > 2 * min(all_vals):
        ax.set_yscale("log")
    else:
        # Avoid log-scaling sub-pico noise when everything sits at 1.0.
        top = max(2.0, max(all_vals) * 1.1) if all_vals else 2.0
        ax.set_ylim(0.95, top)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9)

    # Flow counts per bucket (sanity)
    ax = axes[1]
    width = 0.4
    for i, (name, (stats, color)) in enumerate(stats_by_workload.items()):
        ys = [s.count for s in stats]
        offset = (i - 0.5) * width
        ax.bar([xi + offset for xi in x], ys, width=width,
               label=name, color=color, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Flows per bucket")
    ax.set_yscale("log")
    ax.set_title("Workload composition (flow count by size bucket)")
    ax.grid(True, which="both", ls=":", alpha=0.5, axis="y")
    ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.savefig(out_path.rsplit(".", 1)[0] + ".pdf")
    print(f"wrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vl2-trace", default="traces/vl2_load0.5_seed1.csv")
    ap.add_argument("--pareto-trace",
                    default="traces/pareto_load0.5_seed1.csv")
    ap.add_argument("--nodes", type=int, default=3072)
    ap.add_argument("--bw-gbps", type=float, default=50.0)
    ap.add_argument("--out-ideal", default="traces/phase2_ideal.png")
    ap.add_argument("--out-synth", default="traces/phase2_synthetic.png")
    args = ap.parse_args()

    for completion, out_path, suffix in [
        ("ideal",     args.out_ideal,
         "  (ideal baseline: nFCT = 1)"),
        ("synthetic", args.out_synth,
         "  (synthetic congestion stub)"),
    ]:
        print(f"\n##### completion mode: {completion} #####")
        results = {}
        for label, path, color in [
            ("VL2 empirical", args.vl2_trace,    "tab:blue"),
            ("Pareto a=1.05", args.pareto_trace, "tab:orange"),
        ]:
            flows = load_trace(path, completion=completion)
            stats = bucketed_nfct(flows)
            gp_ss = normalized_goodput(flows, args.nodes,
                                       args.bw_gbps * 1e9,
                                       window="steady_state")
            gp_ee = normalized_goodput(flows, args.nodes,
                                       args.bw_gbps * 1e9,
                                       window="end_to_end")
            print_table(
                f"{label}  (N={args.nodes}, B={args.bw_gbps} Gb/s)",
                stats)
            print(f"  goodput (steady-state, trim=10%) = {gp_ss:.4f}")
            print(f"  goodput (end-to-end)             = {gp_ee:.4f}")
            results[label] = (stats, color)
        plot_bucketed(results, out_path, title_suffix=suffix)


if __name__ == "__main__":
    main()
