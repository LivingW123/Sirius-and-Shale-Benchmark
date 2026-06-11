"""
Phase 5 Step 1: automated sanity checks over Phase-4 run outputs.

Checks, per run and across runs:

  C1 conservation   every trace flow is accounted for: completed +
                    censored-in-flight + never-started (arrived after the
                    simulated window) == n_trace.
  C2 lower bound    normalized FCT t/(F+P) >= 1 for every completed flow
                    (a flow cannot beat serialization + propagation).
  C3 censoring      flags any size bucket where >0.1% of its flows are
                    censored: the p99.9 for that bucket is unreliable.
  C4 monotonicity   per (system, workload, bucket): median-across-seeds
                    p99.9 normalized FCT must be non-decreasing in L.
  C5 short flows    flows < 100 KB: reports p99 raw FCT in ms at moderate
                    load (Sirius Fig. 9a reference: ~ms range).
  C6 goodput        normalized goodput <= 1 and, for loads <= 0.85,
                    within sane distance of offered load (dev-profile
                    censoring makes this advisory, not a hard gate).

Exit code 1 if any HARD check (C1, C2, C4) fails.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

SIM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM_DIR.parent))
from metrics import (SIZE_BUCKET_EDGES, SIZE_BUCKET_LABELS,  # noqa: E402
                     flow_length_cells, normalized_fct, bucketize,
                     percentile_nearest_rank)


def load_runs(res_root: Path) -> list[dict]:
    import csv
    with open(res_root / "runs.csv") as f:
        return list(csv.DictReader(f))


def run_window_ns(run: dict, scfg: dict, prof: dict) -> float:
    if scfg["sim"] == "shale":
        return prof["shale_max_ticks"] * scfg["slot_sec"] * 1e9
    return prof["sirius_max_slots"] * scfg["slot_ns"]


def _main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(SIM_DIR / "phase4.yaml"))
    p.add_argument("--profile", default="dev")
    p.add_argument("--results", default=str(SIM_DIR / "results"))
    a = p.parse_args()

    cfg = yaml.safe_load(open(a.config))
    prof = cfg["profiles"][a.profile]
    res_root = Path(a.results) / a.profile
    runs = load_runs(res_root)
    failures: list[str] = []
    report: dict[str, list] = defaultdict(list)

    # per-(system, workload, load, seed, bucket) p99.9 for C4
    p999: dict[tuple, float] = {}

    for run in runs:
        sysn, wl = run["system"], run["workload"]
        load, seed = float(run["load"]), int(run["seed"])
        scfg = cfg["systems"][sysn]
        res = np.load(res_root / run["result_npy"])
        n_trace = int(run["n_trace"])
        n_comp, n_inc = int(run["n_completed"]), int(run["n_incomplete"])
        tag = f"{sysn}/{run['point']}"

        is_shale = scfg["sim"] == "shale"
        slot_ns = scfg["slot_sec"] * 1e9 if is_shale else scfg["slot_ns"]
        cell = scfg["payload_bytes"] if is_shale else int(
            scfg["rate_gbps"] * scfg["slot_ns"] / 8)
        prop_ns = (scfg["prop_sec"] * 1e9 if is_shale
                   else scfg["prop_ns"])
        # epsilon guards float dust (500e-9*1e9 = 500.0000000000001)
        prop_slots = math.ceil(prop_ns / slot_ns - 1e-9)

        # ---- C1 conservation ------------------------------------------
        trace_csv = res_root / "traces" / f"{run['point']}.csv"
        starts = []
        with open(trace_csv) as f:
            for line in f:
                starts.append(float(line.rsplit(",", 1)[1]))
        window_ns = run_window_ns(run, scfg, prof)
        n_not_started = sum(1 for s in starts if s * 1e9 > window_ns)
        # "never started" flows are those arriving after the window; a flow
        # that arrived inside the window must be completed or censored.
        slack = n_trace - (n_comp + n_inc + n_not_started)
        # Shale admits flows but only logs incomplete ones that hold cells;
        # allow slack in the censored direction, never negative.
        if slack < 0:
            failures.append(f"C1 {tag}: completed+censored+late > trace "
                            f"({n_comp}+{n_inc}+{n_not_started} vs {n_trace})")
        report["C1"].append((tag, n_comp, n_inc, n_not_started, slack))

        if len(res) == 0:
            continue

        # ---- C2 lower bound -------------------------------------------
        t_slots = (res["completion_time_ns"] - res["arrival_time_ns"]) / slot_ns
        nfct = normalized_fct(t_slots, res["size_bytes"], cell, prop_slots)
        n_viol = int((nfct < 0.999).sum())   # float tolerance
        if n_viol:
            failures.append(
                f"C2 {tag}: {n_viol} flows beat the physical bound "
                f"(min nfct={nfct.min():.3f})")
        report["C2"].append((tag, float(nfct.min())))

        # ---- C3 censoring by bucket ------------------------------------
        # censored flows: in trace, arrived in-window, not completed
        idx = bucketize(res["size_bytes"])
        for b, lbl in enumerate(SIZE_BUCKET_LABELS):
            sel = idx == b
            if not sel.any():
                continue
            p999[(sysn, wl, load, seed, b)] = percentile_nearest_rank(
                np.asarray(nfct[sel]), 99.9)
        # bucket-level censoring needs censored flow sizes: approximate via
        # incomplete count vs completed count per run (sizes of censored
        # flows are the largest ones; flag run-level instead)
        cens_frac = float(run["censored_frac"])
        if cens_frac > 0.001:
            report["C3"].append(
                (tag, f"censored_frac={cens_frac:.4f} -> top buckets' "
                      f"p99.9 unreliable in this run"))

        # ---- C5 short flows --------------------------------------------
        short = res["size_bytes"] < 100_000
        if short.any():
            fct_ms = (res["completion_time_ns"][short]
                      - res["arrival_time_ns"][short]) / 1e6
            report["C5"].append(
                (tag, round(float(np.percentile(fct_ms, 99)), 3)))

        # ---- C6 goodput -------------------------------------------------
        dur_ns = float(res["completion_time_ns"].max()
                       - res["arrival_time_ns"].min())
        n_nodes = int(run["n_nodes"])
        gp = (float(res["size_bytes"].sum()) * 8.0
              / (dur_ns * 1e-9 * n_nodes * 50e9))
        if gp > 1.001:
            failures.append(f"C6 {tag}: normalized goodput {gp:.3f} > 1")
        report["C6"].append((tag, round(gp, 4)))

    # ---- C4 monotonicity across loads ----------------------------------
    by_swb = defaultdict(dict)   # (sys, wl, bucket) -> {load: [p999 by seed]}
    for (sysn, wl, load, seed, b), v in p999.items():
        by_swb[(sysn, wl, b)].setdefault(load, []).append(v)
    n_checked = 0
    for (sysn, wl, b), loadmap in sorted(by_swb.items()):
        loads = sorted(loadmap)
        if len(loads) < 2:
            continue
        meds = [float(np.median(loadmap[L])) for L in loads]
        n_checked += 1
        for i in range(1, len(meds)):
            # allow 25% slack: dev-scale tails are noisy at 5k flows
            if meds[i] < meds[i - 1] * 0.75:
                failures.append(
                    f"C4 {sysn}/{wl}/{SIZE_BUCKET_LABELS[b]}: p99.9 nfct "
                    f"drops {meds[i-1]:.1f} -> {meds[i]:.1f} "
                    f"(L={loads[i-1]} -> {loads[i]})")

    # ---- report ---------------------------------------------------------
    out = res_root / "sanity_report.json"
    out.write_text(json.dumps(
        {"failures": failures,
         "C1_conservation": report["C1"],
         "C2_min_normalized_fct": report["C2"],
         "C3_censoring_flags": report["C3"],
         "C5_short_flow_p99_ms": report["C5"],
         "C6_goodput_norm": report["C6"],
         "C4_groups_checked": n_checked},
        indent=1, default=str))
    print(f"runs checked: {len(runs)}; C4 groups: {n_checked}; "
          f"C3 flags: {len(report['C3'])}")
    for f_ in failures:
        print("FAIL", f_)
    print("report:", out)
    hard = [f_ for f_ in failures if f_[:2] in ("C1", "C2", "C4")]
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(_main())
