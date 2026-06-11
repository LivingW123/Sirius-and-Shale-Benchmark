"""
Phase 3 Step 2: sweep harness.

Reads sweep.yaml, generates one trace per (workload, load, seed) grid
point, verifies realized load against expectation, and records every
run in a manifest CSV.

Outputs
-------
    {out_dir}/{workload_name}_L{load:.2f}_s{seed}.npy
    {out_dir}/manifest_{profile}.csv

Manifest columns: workload, distribution, load, seed, n_flows, n_nodes,
per_server_bw_gbps, lambda_per_sec, mean_flow_bytes, duration_ns,
total_bytes, realized_load, expected_load, load_ok, path.

Usage
-----
    python sweep.py --profile dev                  # full grid, small traces
    python sweep.py --profile full                 # Phase 4 input traces
    python sweep.py --profile dev --loads 0.1 0.9  # subset
    python sweep.py --dry-run                      # print grid, no work
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

from flow_generator import (generate_trace, lambda_from_load,
                            load_workload, write_trace_npy)
from load_model import (NetworkConfig, check_realized_load,
                        expected_load_ratio)

MANIFEST_FIELDS = [
    "workload", "distribution", "load", "seed", "n_flows", "n_nodes",
    "per_server_bw_gbps", "lambda_per_sec", "mean_flow_bytes",
    "duration_ns", "total_bytes", "realized_load", "consistent_load",
    "analytic_load", "load_ok", "path",
]


def build_grid(cfg: dict, loads_filter=None, seeds_filter=None,
               workloads_filter=None):
    loads = sorted({l for group in cfg["loads"].values() for l in group})
    if loads_filter:
        loads = [l for l in loads if l in set(loads_filter)]
    seeds = [s for s in cfg["seeds"]
             if not seeds_filter or s in set(seeds_filter)]
    workloads = [w for w in cfg["workloads"]
                 if not workloads_filter
                 or any(f in w for f in workloads_filter)]
    return [(w, l, s) for w in workloads for l in loads for s in seeds]


def run_point(workload_yaml: str, load: float, seed: int, n_flows: int,
              net: NetworkConfig, out_dir: Path) -> dict:
    rng = np.random.default_rng(seed)
    wl = load_workload(workload_yaml, rng)
    lam = lambda_from_load(load, net.n_nodes, net.bw_bps, wl.mean_bytes)
    trace = generate_trace(wl.sampler, n_flows, net.n_nodes, lam, rng)

    with open(workload_yaml) as f:
        spec = yaml.safe_load(f)
    ratio = expected_load_ratio(spec)
    ok, realized, consistent, analytic = check_realized_load(
        trace, net, load, wl.mean_bytes, ratio)

    path = out_dir / f"{wl.name}_L{load:.2f}_s{seed}.npy"
    write_trace_npy(trace, path)

    return {
        "workload": wl.name,
        "distribution": wl.distribution,
        "load": load,
        "seed": seed,
        "n_flows": n_flows,
        "n_nodes": net.n_nodes,
        "per_server_bw_gbps": net.per_server_bw_gbps,
        "lambda_per_sec": f"{lam:.6e}",
        "mean_flow_bytes": f"{wl.mean_bytes:.1f}",
        "duration_ns": int(trace["arrival_time_ns"][-1]),
        "total_bytes": int(trace["size_bytes"].sum()),
        "realized_load": f"{realized:.4f}",
        "consistent_load": f"{consistent:.4f}",
        "analytic_load": f"{analytic:.4f}",
        "load_ok": ok,
        "path": str(path),
    }


def _main() -> int:
    p = argparse.ArgumentParser(description="Phase 3 load-sweep harness.")
    p.add_argument("--config", default="sweep.yaml")
    p.add_argument("--profile", default="dev",
                   help="profile from sweep.yaml (dev | full)")
    p.add_argument("--loads", type=float, nargs="*", default=None,
                   help="subset of load points to run")
    p.add_argument("--seeds", type=int, nargs="*", default=None,
                   help="subset of seeds to run")
    p.add_argument("--workloads", nargs="*", default=None,
                   help="substring filter on workload YAML paths "
                        "(e.g. 'empirical')")
    p.add_argument("--dry-run", action="store_true",
                   help="print the grid and exit")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    net = NetworkConfig(
        n_nodes=int(cfg["network"]["n_nodes"]),
        per_server_bw_gbps=float(cfg["network"]["per_server_bw_gbps"]),
    )
    n_flows = int(cfg["profiles"][args.profile]["n_flows"])
    grid = build_grid(cfg, args.loads, args.seeds, args.workloads)

    print(f"grid: {len(grid)} points "
          f"({len(cfg['workloads'])} workloads x loads x seeds), "
          f"profile={args.profile}, n_flows={n_flows:,}, "
          f"N={net.n_nodes}, B={net.per_server_bw_gbps} Gbps")
    if args.dry_run:
        for w, l, s in grid:
            print(f"  {w}  L={l:.2f}  seed={s}")
        return 0

    out_dir = Path(cfg.get("out_dir", "traces"))
    out_dir.mkdir(exist_ok=True)
    manifest_path = out_dir / f"manifest_{args.profile}.csv"

    rows, n_bad = [], 0
    for i, (w, l, s) in enumerate(grid, 1):
        row = run_point(w, l, s, n_flows, net, out_dir)
        rows.append(row)
        flag = "" if row["load_ok"] else "  <-- WIRING MISMATCH"
        print(f"[{i}/{len(grid)}] {row['workload']} L={l:.2f} seed={s}: "
              f"realized={row['realized_load']} "
              f"(self-consistent {row['consistent_load']}, "
              f"analytic {row['analytic_load']}){flag}")
        if not row["load_ok"]:
            n_bad += 1

    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {manifest_path} ({len(rows)} rows)")

    if n_bad:
        print(f"WARNING: {n_bad} grid points failed wiring check",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_main())
