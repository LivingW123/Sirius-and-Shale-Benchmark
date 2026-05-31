"""
Phase 1 Step 3: flow trace generator.

Produces a simulator-agnostic flow trace:
    (arrival_time_ns, src, dst, size_bytes)

Process model
-------------
- Flows arrive as a Poisson process with network-wide rate lambda
  (flows/sec). Inter-arrival times are i.i.d. Exponential(1/lambda),
  matching Shale Section 5 and Sirius Section 7.
- Each flow's source is drawn uniformly from {0, ..., N-1}, and its
  destination uniformly from the same set with src != dst (collisions
  are resampled).
- Flow size is drawn from the configured workload (empirical CDF or
  Pareto), via the YAML spec.

Time unit
---------
Arrival times are stored in nanoseconds (int64). This is htsim's native
unit (used by Opera and -- per the project plan -- by our Sirius stand-in).
The Phase 4 Shale adapter will convert ns -> timeslots.

Load <-> lambda
---------------
Given a target load factor L, network size N, per-server bandwidth
B (bits/sec), and mean flow size M (bytes), the network-wide flow
arrival rate that achieves L is:

    lambda = L * N * B / (8 * M)        [flows / sec]

Derivation: each node sends at average rate (lambda * M) / N bytes/sec,
which equals (lambda * M * 8) / N bits/sec. Setting this equal to L * B
and solving yields the formula. Matches the load definition in the
project plan and Sirius Section 7.

Outputs
-------
A numpy structured array with dtype:
    [("arrival_time_ns", i8), ("src", i4), ("dst", i4), ("size_bytes", i8)]

Writers:
- write_trace_npy(trace, path): binary, fast load, exact
- write_trace_csv(trace, path): human-readable, for spot checks

Simulator-specific writers (htsim connection matrix, Shale flow file)
belong in Phase 4 adapters that consume this generic trace.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import yaml

from workload_empirical import EmpiricalSampler, load_cdf
from workload_pareto import ParetoSampler


TRACE_DTYPE = np.dtype([
    ("arrival_time_ns", np.int64),
    ("src", np.int32),
    ("dst", np.int32),
    ("size_bytes", np.int64),
])


@dataclass
class WorkloadSpec:
    """Parsed workload YAML plus an instantiated sampler."""
    name: str
    distribution: str
    sampler: object
    mean_bytes: float


def load_workload(yaml_path: str | Path,
                  rng: np.random.Generator) -> WorkloadSpec:
    """Read a workload YAML and instantiate the appropriate sampler."""
    with open(yaml_path) as f:
        spec = yaml.safe_load(f)

    dist = spec["distribution"]
    if dist == "empirical_cdf":
        sizes, cdfs = load_cdf(spec["cdf_file"])
        sampler = EmpiricalSampler(sizes, cdfs, rng=rng)
        mean_bytes = sampler.analytic_mean()
    elif dist == "pareto":
        sampler = ParetoSampler(
            alpha=float(spec["alpha"]),
            mean_bytes=float(spec["mean_bytes"]),
            size_max=float(spec["size_max_bytes"]),
            rng=rng,
        )
        # Use the unbounded analytic mean (the canonical Sirius value);
        # see WORKLOAD_NOTES.md Option B for why this is the right choice
        # for load calculations even though clamped E[X] is lower.
        mean_bytes = float(spec["mean_bytes"])
    else:
        raise ValueError(f"unknown distribution: {dist!r}")

    return WorkloadSpec(
        name=spec.get("name", "unnamed"),
        distribution=dist,
        sampler=sampler,
        mean_bytes=mean_bytes,
    )


def lambda_from_load(load: float, n_nodes: int,
                     per_server_bw_bps: float,
                     mean_flow_bytes: float) -> float:
    """
    Network-wide flow arrival rate (flows/sec) that achieves the target
    load factor. See module docstring for derivation.
    """
    return load * n_nodes * per_server_bw_bps / (8.0 * mean_flow_bytes)


def generate_trace(sampler,
                   n_flows: int,
                   n_nodes: int,
                   lambda_per_sec: float,
                   rng: np.random.Generator) -> np.ndarray:
    """
    Produce a flow trace as a numpy structured array.

    Arrival times are cumulative sums of Exponential(1/lambda)
    inter-arrivals, converted to nanoseconds. Source and destination
    are uniform on [0, N) with src != dst.
    """
    if n_flows <= 0:
        raise ValueError("n_flows must be positive")
    if n_nodes < 2:
        raise ValueError("need at least 2 nodes for src != dst")
    if lambda_per_sec <= 0:
        raise ValueError("lambda must be positive")

    # Poisson arrivals: exponential IATs with rate lambda (in 1/sec).
    iats_sec = rng.exponential(scale=1.0 / lambda_per_sec, size=n_flows)
    arrival_times_sec = np.cumsum(iats_sec)
    arrival_times_ns = (arrival_times_sec * 1e9).astype(np.int64)

    # Uniform src/dst with src != dst.
    src = rng.integers(0, n_nodes, size=n_flows, dtype=np.int32)
    dst = rng.integers(0, n_nodes, size=n_flows, dtype=np.int32)
    # Resample collisions. With N nodes the collision rate is 1/N, so
    # this loop almost always finishes on the first iteration.
    while True:
        coll = (src == dst)
        if not coll.any():
            break
        dst[coll] = rng.integers(0, n_nodes, size=int(coll.sum()),
                                 dtype=np.int32)

    sizes = sampler.sample(n_flows)

    trace = np.empty(n_flows, dtype=TRACE_DTYPE)
    trace["arrival_time_ns"] = arrival_times_ns
    trace["src"] = src
    trace["dst"] = dst
    trace["size_bytes"] = sizes
    return trace


def write_trace_npy(trace: np.ndarray, path: str | Path) -> None:
    np.save(path, trace)


def write_trace_csv(trace: np.ndarray, path: str | Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arrival_time_ns", "src", "dst", "size_bytes"])
        for row in trace:
            w.writerow([int(row["arrival_time_ns"]),
                        int(row["src"]),
                        int(row["dst"]),
                        int(row["size_bytes"])])


def _main() -> int:
    p = argparse.ArgumentParser(
        description="Generate a flow trace from a workload spec.")
    p.add_argument("--workload", required=True,
                   help="path to workload YAML")
    p.add_argument("--n-nodes", type=int, default=3072,
                   help="N (Sirius default = 128 racks * 24 servers)")
    p.add_argument("--n-flows", type=int, default=100_000,
                   help="number of flows to generate")
    p.add_argument("--load", type=float, default=None,
                   help="load factor L in (0, 1); alternative to --lambda-per-sec")
    p.add_argument("--lambda-per-sec", type=float, default=None,
                   help="network-wide flow arrival rate; alternative to --load")
    p.add_argument("--per-server-bw-gbps", type=float, default=50.0,
                   help="per-server bandwidth (Gbps); Sirius default = 50")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="trace.npy",
                   help="output path (.npy or .csv based on extension)")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    wl = load_workload(args.workload, rng)

    if (args.load is None) == (args.lambda_per_sec is None):
        print("error: must specify exactly one of --load or --lambda-per-sec",
              file=sys.stderr)
        return 2

    bw_bps = args.per_server_bw_gbps * 1e9
    if args.load is not None:
        lam = lambda_from_load(args.load, args.n_nodes, bw_bps, wl.mean_bytes)
    else:
        lam = args.lambda_per_sec

    print(f"workload         = {wl.name} ({wl.distribution})")
    print(f"mean_flow_bytes  = {wl.mean_bytes:,.0f} B")
    print(f"N                = {args.n_nodes}")
    print(f"per-server bw    = {args.per_server_bw_gbps} Gbps")
    if args.load is not None:
        print(f"target load L    = {args.load}")
    print(f"lambda           = {lam:.3e} flows/sec  (mean IAT = {1e9/lam:.2f} ns)")
    print(f"n_flows          = {args.n_flows:,}")
    print(f"seed             = {args.seed}")

    trace = generate_trace(wl.sampler, args.n_flows, args.n_nodes, lam, rng)

    duration_ns = int(trace["arrival_time_ns"][-1])
    total_bytes = int(trace["size_bytes"].sum())
    realized_l = (total_bytes * 8.0) / (duration_ns * 1e-9 * args.n_nodes * bw_bps)
    print()
    print(f"trace duration   = {duration_ns/1e9:.3f} s  ({duration_ns:,} ns)")
    print(f"total bytes      = {total_bytes:,}")
    print(f"realized load    = {realized_l:.4f}")

    out = Path(args.out)
    if out.suffix == ".csv":
        write_trace_csv(trace, out)
    else:
        if out.suffix != ".npy":
            out = out.with_suffix(".npy")
        write_trace_npy(trace, out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
