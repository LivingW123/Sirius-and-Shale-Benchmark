"""Phase 1 flow-trace generator for the Shale/Sirius shared benchmark.

Produces a sequence of flows:
    (arrival_time_seconds, src_node, dst_node, size_bytes)

Common methodology to both Shale and Sirius:
  - Poisson flow arrivals at rate lambda
  - Uniformly random src/dst over N nodes (src != dst)
  - Flow size drawn from one of:
      'vl2'    : empirical CDF reconstructed from VL2 Fig 2  (Shale's choice)
      'pareto' : Pareto(alpha=1.05, mean=100KB)              (Sirius's choice)

Arrival rate is derived from the desired offered load L:

    L = (mean_flow_size_bits) / (per_server_bw_bps * mean_inter_arrival_time)

So lambda = L * N * per_server_bw_bps / mean_flow_size_bits  (system-wide rate)

This matches Sirius's load definition and generalizes Shale's.

Output formats:
  - CSV  (human-readable, also consumable by either simulator after a shim)
  - JSONL (one flow per line, easy to stream)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass

# Make sibling-module imports work when run as a script.
sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__
                else __file__.rsplit("/", 1)[0])

from vl2_cdf import sample_vl2_flow_size, mean_vl2_flow_size
from vl2_pareto import sample_pareto_flow_size, PARETO_MEAN_BYTES


@dataclass
class TraceConfig:
    n_nodes: int
    per_server_bw_bps: float       # e.g. 50e9 (Sirius) or 400e9 (Shale)
    load: float                    # offered load, 0 < L <= 1
    distribution: str              # 'vl2' or 'pareto'
    num_flows: int
    seed: int = 0


def mean_flow_size_bytes(distribution: str) -> float:
    if distribution == "vl2":
        return mean_vl2_flow_size()
    if distribution == "pareto":
        return float(PARETO_MEAN_BYTES)
    raise ValueError(f"unknown distribution {distribution!r}")


def generate(cfg: TraceConfig):
    """Yield (arrival_time_s, src, dst, size_bytes) tuples."""
    rng = random.Random(cfg.seed)

    mean_size_bytes = mean_flow_size_bytes(cfg.distribution)
    mean_size_bits = mean_size_bytes * 8.0
    # System-wide flow arrival rate (flows / second).
    lam = cfg.load * cfg.n_nodes * cfg.per_server_bw_bps / mean_size_bits

    sampler = (sample_vl2_flow_size if cfg.distribution == "vl2"
               else sample_pareto_flow_size)

    t = 0.0
    for _ in range(cfg.num_flows):
        # Exponential inter-arrival; rng.expovariate uses rate parameter.
        t += rng.expovariate(lam)
        src = rng.randrange(cfg.n_nodes)
        dst = rng.randrange(cfg.n_nodes - 1)
        if dst >= src:
            dst += 1
        size = sampler(rng)
        yield (t, src, dst, size)


def write_csv(rows, path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arrival_time_s", "src", "dst", "size_bytes"])
        for t, s, d, sz in rows:
            w.writerow([f"{t:.9f}", s, d, sz])


def write_jsonl(rows, path: str) -> None:
    with open(path, "w") as f:
        for t, s, d, sz in rows:
            f.write(json.dumps({
                "arrival_time_s": t, "src": s, "dst": d, "size_bytes": sz
            }) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, default=3072,
                    help="Number of end-hosts (Sirius default: 3072; "
                         "Shale paper: 10000)")
    ap.add_argument("--bw-gbps", type=float, default=50.0,
                    help="Per-server NIC bandwidth, Gb/s "
                         "(Sirius: 50, Shale: 400)")
    ap.add_argument("--load", type=float, default=0.5,
                    help="Offered load fraction (0 < L <= 1)")
    ap.add_argument("--distribution", choices=["vl2", "pareto"],
                    default="vl2")
    ap.add_argument("--flows", type=int, default=200_000,
                    help="Number of flows to emit "
                         "(Sirius runs use ~200k)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True,
                    help="Output path (.csv or .jsonl)")
    args = ap.parse_args()

    cfg = TraceConfig(
        n_nodes=args.nodes,
        per_server_bw_bps=args.bw_gbps * 1e9,
        load=args.load,
        distribution=args.distribution,
        num_flows=args.flows,
        seed=args.seed,
    )

    rows = list(generate(cfg))

    if args.out.endswith(".jsonl"):
        write_jsonl(rows, args.out)
    else:
        write_csv(rows, args.out)

    total_bytes = sum(r[3] for r in rows)
    last_t = rows[-1][0]
    print(f"wrote {len(rows)} flows to {args.out}")
    print(f"  distribution      : {args.distribution}")
    print(f"  mean size (target): {mean_flow_size_bytes(args.distribution):.0f} B")
    print(f"  mean size (actual): {total_bytes / len(rows):.0f} B")
    print(f"  trace duration    : {last_t:.6f} s")
    print(f"  realised load     : "
          f"{total_bytes * 8 / (last_t * cfg.n_nodes * cfg.per_server_bw_bps):.3f}")


if __name__ == "__main__":
    main()
