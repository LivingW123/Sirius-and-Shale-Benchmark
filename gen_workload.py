#!/usr/bin/env python3
"""
Generate a heavy-tailed flow trace matching Sirius's workload model.

Sirius (Ballani et al., SIGCOMM 2020) §7:
  - Pareto flow-size distribution with shape parameter 1.05, mean 100 KB
  - Poisson flow arrivals
  - Uniformly random source/destination pairs
  - Load L = F / (R * N * tau), where:
      F   = mean flow size
      R   = per-server bandwidth
      N   = number of servers
      tau = mean inter-arrival time

Output format expected by shale-simulator (see src/main.cpp lines 322-358):
  flow_id,source,dest,flow_length_bytes,start_time_seconds
"""
import argparse
import math
import random
import sys

def pareto_sample(shape, mean, rng):
    """Sample from a Pareto distribution with given shape and mean.
    For shape > 1, mean = scale * shape / (shape - 1), so:
      scale = mean * (shape - 1) / shape
    """
    scale = mean * (shape - 1.0) / shape
    u = rng.random()
    return scale / (u ** (1.0 / shape))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("-N", "--num-nodes", type=int, required=True)
    p.add_argument("-R", "--rate-gbps", type=float, default=50.0,
                   help="Per-node bandwidth (Gbps). Sirius default: 50")
    p.add_argument("-L", "--load", type=float, default=0.30,
                   help="Offered load (fraction of line rate). Default 0.30")
    p.add_argument("--mean-size", type=int, default=100_000,
                   help="Mean flow size in bytes. Sirius default: 100 KB")
    p.add_argument("--pareto-shape", type=float, default=1.05,
                   help="Pareto shape. Sirius default: 1.05")
    p.add_argument("--max-flows", type=int, default=50_000,
                   help="Number of flows to generate")
    p.add_argument("--max-size", type=int, default=100_000_000,
                   help="Cap on flow size (bytes). Default 100 MB to keep traces small.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("-o", "--out", required=True)
    args = p.parse_args()

    rng = random.Random(args.seed)

    R_bps = args.rate_gbps * 1e9
    F = args.mean_size * 8  # mean flow bits
    # tau (mean inter-arrival per flow, system-wide):
    # L = F / (R * N * tau)  =>  tau = F / (R * N * L)
    tau = F / (R_bps * args.num_nodes * args.load)

    print(f"Generating workload:", file=sys.stderr)
    print(f"  N={args.num_nodes}, R={args.rate_gbps} Gbps, L={args.load}", file=sys.stderr)
    print(f"  Mean flow size: {args.mean_size} B, Pareto shape: {args.pareto_shape}", file=sys.stderr)
    print(f"  Mean inter-arrival: {tau*1e6:.3f} us", file=sys.stderr)
    print(f"  Generating {args.max_flows} flows", file=sys.stderr)

    t = 0.0
    sizes = []
    with open(args.out, "w") as f:
        for fid in range(args.max_flows):
            # Poisson arrivals: inter-arrival ~ Exp(1/tau)
            t += rng.expovariate(1.0 / tau)
            # Source / dest uniform, no self-loops
            src = rng.randrange(args.num_nodes)
            dst = rng.randrange(args.num_nodes - 1)
            if dst >= src:
                dst += 1
            # Pareto-distributed flow size, capped
            size = int(pareto_sample(args.pareto_shape, args.mean_size, rng))
            size = max(size, 64)  # at least one cell
            size = min(size, args.max_size)
            sizes.append(size)
            f.write(f"{fid},{src},{dst},{size},{t:.9f}\n")

    sizes.sort()
    print(f"  Total bytes: {sum(sizes):,}", file=sys.stderr)
    print(f"  Min/median/max flow size: {sizes[0]:,} / {sizes[len(sizes)//2]:,} / {sizes[-1]:,} B", file=sys.stderr)
    print(f"  Simulated time span: {t*1000:.2f} ms", file=sys.stderr)
    print(f"Wrote {args.max_flows} flows to {args.out}", file=sys.stderr)

if __name__ == "__main__":
    main()
