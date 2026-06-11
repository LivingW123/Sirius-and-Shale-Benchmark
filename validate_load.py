"""
Phase 3 validation: load definition and realized-load checks.

Checks
------
1. lambda_from_load / load_from_lambda round-trip is exact.
2. Pareto expected-load ratio matches the clamped analytic mean
   documented in workload_pareto.yaml (48,394 B / 100,000 B = 0.484).
3. Generated traces (n=1M) hit their expected realized load for both
   workloads at L = 0.25 and L = 0.85.
4. Spot-check lambda magnitudes against hand calculations.

Run:  python validate_load.py
"""

from __future__ import annotations

import sys

import numpy as np
import yaml

from flow_generator import generate_trace, lambda_from_load, load_workload
from load_model import (SIRIUS_NETWORK, check_realized_load,
                        expected_load_ratio, load_from_lambda)

N_FLOWS = 1_000_000
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    net = SIRIUS_NETWORK

    # 1. Round-trip.
    for L in (0.1, 0.24, 0.5, 0.9):
        lam = lambda_from_load(L, net.n_nodes, net.bw_bps, 100_000)
        back = load_from_lambda(lam, net, 100_000)
        check("round-trip", abs(back - L) < 1e-12,
              f"L={L} -> lambda={lam:.4e} -> L={back}")

    # 2. Pareto clamp ratio vs YAML-documented clamped mean.
    with open("workload_pareto.yaml") as f:
        pspec = yaml.safe_load(f)
    ratio = expected_load_ratio(pspec)
    check("pareto clamp ratio", abs(ratio - 0.48394) < 0.001,
          f"expected_load_ratio={ratio:.5f} (YAML clamped mean 48,394 B "
          f"/ nominal 100,000 B = 0.48394)")

    # 3. Hand-check lambda: L=0.25, empirical mean ~4.4406e6 B.
    #    lambda = 0.25 * 3072 * 50e9 / (8 * 4.4406e6)
    #           = 3.84e13 / 3.5525e7 ~= 1.0809e6 / s.
    rng = np.random.default_rng(0)
    wl_emp = load_workload("workload_empirical.yaml", rng)
    lam = lambda_from_load(0.25, net.n_nodes, net.bw_bps, wl_emp.mean_bytes)
    check("lambda magnitude", abs(lam - 1.0809e6) / 1.0809e6 < 0.01,
          f"empirical L=0.25 -> lambda={lam:.4e}/s (hand calc 1.0809e6)")

    # 4. Realized load on generated traces.
    for wl_yaml in ("workload_empirical.yaml", "workload_pareto.yaml"):
        with open(wl_yaml) as f:
            spec = yaml.safe_load(f)
        ratio = expected_load_ratio(spec)
        for L in (0.25, 0.85):
            rng = np.random.default_rng(0)
            wl = load_workload(wl_yaml, rng)
            lam = lambda_from_load(L, net.n_nodes, net.bw_bps, wl.mean_bytes)
            trace = generate_trace(wl.sampler, N_FLOWS, net.n_nodes, lam, rng)
            ok, realized, consistent, analytic = check_realized_load(
                trace, net, L, wl.mean_bytes, ratio)
            check(f"wiring {wl.name} L={L}", ok,
                  f"realized={realized:.4f} vs self-consistent "
                  f"{consistent:.4f} (analytic {analytic:.4f} = "
                  f"target {L} x ratio {ratio:.3f})")
            # At n=1M the empirical workload's sample mean should also
            # be near its analytic mean (gate at 10%); Pareto converges
            # too slowly to gate even at 1M.
            if wl.distribution == "empirical_cdf":
                conv_ok = abs(realized - analytic) <= 0.10 * analytic
                check(f"convergence {wl.name} L={L}", conv_ok,
                      f"realized={realized:.4f} vs analytic {analytic:.4f}")

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURE(S): {FAILURES}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
