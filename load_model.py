"""
Phase 3 Step 1: canonical load definition.

Load factor
-----------
    L = (lambda * M * 8) / (N * B)

where
    lambda : network-wide Poisson flow arrival rate (flows/sec)
    M      : mean flow size (bytes) -- *nominal*, see conventions below
    N      : number of servers
    B      : per-server bandwidth (bits/sec)

This is the Sirius Section 7 definition. It generalizes Shale's L:
Shale's per-node injection rate is lambda*M*8/N bits/sec, i.e. the same
quantity before dividing by B. L is dimensionless, so values are
comparable across the two systems even if (N, B) differ between runs.

Mean-flow-size conventions (locked for the project)
---------------------------------------------------
- Empirical (Option A): M = EmpiricalSampler.analytic_mean()
  (closed form under log-linear interpolation, ~4.44 MB). The realized
  sample mean converges to this, so realized load ~= target load.
- Pareto (Option B): M = 100,000 B, the *unbounded* analytic mean
  (Sirius's convention), even though the 1 GB clamp makes the realized
  mean ~48.4 KB. Consequence: realized load ~= 0.484 * target load.
  We keep the nominal convention to match Sirius and report both.

Canonical network config (locked for the project)
-------------------------------------------------
    N = 3072 servers (128 racks x 24), B = 50 Gbps
matching Sirius Section 7. Shale-side runs may use different (N, B);
record them in the run manifest -- L itself stays comparable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from flow_generator import lambda_from_load  # single source of truth


@dataclass(frozen=True)
class NetworkConfig:
    n_nodes: int = 3072
    per_server_bw_gbps: float = 50.0

    @property
    def bw_bps(self) -> float:
        return self.per_server_bw_gbps * 1e9


SIRIUS_NETWORK = NetworkConfig()  # the canonical config


def load_from_lambda(lambda_per_sec: float, cfg: NetworkConfig,
                     mean_flow_bytes: float) -> float:
    """Inverse of lambda_from_load."""
    return lambda_per_sec * mean_flow_bytes * 8.0 / (cfg.n_nodes * cfg.bw_bps)


def pareto_clamped_mean(alpha: float, x_min: float, clamp: float) -> float:
    """
    E[min(X, c)] for Pareto Type I:
        x_min + x_min^alpha * (c^(1-alpha) - x_min^(1-alpha)) / (1 - alpha)
    """
    if alpha == 1.0:
        return x_min * (1.0 + np.log(clamp / x_min))
    return x_min + x_min ** alpha * (
        clamp ** (1.0 - alpha) - x_min ** (1.0 - alpha)) / (1.0 - alpha)


def expected_load_ratio(workload_spec: dict) -> float:
    """
    realized_load / target_load expected for a workload YAML dict.

    Empirical: 1.0 (sample mean converges to the analytic mean used for
    lambda). Pareto: clamped_mean / nominal_mean (< 1 because lambda is
    derived from the unbounded mean but samples are clamped).
    """
    if workload_spec["distribution"] == "pareto":
        from workload_pareto import pareto_xmin
        alpha = float(workload_spec["alpha"])
        nominal = float(workload_spec["mean_bytes"])
        clamp = float(workload_spec["size_max_bytes"])
        x_min = pareto_xmin(alpha, nominal)
        return pareto_clamped_mean(alpha, x_min, clamp) / nominal
    return 1.0


def realized_load(trace: np.ndarray, cfg: NetworkConfig) -> float:
    """
    Offered load actually present in a generated trace:
        total_bytes * 8 / (duration * N * B)
    Duration = span of arrival times (first to last).
    """
    duration_ns = int(trace["arrival_time_ns"][-1]) - int(trace["arrival_time_ns"][0])
    if duration_ns <= 0:
        raise ValueError("trace duration must be positive")
    total_bits = float(trace["size_bytes"].sum()) * 8.0
    return total_bits / (duration_ns * 1e-9 * cfg.n_nodes * cfg.bw_bps)


def check_realized_load(trace: np.ndarray, cfg: NetworkConfig,
                        target_load: float, mean_flow_bytes: float,
                        expected_ratio: float = 1.0,
                        rel_tol: float = 0.02) -> tuple[bool, float, float, float]:
    """
    Verify the lambda <-> L wiring of a trace.

    The realized load of a trace is
        realized = target * (sample_mean / mean_used_for_lambda) * noise
    where `noise` is only IAT randomness (tiny at n >= 1e4). So the
    *self-consistency* value `target * sample_mean / M` should match
    `realized` to within ~rel_tol regardless of how slowly the
    heavy-tailed size distribution converges -- this catches unit and
    formula errors without false alarms from sampling noise.

    Distribution-mean convergence (realized vs the *analytic*
    expectation target*expected_ratio) is reported but not gated; with
    alpha=1.05 the sample mean of 100k Pareto draws routinely deviates
    20%+ from the analytic mean. Validate that separately at n >= 1e6.

    Returns (ok, realized, consistent, analytic_expected).
    """
    sample_mean = float(trace["size_bytes"].mean())
    consistent = target_load * sample_mean / mean_flow_bytes
    analytic = target_load * expected_ratio
    realized = realized_load(trace, cfg)
    ok = abs(realized - consistent) <= rel_tol * consistent
    return ok, realized, consistent, analytic
