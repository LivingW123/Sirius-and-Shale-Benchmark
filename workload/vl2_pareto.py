"""Sirius's Pareto fit to the VL2 heavy-tailed workload.

Sirius (Section 7) describes its synthetic workload as flow sizes drawn from
a Pareto distribution with shape parameter alpha = 1.05 and mean 100 KB,
modeled after the VL2 [31] and DCTCP [1] datacenter traces.

For Pareto(alpha, x_m):
    mean = alpha * x_m / (alpha - 1)   (defined only for alpha > 1)

So x_m = mean * (alpha - 1) / alpha = 100_000 * 0.05 / 1.05 ~= 4761.9 bytes.

Note: alpha = 1.05 is extremely heavy-tailed; the variance is infinite and
the empirical mean of a finite sample is very noisy. The paper accepts this
as a feature - it's what makes the workload stress congestion.
"""

import random

PARETO_ALPHA = 1.05
PARETO_MEAN_BYTES = 100_000
PARETO_XM = PARETO_MEAN_BYTES * (PARETO_ALPHA - 1) / PARETO_ALPHA  # ~4761.9


def sample_pareto_flow_size(rng: random.Random,
                            cap_bytes: int | None = 1_000_000_000) -> int:
    """Draw one flow size (bytes) from Pareto(alpha=1.05, mean=100KB).

    cap_bytes truncates the tail at 1 GB by default - matches VL2's observed
    maximum and prevents the simulator from being handed absurdly large flows
    that the infinite-variance distribution will occasionally produce.
    """
    u = rng.random()
    # Inverse CDF: x = x_m / (1 - u)^(1/alpha)
    size = PARETO_XM / (1.0 - u) ** (1.0 / PARETO_ALPHA)
    if cap_bytes is not None and size > cap_bytes:
        size = cap_bytes
    return max(1, int(size))
