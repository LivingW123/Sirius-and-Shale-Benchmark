"""VL2 empirical flow-size CDF.

Reconstructed from Greenberg et al., "VL2: A Scalable and Flexible Data Center
Network" (SIGCOMM 2009), Figure 2 (flow size CDF + total-bytes CDF over a
1,500-node Microsoft data-mining cluster). The distribution is heavy-tailed:
most flows are tiny (hellos / metadata), but most bytes live in flows between
~100 MB and ~1 GB, with a mode near 100 MB driven by the DFS chunk size.

Both Shale [14] and Sirius [31] cite this as the source of their
"heavy-tailed" workload. Shale replays the empirical distribution directly;
Sirius approximates it with a Pareto fit (see vl2_pareto.py).

Format: list of (flow_size_bytes, cdf) pairs, sorted by size. Values between
points are linearly interpolated in log-size space (matches how the curve is
drawn in the paper).
"""

import bisect
import math
import random

# (size_bytes, cumulative_probability)
# Reconstructed from the flow-size CDF curve in VL2 Fig 2.
VL2_FLOW_SIZE_CDF = [
    (1e2,    0.00),
    (1e3,    0.50),
    (1e4,    0.60),
    (1e5,    0.70),
    (1e6,    0.80),
    (1e7,    0.86),
    (1e8,    0.93),
    (1e9,    1.00),
]


def sample_vl2_flow_size(rng: random.Random) -> int:
    """Draw one flow size (bytes) from the VL2 empirical CDF.

    Inverse-CDF sampling with log-linear interpolation between knots.
    """
    u = rng.random()
    cdfs = [c for _, c in VL2_FLOW_SIZE_CDF]
    i = bisect.bisect_left(cdfs, u)
    if i == 0:
        return int(VL2_FLOW_SIZE_CDF[0][0])
    if i >= len(VL2_FLOW_SIZE_CDF):
        return int(VL2_FLOW_SIZE_CDF[-1][0])
    s_lo, c_lo = VL2_FLOW_SIZE_CDF[i - 1]
    s_hi, c_hi = VL2_FLOW_SIZE_CDF[i]
    frac = (u - c_lo) / (c_hi - c_lo)
    log_size = math.log(s_lo) + frac * (math.log(s_hi) - math.log(s_lo))
    return max(1, int(math.exp(log_size)))


def mean_vl2_flow_size() -> float:
    """Numerically integrate E[size] from the piecewise log-linear CDF."""
    total = 0.0
    for (s_lo, c_lo), (s_hi, c_hi) in zip(
        VL2_FLOW_SIZE_CDF, VL2_FLOW_SIZE_CDF[1:]
    ):
        # Sample the segment finely.
        n = 200
        for k in range(n):
            u = c_lo + (c_hi - c_lo) * (k + 0.5) / n
            frac = (u - c_lo) / (c_hi - c_lo)
            log_s = math.log(s_lo) + frac * (math.log(s_hi) - math.log(s_lo))
            total += math.exp(log_s) * (c_hi - c_lo) / n
    return total
