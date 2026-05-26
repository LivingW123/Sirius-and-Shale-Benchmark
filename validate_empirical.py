"""
Validate the empirical-CDF sampler.

Checks:
  1. KS distance between the sampler's empirical CDF and the input
     table (should be small, <1e-2 with 1M samples).
  2. Summary statistics (min/median/mean/p90/p99/p99.9/max).
  3. Bytes-weighted CDF (each sample weighted by its size). This is the
     critical Option-A check: VL2 Figure 2 shows the total-bytes CDF
     concentrating near the upper end, and Option A's whole purpose is
     to preserve that shape.
  4. Overlay plot: input CDF + empirical CDF of samples + bytes-weighted CDF.

Output:
  figures/vl2_validation.png
  prints stats to stdout.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

from workload_empirical import EmpiricalSampler, load_cdf


def ks_distance(samples: np.ndarray, sizes: np.ndarray, cdfs: np.ndarray) -> float:
    """Max |F_sampler(s_i) - F_input(s_i)| at the table's knots."""
    sorted_s = np.sort(samples)
    diffs = []
    for s, f in zip(sizes, cdfs):
        emp = np.searchsorted(sorted_s, s, side="right") / len(sorted_s)
        diffs.append(abs(emp - f))
    return float(max(diffs))


def bytes_weighted_cdf(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (sorted_sizes, cumulative_byte_fraction)."""
    s = np.sort(samples).astype(np.float64)
    cum = np.cumsum(s)
    cum /= cum[-1]
    return s, cum


def main() -> int:
    sizes, cdfs = load_cdf("vl2_fscdf.csv")
    rng = np.random.default_rng(0)
    sampler = EmpiricalSampler(sizes, cdfs, rng=rng)

    n = 1_000_000
    samples = sampler.sample(n)

    print(f"drew {n:,} samples")
    print(f"  min      = {samples.min():>15,} B")
    print(f"  median   = {int(np.median(samples)):>15,} B")
    print(f"  mean     = {int(samples.mean()):>15,} B")
    print(f"  p90      = {int(np.percentile(samples, 90)):>15,} B")
    print(f"  p99      = {int(np.percentile(samples, 99)):>15,} B")
    print(f"  p99.9    = {int(np.percentile(samples, 99.9)):>15,} B")
    print(f"  max      = {samples.max():>15,} B")

    ks = ks_distance(samples, sizes, cdfs)
    print(f"  KS dist  = {ks:.4f}  (target < 0.01)")

    # ---- plot overlay ----
    os.makedirs("figures", exist_ok=True)
    sorted_s = np.sort(samples)
    emp_cdf = np.arange(1, len(sorted_s) + 1) / len(sorted_s)
    s_b, cum_b = bytes_weighted_cdf(samples)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sorted_s, emp_cdf, color="steelblue", linewidth=1.5,
            label=f"sampler empirical CDF (n={n:,})")
    ax.plot(sizes, cdfs, "o-", color="darkorange", markersize=6, linewidth=1.0,
            label="VL2 input CDF (table)")
    ax.plot(s_b, cum_b, color="seagreen", linewidth=1.5, linestyle="--",
            label="bytes-weighted CDF (samples)")

    ax.set_xscale("log")
    ax.set_xlim(left=max(1, sizes[0] * 0.5))
    ax.set_xlabel("Flow size (bytes)", fontsize=12)
    ax.set_ylabel("CDF", fontsize=12)
    ax.set_title("VL2 empirical sampler validation", fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)
    ax.legend(loc="lower right", fontsize=10)

    plt.tight_layout()
    out = "figures/vl2_validation.png"
    plt.savefig(out, dpi=150)
    print(f"wrote {out}")

    ok = ks < 0.01
    print("OK" if ok else "FAIL: KS distance above tolerance")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
