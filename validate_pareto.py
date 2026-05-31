"""
Validate the Pareto sampler.

Differences from validate_empirical.py:
  - There's no input CDF *table* to compare against -- the reference is
    the analytic Pareto CDF, F(x) = 1 - (x_min/x)^alpha. So we evaluate
    F at a grid of x values and compare to the sampler's empirical CDF
    at those same points (KS-like statistic).
  - We also check the realized mean against both the unbounded analytic
    mean (the 100 KB target) and the clamped analytic mean (what infinite
    samples would actually converge to given the 1 GB upper cap).
  - We report how many samples were clipped at 1 GB.

The overlay plot puts three curves on one axis:
  1. the sampler's empirical CDF
  2. the analytic Pareto CDF
  3. the VL2 empirical CDF (from vl2_fscdf.csv)
The third curve isn't a target -- it's there to make the workload
mismatch between Sirius and Shale visible at a glance.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

from workload_empirical import load_cdf
from workload_pareto import ParetoSampler, pareto_cdf


def ks_vs_analytic(samples, alpha, x_min, grid):
    """Max |F_sampler(x) - F_pareto(x)| on the supplied grid."""
    sorted_s = np.sort(samples)
    n = len(sorted_s)
    diffs = []
    for x in grid:
        emp = np.searchsorted(sorted_s, x, side="right") / n
        ana = float(pareto_cdf(x, alpha, x_min))
        diffs.append(abs(emp - ana))
    return float(max(diffs))


def clamped_pareto_mean(alpha, x_min, x_max):
    """
    Analytic mean of the *clamped* distribution: samples > x_max are
    pinned to x_max (point mass), so the realized distribution differs
    from unbounded Pareto. E[X_clamped] = integral_{x_min}^{x_max} x
    f(x) dx + x_max * P(X > x_max).
    """
    a = alpha
    body = (a * x_min ** a / (1.0 - a)) * (x_max ** (1.0 - a) - x_min ** (1.0 - a))
    tail = x_max * (x_min / x_max) ** a
    return body + tail


def main():
    alpha = 1.05
    mean_bytes = 100_000.0
    size_max = 1_000_000_000.0
    n = 1_000_000

    sampler = ParetoSampler(
        alpha=alpha,
        mean_bytes=mean_bytes,
        size_max=size_max,
        rng=np.random.default_rng(0),
    )
    samples = sampler.sample(n)

    x_min = sampler.x_min
    analytic_median = x_min / 0.5 ** (1.0 / alpha)
    cmean = clamped_pareto_mean(alpha, x_min, size_max)

    print(f"Pareto(alpha={alpha}, mean={mean_bytes:.0f} B)")
    print(f"  x_min            = {x_min:.4f} B")
    print(f"  size_max (clamp) = {size_max:.0f} B")
    print(f"  drew {n:,} samples (seed=0)")
    print(f"  min              = {samples.min():>15,} B")
    print(f"  analytic median  = {analytic_median:>15,.0f} B")
    print(f"  sampled median   = {int(np.median(samples)):>15,} B")
    print(f"  unbounded mean   = {int(mean_bytes):>15,} B   (100 KB target)")
    print(f"  clamped mean     = {cmean:>15,.0f} B   (E[X] with 1 GB cap)")
    print(f"  sampled mean     = {int(samples.mean()):>15,} B")
    print(f"  p90              = {int(np.percentile(samples, 90)):>15,} B")
    print(f"  p99              = {int(np.percentile(samples, 99)):>15,} B")
    print(f"  p99.9            = {int(np.percentile(samples, 99.9)):>15,} B")
    print(f"  max              = {samples.max():>15,} B")
    print(f"  clipped          = {sampler.clip_count} / {n} "
          f"({sampler.clip_count/n*100:.5f}%)")

    grid = np.logspace(np.log10(x_min), np.log10(size_max), 60)
    ks = ks_vs_analytic(samples, alpha, x_min, grid)
    print(f"  KS vs analytic   = {ks:.4f}   (target < 0.01)")

    os.makedirs("figures", exist_ok=True)
    sorted_s = np.sort(samples)
    emp_cdf = np.arange(1, n + 1) / n

    plot_grid = np.logspace(np.log10(x_min), np.log10(size_max), 400)
    ana_cdf = pareto_cdf(plot_grid, alpha, x_min)

    vl2_sizes, vl2_cdfs = load_cdf("vl2_fscdf.csv")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sorted_s, emp_cdf, color="steelblue", linewidth=1.5,
            label=f"sampler empirical CDF (n={n:,})")
    ax.plot(plot_grid, ana_cdf, color="darkorange", linewidth=1.2,
            linestyle="--", label=f"analytic Pareto(a={alpha}, mean=100 KB)")
    ax.plot(vl2_sizes, vl2_cdfs, "o-", color="seagreen", markersize=5,
            linewidth=1.0, alpha=0.7, label="VL2 empirical CDF (reference)")

    ax.set_xscale("log")
    ax.set_xlim(left=max(1, x_min * 0.5), right=size_max * 2)
    ax.set_xlabel("Flow size (bytes)", fontsize=12)
    ax.set_ylabel("CDF", fontsize=12)
    ax.set_title("Pareto sampler validation (Option B)", fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)
    ax.legend(loc="lower right", fontsize=10)

    plt.tight_layout()
    out = "figures/pareto_validation.png"
    plt.savefig(out, dpi=150)
    print(f"wrote {out}")

    sampled_vs_clamped = samples.mean() / cmean
    print(f"  sampled/clamped mean = {sampled_vs_clamped:.3f}  "
          f"(should be near 1.0; mean of clamped distribution is realizable)")
    ok = ks < 0.01
    print("OK" if ok else "FAIL: KS distance above tolerance")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
