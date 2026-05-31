"""
Pareto flow-size sampler for the Sirius-style workload.

Implements Option B from Phase 1 Step 2 of the benchmark plan:
inverse-transform sampling from a Pareto Type I distribution with
shape alpha = 1.05 and mean 100 KB (the form used by Sirius, refs
[2, 3]).

Pareto Type I:
    pdf:  f(x) = a * x_min^a / x^(a+1)            x >= x_min
    CDF:  F(x) = 1 - (x_min/x)^a
    mean: a * x_min / (a - 1)                     (finite when a > 1)
    inv:  F^{-1}(u) = x_min / (1 - u)^(1/a)

Given a target mean mu and shape a > 1, we get
    x_min = mu * (a - 1) / a.

For a = 1.05, mu = 100 KB this gives x_min ~= 4761.9 B.

Variance is infinite for a in (1, 2], so the upper tail is unbounded.
We clamp at `size_max_bytes` (default 1 GB, matching Option A). With
a = 1.05 and x_min = 4762, the clip fraction is (x_min/x_max)^a ~=
2.6e-6 -- negligible.

Public API
----------
pareto_xmin(alpha, mean) -> float
pareto_cdf(x, alpha, x_min) -> float | np.ndarray
pareto_inv_cdf(u, alpha, x_min) -> np.ndarray

ParetoSampler(alpha, mean_bytes, size_max=1e9, rng=None)
    .sample_one()        -> int (bytes)
    .sample(n)           -> np.ndarray[int64], shape (n,)
    .clip_count          -> int  (number of samples clamped in last call)
    .x_min               -> float

CLI
---
$ python workload_pareto.py --n 1000000 --seed 0 --out samples.npy
"""

from __future__ import annotations

import argparse
from typing import Optional

import numpy as np


def pareto_xmin(alpha: float, mean: float) -> float:
    """Return x_min such that Pareto(alpha, x_min) has the given mean."""
    if alpha <= 1.0:
        raise ValueError(f"alpha must be > 1 for finite mean, got {alpha}")
    return mean * (alpha - 1.0) / alpha


def pareto_cdf(x, alpha: float, x_min: float):
    """Analytic CDF: F(x) = 1 - (x_min/x)^alpha for x >= x_min, else 0."""
    x = np.asarray(x, dtype=np.float64)
    out = np.where(x < x_min, 0.0, 1.0 - (x_min / np.maximum(x, x_min)) ** alpha)
    return out


def pareto_inv_cdf(u, alpha: float, x_min: float):
    """Analytic inverse CDF: F^{-1}(u) = x_min / (1 - u)^(1/alpha)."""
    u = np.asarray(u, dtype=np.float64)
    # Guard u == 1.0 (which would give inf) by nudging into the open interval.
    one_minus_u = np.where(u >= 1.0, np.finfo(np.float64).tiny, 1.0 - u)
    return x_min * one_minus_u ** (-1.0 / alpha)


class ParetoSampler:
    """Inverse-transform sampler for Pareto Type I, clamped at size_max."""

    def __init__(
        self,
        alpha: float = 1.05,
        mean_bytes: float = 100_000.0,
        size_max: float = 1_000_000_000.0,
        rng: Optional[np.random.Generator] = None,
    ):
        self.alpha = float(alpha)
        self.mean_bytes = float(mean_bytes)
        self.size_max = float(size_max)
        self.x_min = pareto_xmin(self.alpha, self.mean_bytes)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.clip_count = 0

    def sample(self, n: int) -> np.ndarray:
        u = self.rng.random(n)
        # one_minus_u in (0, 1]; subtract from 1 *carefully* -- when u is
        # extremely close to 1, 1-u rounds to 0 and the power blows up. Cap
        # at tiny to avoid inf; those rare samples will be clipped anyway.
        one_minus_u = np.maximum(1.0 - u, np.finfo(np.float64).tiny)
        raw = self.x_min * one_minus_u ** (-1.0 / self.alpha)
        clipped = raw > self.size_max
        self.clip_count = int(clipped.sum())
        out = np.where(clipped, self.size_max, raw)
        out = np.maximum(out, self.x_min)
        return np.rint(out).astype(np.int64)

    def sample_one(self) -> int:
        return int(self.sample(1)[0])


def _main() -> None:
    p = argparse.ArgumentParser(description="Pareto(1.05, 100KB) flow-size sampler")
    p.add_argument("--alpha", type=float, default=1.05)
    p.add_argument("--mean", type=float, default=100_000.0, help="target mean in bytes")
    p.add_argument("--size-max", type=float, default=1_000_000_000.0, help="upper clamp")
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="optional .npy output path")
    args = p.parse_args()

    sampler = ParetoSampler(
        alpha=args.alpha,
        mean_bytes=args.mean,
        size_max=args.size_max,
        rng=np.random.default_rng(args.seed),
    )
    samples = sampler.sample(args.n)

    print(f"Pareto(alpha={args.alpha}, mean={args.mean:.0f} B)")
    print(f"  x_min       = {sampler.x_min:.2f} B")
    print(f"  size_max    = {sampler.size_max:.0f} B (upper clamp)")
    print(f"  drew {args.n:,} samples (seed={args.seed})")
    print(f"  min         = {samples.min():>15,} B")
    print(f"  median      = {int(np.median(samples)):>15,} B")
    print(f"  mean        = {int(samples.mean()):>15,} B")
    print(f"  p90         = {int(np.percentile(samples, 90)):>15,} B")
    print(f"  p99         = {int(np.percentile(samples, 99)):>15,} B")
    print(f"  p99.9       = {int(np.percentile(samples, 99.9)):>15,} B")
    print(f"  max         = {samples.max():>15,} B")
    print(f"  clipped     = {sampler.clip_count} / {args.n}  "
          f"({sampler.clip_count/args.n*100:.5f}%)")

    if args.out:
        np.save(args.out, samples)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    _main()
