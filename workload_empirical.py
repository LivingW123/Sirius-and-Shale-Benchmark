"""
Empirical-CDF flow-size sampler for the VL2 workload.

Implements Option A from Phase 1 Step 2 of the benchmark plan:
inverse-transform sampling over the empirical CDF in vl2_fscdf.csv
with log-linear interpolation between table points (since sizes span
seven orders of magnitude, linear interpolation in size would bias
samples toward the upper end of every bin).

Public API
----------
load_cdf(path) -> (sizes_np, cdfs_np)
    Read and validate a 2-column CSV (size_bytes, cdf).

EmpiricalSampler(sizes, cdfs, rng=None)
    .sample_one()        -> int (bytes)
    .sample(n)           -> np.ndarray[int64], shape (n,)
    .analytic_mean()     -> float (closed-form mean under log-linear interp)

CLI
---
$ python workload_empirical.py --n 1000000 --seed 0 --out samples.npy
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def load_cdf(path):
    """Load a 2-column CSV (size_bytes, cdf) and validate it."""
    rows = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            rows.append((float(row[0]), float(row[1])))
    sizes = np.array([r[0] for r in rows], dtype=np.float64)
    cdfs = np.array([r[1] for r in rows], dtype=np.float64)

    assert sizes.ndim == 1 and sizes.size >= 2, "need >=2 points"
    assert np.all(np.diff(sizes) > 0), "sizes must be strictly increasing"
    assert np.all(np.diff(cdfs) >= 0), "cdf must be non-decreasing"
    assert cdfs[0] == 0.0, f"cdf must start at 0, got {cdfs[0]}"
    assert cdfs[-1] == 1.0, f"cdf must end at 1, got {cdfs[-1]}"
    assert sizes[0] > 0, "sizes must be positive for log-linear interp"
    return sizes, cdfs


class EmpiricalSampler:
    """
    Inverse-transform sampler over an empirical CDF with log-linear
    interpolation between table points.

    Given table (s_i, F_i), for u ~ U(0,1) find i s.t. F_i <= u < F_{i+1}
    and return
        size = s_i * (s_{i+1} / s_i) ** ((u - F_i) / (F_{i+1} - F_i))
    Result is rounded to an integer number of bytes and clamped to
    [s_0, s_{-1}].
    """

    def __init__(self, sizes, cdfs, rng=None):
        self.sizes = np.asarray(sizes, dtype=np.float64)
        self.cdfs = np.asarray(cdfs, dtype=np.float64)
        self.log_sizes = np.log(self.sizes)
        self.rng = rng if rng is not None else np.random.default_rng()

    def sample(self, n):
        u = self.rng.random(n)
        idx = np.searchsorted(self.cdfs, u, side="right")
        idx = np.clip(idx, 1, len(self.cdfs) - 1)
        lo = idx - 1
        denom = self.cdfs[idx] - self.cdfs[lo]
        denom = np.where(denom > 0, denom, 1.0)
        frac = (u - self.cdfs[lo]) / denom
        log_s = self.log_sizes[lo] + frac * (self.log_sizes[idx] - self.log_sizes[lo])
        out = np.exp(log_s)
        out = np.clip(out, self.sizes[0], self.sizes[-1])
        return np.rint(out).astype(np.int64)

    def sample_one(self):
        return int(self.sample(1)[0])

    def analytic_mean(self):
        """
        Closed-form mean under log-linear interpolation. Within bin i,
        size is log-uniform on [s_i, s_{i+1}] with mass (F_{i+1} - F_i),
        and the mean of a log-uniform on [a, b] is (b - a) / log(b / a).
        """
        total = 0.0
        for i in range(len(self.sizes) - 1):
            mass = self.cdfs[i + 1] - self.cdfs[i]
            if mass <= 0:
                continue
            a, b = float(self.sizes[i]), float(self.sizes[i + 1])
            if b == a:
                bin_mean = a
            else:
                bin_mean = (b - a) / np.log(b / a)
            total += mass * bin_mean
        return total


def _main():
    p = argparse.ArgumentParser(description="VL2 empirical-CDF flow-size sampler")
    p.add_argument("--cdf", default="vl2_fscdf.csv")
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    sizes, cdfs = load_cdf(args.cdf)
    sampler = EmpiricalSampler(sizes, cdfs, rng=np.random.default_rng(args.seed))
    samples = sampler.sample(args.n)

    print(f"drew {args.n:,} samples (seed={args.seed}) from {args.cdf}")
    print(f"  analytic mean = {sampler.analytic_mean():>15,.0f} B")
    print(f"  min      = {samples.min():>15,} B")
    print(f"  median   = {int(np.median(samples)):>15,} B")
    print(f"  mean     = {int(samples.mean()):>15,} B")
    print(f"  p90      = {int(np.percentile(samples, 90)):>15,} B")
    print(f"  p99      = {int(np.percentile(samples, 99)):>15,} B")
    print(f"  p99.9    = {int(np.percentile(samples, 99.9)):>15,} B")
    print(f"  max      = {samples.max():>15,} B")

    if args.out:
        np.save(args.out, samples)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    _main()
