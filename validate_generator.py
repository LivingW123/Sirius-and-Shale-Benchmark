"""
Validate the flow trace generator.

Checks the parts of the generator that should be exact regardless of
workload:
  1. Inter-arrival times are exponentially distributed with the
     requested rate. Specifically:
        - mean(IAT) ~ 1/lambda within sampling tolerance
        - KS distance against Exponential(lambda) is small
  2. Source and destination nodes are uniform on [0, N).
        - chi-squared p-value against uniform > 0.01
  3. No self-loops: src != dst for every flow.
  4. Trace is time-sorted: arrival_time_ns strictly non-decreasing.
  5. Flow sizes come from the workload sampler -- delegated to
     validate_empirical.py / validate_pareto.py, since the size
     pipeline doesn't change inside the generator.

Output:
  figures/generator_validation.png  (IAT histogram + src/dst histogram)
  exit 0 on pass, 1 on fail
"""

from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

from flow_generator import (
    generate_trace,
    lambda_from_load,
    load_workload,
)


def ks_vs_exponential(iats_ns: np.ndarray, lam_per_sec: float) -> float:
    """KS distance against Exponential(lambda) using ns IATs."""
    # Convert lambda from per-sec to per-ns so the analytic CDF matches.
    lam_per_ns = lam_per_sec / 1e9
    sorted_iat = np.sort(iats_ns).astype(np.float64)
    n = len(sorted_iat)
    emp = np.arange(1, n + 1) / n
    ana = 1.0 - np.exp(-lam_per_ns * sorted_iat)
    return float(np.max(np.abs(emp - ana)))


def chi_square_uniform(samples: np.ndarray, n_categories: int) -> float:
    """
    Chi-squared statistic for goodness-of-fit to discrete uniform on
    [0, n_categories). Returns the p-value (higher = more uniform).
    """
    counts = np.bincount(samples, minlength=n_categories)[:n_categories]
    expected = len(samples) / n_categories
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    # df = n_categories - 1.  Use scipy if available, else asymptotic.
    try:
        from scipy.stats import chi2 as chi2_dist  # type: ignore
        p = 1.0 - float(chi2_dist.cdf(chi2, df=n_categories - 1))
    except Exception:
        # Without scipy, fall back to a simple comparison: chi2 / df
        # should be ~1 under the null. Treat ratio > 1.5 as suspicious.
        ratio = chi2 / (n_categories - 1)
        p = 1.0 if ratio < 1.5 else 0.0
    return p


def main() -> int:
    # Use a load and node count that produce many flows quickly.
    workload_path = "workload_empirical.yaml"
    n_nodes = 256          # smaller N so chi-squared has enough per-bucket mass
    n_flows = 1_000_000
    load = 0.25
    per_server_bw_bps = 50e9
    seed = 0

    rng = np.random.default_rng(seed)
    wl = load_workload(workload_path, rng)
    lam = lambda_from_load(load, n_nodes, per_server_bw_bps, wl.mean_bytes)

    trace = generate_trace(wl.sampler, n_flows, n_nodes, lam, rng)

    print(f"workload         = {wl.name}")
    print(f"mean_flow_bytes  = {wl.mean_bytes:,.0f}")
    print(f"N                = {n_nodes}")
    print(f"n_flows          = {n_flows:,}")
    print(f"lambda           = {lam:.3e} flows/sec  "
          f"(mean IAT = {1e9/lam:.2f} ns)")

    # --- check 1: IATs ---
    arrivals = trace["arrival_time_ns"]
    iats_ns = np.diff(arrivals).astype(np.float64)
    # Prepend the first arrival as its own IAT from t=0 so we don't lose one.
    iats_ns = np.concatenate([[float(arrivals[0])], iats_ns])
    mean_iat = iats_ns.mean()
    expected_mean = 1e9 / lam
    iat_err = abs(mean_iat - expected_mean) / expected_mean
    ks_exp = ks_vs_exponential(iats_ns, lam)
    print()
    print(f"IAT mean         = {mean_iat:>15,.2f} ns")
    print(f"IAT mean target  = {expected_mean:>15,.2f} ns")
    print(f"IAT mean error   = {iat_err*100:.3f}%   (target < 1%)")
    print(f"IAT KS vs Exp    = {ks_exp:.4f}        (target < 0.01)")

    # --- check 2/3: src, dst uniform, no self-loops ---
    src_p = chi_square_uniform(trace["src"].astype(np.int64), n_nodes)
    dst_p = chi_square_uniform(trace["dst"].astype(np.int64), n_nodes)
    n_self_loops = int(np.sum(trace["src"] == trace["dst"]))
    print()
    print(f"src chi-sq p     = {src_p:.4f}   (target > 0.01)")
    print(f"dst chi-sq p     = {dst_p:.4f}   (target > 0.01)")
    print(f"self-loops       = {n_self_loops}        (target = 0)")

    # --- check 4: time-sorted ---
    sorted_ok = bool(np.all(np.diff(arrivals) >= 0))
    print(f"time-sorted      = {sorted_ok}     (target = True)")

    # --- plot ---
    os.makedirs("figures", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # IAT histogram on log-y to show the exponential tail.
    ax = axes[0]
    bins = np.linspace(0, np.percentile(iats_ns, 99.5), 60)
    ax.hist(iats_ns, bins=bins, color="steelblue", alpha=0.75,
            label="sampled IATs", density=True)
    centers = 0.5 * (bins[:-1] + bins[1:])
    lam_per_ns = lam / 1e9
    ax.plot(centers, lam_per_ns * np.exp(-lam_per_ns * centers),
            color="darkorange", linewidth=1.8, label="Exponential PDF")
    ax.set_yscale("log")
    ax.set_xlabel("Inter-arrival time (ns)")
    ax.set_ylabel("density")
    ax.set_title("IATs vs Exponential")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)

    # src histogram
    ax = axes[1]
    ax.hist(trace["src"], bins=np.arange(n_nodes + 1), color="seagreen",
            alpha=0.75)
    ax.axhline(n_flows / n_nodes, color="black", linestyle="--",
               linewidth=1, label="expected")
    ax.set_xlabel("src node")
    ax.set_ylabel("count")
    ax.set_title(f"src uniformity (N={n_nodes})")
    ax.legend()

    # dst histogram
    ax = axes[2]
    ax.hist(trace["dst"], bins=np.arange(n_nodes + 1), color="indianred",
            alpha=0.75)
    ax.axhline(n_flows / n_nodes, color="black", linestyle="--",
               linewidth=1, label="expected")
    ax.set_xlabel("dst node")
    ax.set_ylabel("count")
    ax.set_title(f"dst uniformity (N={n_nodes})")
    ax.legend()

    plt.tight_layout()
    out = "figures/generator_validation.png"
    plt.savefig(out, dpi=140)
    print(f"\nwrote {out}")

    ok = (
        iat_err < 0.01
        and ks_exp < 0.01
        and src_p > 0.01
        and dst_p > 0.01
        and n_self_loops == 0
        and sorted_ok
    )
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
