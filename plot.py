#!/usr/bin/env python3
"""Plot size-normalized FCT vs flow size, comparing the three configurations."""
import csv
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAYLOAD = 562
SLOT = 100e-9
PROP_TICKS = math.ceil(500e-9 / SLOT)

BUCKETS = [
    ("4-16kB",     4*1024,     16*1024),
    ("16-64kB",    16*1024,    64*1024),
    ("64-256kB",   64*1024,    256*1024),
    ("256kB-1MB",  256*1024,   1024*1024),
    ("1-4MB",      1024*1024,  4*1024*1024),
    ("4-16MB",     4*1024*1024, 16*1024*1024),
]
LABELS = [b[0] for b in BUCKETS]

def percentile(xs, p):
    if not xs: return float("nan")
    xs = sorted(xs)
    k = (len(xs)-1) * p / 100
    f = int(k); c = min(f+1, len(xs)-1)
    return xs[f] + (xs[c]-xs[f])*(k-f) if f != c else xs[f]

def load(path):
    rows = []
    with open(path) as f:
        for r in csv.reader(f):
            if len(r) < 4: continue
            try:
                nf, dur = int(r[1]), int(r[2])
            except ValueError:
                continue
            rows.append((nf * PAYLOAD, dur / (nf + PROP_TICKS), dur * SLOT))
    return rows

def bucketize(rows, percentile_val):
    norm, secs = [], []
    for label, lo, hi in BUCKETS:
        bf = [(n, s) for sz, n, s in rows if lo <= sz < hi]
        if bf:
            norm.append(percentile([x[0] for x in bf], percentile_val))
            secs.append(percentile([x[1] for x in bf], percentile_val) * 1e6)
        else:
            norm.append(float("nan")); secs.append(float("nan"))
    return norm, secs

runs = [
    ("Sirius (h=1)",       "results/sirius_h1/fct.csv",       "#d62728", "o"),
    ("Shale (h=2, no CC)", "results/shale_h2/fct.csv",        "#888888", "s"),
    ("Shale (h=2, HBH)",   "results/shale_h2_hbh/fct.csv",    "#1f77b4", "^"),
]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

for label, path, color, marker in runs:
    rows = load(path)
    n99, _   = bucketize(rows, 99)
    n999, _  = bucketize(rows, 99.9)
    axes[0].plot(LABELS, n99,  marker=marker, color=color, label=label, lw=1.6)
    axes[1].plot(LABELS, n999, marker=marker, color=color, label=label, lw=1.6)

for ax, p in zip(axes, ["99%", "99.9%"]):
    ax.set_yscale("log")
    ax.set_xlabel("Flow size bucket")
    ax.set_ylabel(f"{p} size-normalized FCT")
    ax.set_title(f"{p} FCT vs flow size  (N=144, 50Gbps, L=0.20)")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=8, loc="best")
    for t in ax.get_xticklabels():
        t.set_rotation(20)

fig.suptitle("Sirius (h=1) vs Shale (h=2) on identical Pareto heavy-tailed workload", y=1.02)
plt.tight_layout()
plt.savefig("results/comparison.png", dpi=140, bbox_inches="tight")
print("Wrote results/comparison.png")
