#!/usr/bin/env python3
"""
Analyze and compare FCT results from Shale simulator runs.

Output fct.csv format (from src/node.cpp lines 326-330):
    flow_id, num_frames, duration_in_ticks, start_tick

We compute the size-normalized FCT per Shale paper §5:
    norm_fct = duration / (num_frames + prop_delay_ticks)
This normalizes by the line-rate transmission time for a flow of that size.
"""
import csv
import sys
import math
from collections import defaultdict

# Size buckets matching Shale paper Figure 9
BUCKETS = [
    ("0-4kB",      0,         4*1024),
    ("4-16kB",     4*1024,    16*1024),
    ("16-64kB",    16*1024,   64*1024),
    ("64-256kB",   64*1024,   256*1024),
    ("256kB-1MB",  256*1024,  1024*1024),
    ("1-4MB",      1024*1024, 4*1024*1024),
    ("4-16MB",     4*1024*1024, 16*1024*1024),
    ("16MB+",      16*1024*1024, float("inf")),
]

def load_fct(path, payload_bytes, slot_seconds, prop_delay_ticks):
    """Returns list of dicts with size_bytes, duration_ticks, norm_fct."""
    out = []
    with open(path) as f:
        for row in csv.reader(f):
            if len(row) < 4: continue
            try:
                num_frames = int(row[1])
                duration   = int(row[2])
            except ValueError:
                continue
            size_bytes = num_frames * payload_bytes
            denom = num_frames + prop_delay_ticks
            norm_fct = duration / denom if denom > 0 else float("nan")
            duration_seconds = duration * slot_seconds
            out.append({
                "size_bytes": size_bytes,
                "num_frames": num_frames,
                "duration_ticks": duration,
                "duration_sec": duration_seconds,
                "norm_fct": norm_fct,
            })
    return out

def percentile(xs, p):
    if not xs: return float("nan")
    xs = sorted(xs)
    k = (len(xs)-1) * p / 100.0
    f = int(k)
    c = min(f+1, len(xs)-1)
    if f == c: return xs[f]
    return xs[f] + (xs[c] - xs[f]) * (k - f)

def bucket_stats(flows, key):
    out = []
    for name, lo, hi in BUCKETS:
        in_bucket = [f[key] for f in flows if lo <= f["size_bytes"] < hi]
        out.append({
            "bucket": name,
            "n":   len(in_bucket),
            "p50": percentile(in_bucket, 50),
            "p99": percentile(in_bucket, 99),
            "p999": percentile(in_bucket, 99.9),
            "mean": sum(in_bucket)/len(in_bucket) if in_bucket else float("nan"),
        })
    return out

# ----- Configure each run's physical parameters -----
PROP_DELAY_SECONDS = 500e-9
# Both runs use slot=100ns, payload=562 → same bandwidth, so identical normalization
SHARED = dict(payload_bytes=562, slot_seconds=100e-9,
              prop_delay_ticks=int(math.ceil(PROP_DELAY_SECONDS/100e-9)))

runs = {
    "Sirius (h=1)":       "results/sirius_h1/fct.csv",
    "Shale (h=2, no CC)": "results/shale_h2/fct.csv",
    "Shale (h=2, HBH)":   "results/shale_h2_hbh/fct.csv",
}

print(f"{'Bucket':<12} {'system':<15} {'n':>6}  {'p50 (norm)':>10}  {'p99 (norm)':>10}  {'p99.9 (norm)':>12}  {'p99 FCT µs':>10}")
print("-"*95)
results = {}
for name, path in runs.items():
    flows = load_fct(path, **SHARED)
    results[name] = flows
    stats_norm = bucket_stats(flows, "norm_fct")
    stats_sec  = bucket_stats(flows, "duration_sec")
    for sb, sn in zip(stats_norm, stats_sec):
        if sb["n"] == 0: continue
        print(f"{sb['bucket']:<12} {name:<15} {sb['n']:>6}  "
              f"{sb['p50']:>10.2f}  {sb['p99']:>10.2f}  {sb['p999']:>12.2f}  "
              f"{sn['p99']*1e6:>10.2f}")
    print()

# Summary across all flows
print("="*95)
print("OVERALL")
print(f"{'system':<15} {'flows':>6}  {'p50 norm':>10}  {'p99 norm':>10}  {'p99 FCT µs':>10}  {'p99.9 FCT µs':>13}")
for name, flows in results.items():
    norms = [f["norm_fct"] for f in flows]
    secs  = [f["duration_sec"] for f in flows]
    print(f"{name:<15} {len(flows):>6}  "
          f"{percentile(norms,50):>10.2f}  {percentile(norms,99):>10.2f}  "
          f"{percentile(secs,99)*1e6:>10.2f}  {percentile(secs,99.9)*1e6:>13.2f}")
