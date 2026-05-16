"""Plot flow-size CDF and total-bytes CDF for the two workloads,
overlaid with the published Greenberg VL2 Fig 2 reference curves.

  - Flow-size CDF:   fraction of flows with size <= x
  - Total-bytes CDF: fraction of bytes carried by flows of size <= x

The published reference points (black dashed) come from digitizing the
lower panel of VL2 Fig 2, pinned by the figure caption:
    "99% of flows are smaller than 100 MB. However, more than 90% of
     bytes are in flows between 100 MB and 1 GB."

If our blue curve (generated samples) tracks the black dashed curve, the
generator is faithful to Greenberg.
"""

import csv
import math
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__
                else __file__.rsplit("/", 1)[0])
from vl2_cdf import VL2_FLOW_SIZE_CDF, VL2_TOTAL_BYTES_CDF


TRACES = [
    ("traces/vl2_load0.5_seed1.csv",    "VL2 empirical (our sampler)",  "tab:blue"),
    ("traces/pareto_load0.5_seed1.csv", "Pareto a=1.05 (Sirius)",       "tab:orange"),
]


def load_sizes(path):
    sizes = []
    with open(path) as f:
        r = csv.reader(f); next(r)
        for row in r:
            sizes.append(int(row[3]))
    return np.array(sorted(sizes))


def published_curve_points(table):
    xs = np.array([p[0] for p in table])
    ys = np.array([p[1] for p in table])
    return xs, ys


fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# --- Flow-size CDF -----------------------------------------------------
ax = axes[0]
for path, label, color in TRACES:
    s = load_sizes(path)
    cdf = np.arange(1, len(s) + 1) / len(s)
    ax.plot(s, cdf, label=label, color=color, lw=2)

xs, ys = published_curve_points(VL2_FLOW_SIZE_CDF)
ax.plot(xs, ys, "k--", lw=1.8, marker="x", ms=8,
        label="VL2 Fig 2 (Greenberg, digitized)")
# Caption anchor marker
ax.scatter([1e8], [0.99], s=120, facecolors="none", edgecolors="red",
           lw=2, zorder=5)
ax.annotate('caption: 99% < 100 MB', xy=(1e8, 0.99),
            xytext=(2e4, 0.45),
            arrowprops=dict(arrowstyle='->', color='red', lw=1),
            color='red', fontsize=9)

ax.set_xscale("log")
ax.set_xlim(1, 2e9)
ax.set_ylim(-0.02, 1.05)
ax.set_xlabel("Flow size (bytes)")
ax.set_ylabel("CDF of flows")
ax.set_title("Flow-size CDF\n(vs. VL2 Fig 2, lower panel red curve)")
ax.grid(True, which="both", ls=":", alpha=0.5)
ax.legend(loc="lower right", fontsize=9)

# --- Total-bytes CDF ---------------------------------------------------
ax = axes[1]
for path, label, color in TRACES:
    s = load_sizes(path)
    cum_bytes = np.cumsum(s.astype(np.float64))
    byte_cdf = cum_bytes / cum_bytes[-1]
    ax.plot(s, byte_cdf, label=label, color=color, lw=2)

xs, ys = published_curve_points(VL2_TOTAL_BYTES_CDF)
ax.plot(xs, ys, "k--", lw=1.8, marker="x", ms=8,
        label="VL2 Fig 2 (Greenberg, digitized)")
ax.axvspan(1e8, 1e9, color="red", alpha=0.08)
ax.annotate('caption: >90% of bytes\nlive in [100MB, 1GB]',
            xy=(3e8, 0.05), color='red', fontsize=9, ha='center')

ax.set_xscale("log")
ax.set_xlim(1, 2e9)
ax.set_ylim(-0.02, 1.05)
ax.set_xlabel("Flow size (bytes)")
ax.set_ylabel("CDF of total bytes")
ax.set_title("Total-bytes CDF\n(vs. VL2 Fig 2, lower panel green curve)")
ax.grid(True, which="both", ls=":", alpha=0.5)
ax.legend(loc="upper left", fontsize=9)

plt.tight_layout()
out = "traces/distribution_shapes.png"
plt.savefig(out, dpi=140)
plt.savefig("traces/distribution_shapes.pdf")
print(f"wrote {out} and traces/distribution_shapes.pdf")
