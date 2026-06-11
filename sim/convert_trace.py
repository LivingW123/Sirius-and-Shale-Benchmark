"""
Phase 4 Step: trace converter.

Converts the Phase-1 .npy flow traces (TRACE_DTYPE: arrival_time_ns, src,
dst, size_bytes) into the CSV format consumed by BOTH simulators:

    flow_id,src,dst,size_bytes,start_time_sec

- Shale's `sim` reads exactly this (main.cpp: id, src, dst, length, start
  seconds; comma- or whitespace-separated).
- Our Sirius htsim module (`htsim_sirius`) reads the same format.

The trace stays the single source of randomness: the same converted file is
fed to every system at a given (workload, load, seed) point.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def convert(npy_path: str | Path, out_path: str | Path,
            n_nodes: int | None = None) -> int:
    trace = np.load(npy_path)
    if n_nodes is not None:
        bad = (trace["src"] >= n_nodes) | (trace["dst"] >= n_nodes)
        if bad.any():
            raise ValueError(
                f"{int(bad.sum())} flows reference nodes >= {n_nodes}; "
                f"regenerate the trace with --n-nodes {n_nodes}")
    order = np.argsort(trace["arrival_time_ns"], kind="stable")
    trace = trace[order]
    with open(out_path, "w") as f:
        for i, row in enumerate(trace):
            f.write(f'{i},{row["src"]},{row["dst"]},{row["size_bytes"]},'
                    f'{row["arrival_time_ns"] / 1e9:.9f}\n')
    return len(trace)


def _main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npy", help="input .npy trace")
    p.add_argument("csv", help="output .csv for the simulators")
    p.add_argument("--n-nodes", type=int, default=None,
                   help="validate node ids against this N")
    a = p.parse_args()
    n = convert(a.npy, a.csv, a.n_nodes)
    print(f"wrote {n} flows -> {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
