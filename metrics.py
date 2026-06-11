"""
Phase 2: normalized metrics.

Three deliverables, all simulator-agnostic:

1. Size-normalized FCT  --  t / (F + P)
   The headline metric (Shale Section 5). It divides each flow's measured
   completion time `t` by its *ideal* completion time `F + P`, so a
   perfectly-served flow scores ~1.0 regardless of size and a 4 KB flow
   can sit on the same axis as a 1 GB flow.
       t = measured FCT, in timeslots
       F = flow length in cells = ceil(size_bytes / cell_size_bytes)
       P = propagation delay, in timeslots
   F + P is the floor: serialize the flow (F slots, one cell/slot at line
   rate) plus get the last cell across the fabric (P). The ratio is >= 1.

2. Bucketed p99.9 normalized FCT
   Flows are grouped into Shale's log-4 size buckets (0-4 KB, 4-16 KB,
   ..., 64 MB+) and the 99.9th-percentile normalized FCT is reported per
   bucket. The tail is the point: scheduling systems are judged on
   worst-case small-flow latency.

3. N*R-normalized average goodput  (Sirius Section 7)
   Aggregate useful payload bytes delivered, divided by fabric capacity
   N * R. A number in [0, 1] read as "fraction of line rate sustained,"
   independent of fabric size.

Units discipline
----------------
`t`, `F`, and `P` MUST all be in timeslots before the ratio is taken.
The flow trace stores arrival/completion in nanoseconds (htsim's unit);
`fct_slots_from_ns` converts using the simulator's slot length. Cell
size, slot length, and propagation are PER-SIMULATOR constants and are
always passed in -- never hardcoded -- because Shale and Sirius differ
(Shale: 512 B cells, ~435 ns slot; Sirius: see Section 7).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------
# Result schema: a flow trace plus the simulator's completion time per flow.
# --------------------------------------------------------------------------
RESULT_DTYPE = np.dtype([
    ("arrival_time_ns",    np.int64),
    ("src",                np.int32),
    ("dst",                np.int32),
    ("size_bytes",         np.int64),
    ("completion_time_ns", np.int64),
])


# --------------------------------------------------------------------------
# Shale's log-4 size buckets. Edges are upper-exclusive bounds in BYTES.
# A flow of size s lands in bucket i where edges[i-1] <= s < edges[i].
# Convention: KB = 1000, MB = 1000 * 1000 (decimal, matching VL2/Sirius
# reporting and the byte values in vl2_fscdf.csv). The final bucket is
# open-ended (64 MB and up).
# --------------------------------------------------------------------------
_KB = 1000
_MB = 1000 * 1000

SIZE_BUCKET_EDGES: Tuple[int, ...] = (
    4 * _KB, 16 * _KB, 64 * _KB,
    256 * _KB, 1 * _MB, 4 * _MB,
    16 * _MB, 64 * _MB,
)

SIZE_BUCKET_LABELS: Tuple[str, ...] = (
    "0-4 KB", "4-16 KB", "16-64 KB",
    "64-256 KB", "256 KB-1 MB", "1-4 MB",
    "4-16 MB", "16-64 MB", "64 MB+",
)


def flow_length_cells(size_bytes, cell_size_bytes: int):
    """
    F: flow length in cells = ceil(size_bytes / cell_size_bytes).

    Accepts a scalar or a numpy array. A zero-byte flow still occupies one
    cell (you cannot transmit nothing), so F is floored at 1.
    """
    if cell_size_bytes <= 0:
        raise ValueError("cell_size_bytes must be positive")
    size = np.asarray(size_bytes, dtype=np.int64)
    cells = -(-size // cell_size_bytes)  # ceil division for non-negative ints
    cells = np.maximum(cells, 1)
    return cells if cells.ndim else cells.item()


def fct_slots_from_ns(arrival_ns, completion_ns, slot_ns: float):
    """
    Convert measured FCT from nanoseconds to (fractional) timeslots.

        t_slots = (completion_ns - arrival_ns) / slot_ns

    Kept fractional on purpose: rounding here would distort the ratio for
    short flows where F is small. The Phase 4 adapters decide whether their
    simulator reports completion already quantized to slot boundaries.
    """
    if slot_ns <= 0:
        raise ValueError("slot_ns must be positive")
    arrival = np.asarray(arrival_ns, dtype=np.float64)
    completion = np.asarray(completion_ns, dtype=np.float64)
    t = (completion - arrival) / slot_ns
    if np.any(t < 0):
        raise ValueError("found completion_time earlier than arrival_time")
    return t


def normalized_fct(fct_slots, size_bytes, cell_size_bytes: int,
                   prop_slots: float):
    """
    Size-normalized FCT: t / (F + P).

        fct_slots   : t, measured completion time in timeslots
        size_bytes  : flow size (-> F via cell_size_bytes)
        prop_slots  : P, propagation delay in timeslots

    Returns a value >= 1 for any physically realizable result (a flow
    cannot finish faster than its serialization + propagation floor). A
    result below 1 signals a unit mismatch or a bad cell/prop constant.
    """
    if prop_slots < 0:
        raise ValueError("prop_slots must be non-negative")
    F = flow_length_cells(size_bytes, cell_size_bytes)
    t = np.asarray(fct_slots, dtype=np.float64)
    denom = np.asarray(F, dtype=np.float64) + float(prop_slots)
    return t / denom


def bucketize(size_bytes, edges: Sequence[int] = SIZE_BUCKET_EDGES):
    """
    Map flow sizes to bucket indices in [0, len(edges)].

    Index i means edges[i-1] <= size < edges[i] (with edges[-1] = -inf and
    edges[len] = +inf), i.e. np.digitize with the default right-open bins.
    The largest index is the open-ended top bucket.
    """
    size = np.asarray(size_bytes, dtype=np.int64)
    return np.digitize(size, np.asarray(edges, dtype=np.int64), right=False)


def percentile_nearest_rank(values: np.ndarray, q: float) -> float:
    """
    q-th percentile by the nearest-rank method (q in [0, 100]).

    Nearest-rank (rather than linear interpolation) is used throughout so
    tail estimates are comparable across simulators and so a p99.9 with few
    samples degrades predictably to "the worst observed value" rather than
    extrapolating between two points. rank = ceil(q/100 * n), 1-indexed.
    """
    v = np.sort(np.asarray(values, dtype=np.float64))
    n = v.size
    if n == 0:
        return float("nan")
    # Round the product before ceil: in float, (99.9/100)*1000 evaluates to
    # 999.0000000000001, which would wrongly ceil to 1000 and inflate the
    # tail estimate. Rounding to 9 places removes the representation error
    # while leaving genuine fractional ranks (which must round up) intact.
    rank = int(np.ceil(round((q / 100.0) * n, 9)))
    rank = min(max(rank, 1), n)
    return float(v[rank - 1])


@dataclass
class BucketStat:
    label: str
    count: int
    p999_nfct: float
    p99_nfct: float
    median_nfct: float
    mean_nfct: float


def bucketed_normalized_fct(result: np.ndarray,
                            cell_size_bytes: int,
                            prop_slots: float,
                            slot_ns: float,
                            edges: Sequence[int] = SIZE_BUCKET_EDGES,
                            labels: Sequence[str] = SIZE_BUCKET_LABELS,
                            ) -> List[BucketStat]:
    """
    Full per-bucket normalized-FCT report from a RESULT_DTYPE array.

    Returns one BucketStat per bucket (including empty ones, so the chart
    has a stable x-axis). p999 is the headline number; p99 / median / mean
    are carried for context and sanity-checking.
    """
    t_slots = fct_slots_from_ns(result["arrival_time_ns"],
                                result["completion_time_ns"], slot_ns)
    nfct = normalized_fct(t_slots, result["size_bytes"],
                          cell_size_bytes, prop_slots)
    idx = bucketize(result["size_bytes"], edges)

    stats: List[BucketStat] = []
    for b in range(len(edges) + 1):
        mask = (idx == b)
        vals = nfct[mask]
        label = labels[b] if b < len(labels) else f"bucket_{b}"
        if vals.size == 0:
            stats.append(BucketStat(label, 0, float("nan"), float("nan"),
                                    float("nan"), float("nan")))
            continue
        stats.append(BucketStat(
            label=label,
            count=int(vals.size),
            p999_nfct=percentile_nearest_rank(vals, 99.9),
            p99_nfct=percentile_nearest_rank(vals, 99.0),
            median_nfct=percentile_nearest_rank(vals, 50.0),
            mean_nfct=float(np.mean(vals)),
        ))
    return stats


def normalized_goodput(total_bytes: int,
                       duration_ns: float,
                       n_nodes: int,
                       per_server_bw_bps: float) -> float:
    """
    Average goodput normalized by fabric capacity N * R (Sirius Section 7).

        goodput_fraction = (total_bytes * 8) / (duration_s * N * R)

    `total_bytes` is delivered application payload (NOT including cell
    padding); reporting payload matches Sirius's goodput definition. The
    cell-padding overhead, if material, is reported separately by the
    caller. Result is in [0, 1] = fraction of aggregate line rate.
    """
    if duration_ns <= 0 or n_nodes <= 0 or per_server_bw_bps <= 0:
        raise ValueError("duration, n_nodes, and bandwidth must be positive")
    duration_s = duration_ns * 1e-9
    capacity_bps = n_nodes * per_server_bw_bps
    return (total_bytes * 8.0) / (duration_s * capacity_bps)


def padding_overhead(result: np.ndarray, cell_size_bytes: int) -> float:
    """
    Fraction of on-wire bytes that are cell padding: (wire - payload)/wire,
    where wire = sum(F_i * cell_size). Lets the caller report goodput vs.
    raw throughput honestly when the last cell of each flow is partial.
    """
    F = flow_length_cells(result["size_bytes"], cell_size_bytes)
    payload = float(np.sum(result["size_bytes"], dtype=np.float64))
    wire = float(np.sum(np.asarray(F, dtype=np.float64) * cell_size_bytes))
    if wire <= 0:
        return 0.0
    return (wire - payload) / wire


@dataclass
class MetricsReport:
    n_flows: int
    cell_size_bytes: int
    prop_slots: float
    slot_ns: float
    n_nodes: int
    per_server_bw_bps: float
    buckets: List[BucketStat] = field(default_factory=list)
    goodput_fraction: float = float("nan")
    padding_overhead: float = float("nan")

    def render(self) -> str:
        lines = []
        lines.append(f"flows              = {self.n_flows:,}")
        lines.append(f"cell_size_bytes    = {self.cell_size_bytes}")
        lines.append(f"prop_slots (P)     = {self.prop_slots}")
        lines.append(f"slot_ns            = {self.slot_ns}")
        lines.append(f"N                  = {self.n_nodes}")
        lines.append(f"per-server R       = {self.per_server_bw_bps/1e9:g} Gbps")
        lines.append(f"goodput / (N*R)    = {self.goodput_fraction:.4f}")
        lines.append(f"cell padding       = {self.padding_overhead*100:.2f}%")
        lines.append("")
        lines.append(f"{'bucket':>14}  {'count':>9}  {'p99.9':>9}  "
                     f"{'p99':>8}  {'median':>8}  {'mean':>8}")
        for b in self.buckets:
            if b.count == 0:
                lines.append(f"{b.label:>14}  {0:>9}  {'--':>9}  "
                             f"{'--':>8}  {'--':>8}  {'--':>8}")
            else:
                lines.append(f"{b.label:>14}  {b.count:>9,}  "
                             f"{b.p999_nfct:>9.3f}  {b.p99_nfct:>8.3f}  "
                             f"{b.median_nfct:>8.3f}  {b.mean_nfct:>8.3f}")
        return "\n".join(lines)


def compute_report(result: np.ndarray,
                   cell_size_bytes: int,
                   prop_slots: float,
                   slot_ns: float,
                   n_nodes: int,
                   per_server_bw_bps: float,
                   edges: Sequence[int] = SIZE_BUCKET_EDGES,
                   labels: Sequence[str] = SIZE_BUCKET_LABELS,
                   ) -> MetricsReport:
    """One-call Phase 2 report: buckets 1+2, goodput 3, padding context."""
    buckets = bucketed_normalized_fct(result, cell_size_bytes, prop_slots,
                                      slot_ns, edges, labels)
    duration_ns = float(np.max(result["completion_time_ns"])
                        - np.min(result["arrival_time_ns"]))
    total_bytes = int(np.sum(result["size_bytes"], dtype=np.int64))
    gp = normalized_goodput(total_bytes, duration_ns, n_nodes,
                            per_server_bw_bps)
    pad = padding_overhead(result, cell_size_bytes)
    return MetricsReport(
        n_flows=int(result.size),
        cell_size_bytes=cell_size_bytes,
        prop_slots=prop_slots,
        slot_ns=slot_ns,
        n_nodes=n_nodes,
        per_server_bw_bps=per_server_bw_bps,
        buckets=buckets,
        goodput_fraction=gp,
        padding_overhead=pad,
    )


def _main() -> int:
    p = argparse.ArgumentParser(
        description="Compute Phase 2 normalized metrics from a result trace.")
    p.add_argument("--result", required=True,
                   help="path to a .npy RESULT_DTYPE array (trace + completion)")
    p.add_argument("--cell-size-bytes", type=int, required=True,
                   help="simulator cell size, e.g. 512 (Shale)")
    p.add_argument("--slot-ns", type=float, required=True,
                   help="simulator slot length in ns, e.g. 435 (Shale)")
    p.add_argument("--prop-slots", type=float, required=True,
                   help="propagation delay P in timeslots")
    p.add_argument("--n-nodes", type=int, required=True)
    p.add_argument("--per-server-bw-gbps", type=float, default=50.0)
    args = p.parse_args()

    result = np.load(args.result)
    if result.dtype != RESULT_DTYPE:
        # Accept any structured array carrying the required fields.
        required = {"arrival_time_ns", "size_bytes", "completion_time_ns"}
        if not required.issubset(set(result.dtype.names or ())):
            print(f"error: result array missing fields {required}",
                  file=sys.stderr)
            return 2

    report = compute_report(
        result,
        cell_size_bytes=args.cell_size_bytes,
        prop_slots=args.prop_slots,
        slot_ns=args.slot_ns,
        n_nodes=args.n_nodes,
        per_server_bw_bps=args.per_server_bw_gbps * 1e9,
    )
    print(report.render())
    return 0


if __name__ == "__main__":
    sys.exit(_main())
