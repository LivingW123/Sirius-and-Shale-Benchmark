"""Phase 2: normalized metrics shared by Shale and Sirius.

Shale uses size-normalized FCT:

    nFCT = t / (F + P)

where t is the flow's completion time in timeslots, F is the flow length
in cells, and P is the one-way propagation delay in timeslots. nFCT = 1
is the contention-free lower bound (one cell per timeslot down a clean
pipe).  Shale reports the 99.9th percentile nFCT inside size buckets so
small and large flows can be compared on the same chart.

Sirius reports average goodput normalized by N * R (the system-wide
capacity).  We compute both.

Reference: Shale paper, Section 5 ("Methodology") and figures 9-11.
Slot-time constants taken from Shale Section 5:
    timeslot length     = 5.632 ns
    cell size           = 256 B total, 244 B payload (12 B header)
    propagation delay   = 0.5 us  =>  89 timeslots
    NIC bandwidth       = 400 Gb/s
    nodes               = 10,000 (default; we override per-run)
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

# ----- Shale slot-level constants -----
SHALE_TIMESLOT_NS = 5.632
SHALE_CELL_PAYLOAD_BYTES = 244
SHALE_PROP_DELAY_TIMESLOTS = 89

# Shale's 9 flow-size buckets (Figures 9, 10, 11 in the paper).
# Right-open intervals in bytes; the last bucket is open-ended.
SHALE_SIZE_BUCKETS = [
    (0,            4 * 1024,           "0-4kB"),
    (4 * 1024,     16 * 1024,          "4-16kB"),
    (16 * 1024,    64 * 1024,          "16-64kB"),
    (64 * 1024,    256 * 1024,         "64-256kB"),
    (256 * 1024,   1024 * 1024,        "256kB-1MB"),
    (1024 * 1024,  4 * 1024 * 1024,    "1-4MB"),
    (4 * 1024**2,  16 * 1024**2,       "4-16MB"),
    (16 * 1024**2, 64 * 1024**2,       "16-64MB"),
    (64 * 1024**2, math.inf,           "64MB+"),
]


# ---------------------------------------------------------------------
@dataclass
class FlowRecord:
    """One flow's outcome.  Sizes are in bytes; times in seconds."""
    arrival_time_s: float
    src: int
    dst: int
    size_bytes: int
    completion_time_s: float       # absolute wall-clock at completion


# ---------------------------------------------------------------------
def cells_for(size_bytes: int,
              cell_payload: int = SHALE_CELL_PAYLOAD_BYTES) -> int:
    """F: flow length in cells (ceiling division)."""
    return max(1, math.ceil(size_bytes / cell_payload))


def seconds_to_timeslots(t_s: float,
                         timeslot_ns: float = SHALE_TIMESLOT_NS) -> float:
    return t_s * 1e9 / timeslot_ns


def normalized_fct(flow: FlowRecord,
                   timeslot_ns: float = SHALE_TIMESLOT_NS,
                   prop_delay_ts: int = SHALE_PROP_DELAY_TIMESLOTS,
                   cell_payload: int = SHALE_CELL_PAYLOAD_BYTES
                   ) -> float:
    """Shale's t/(F+P).  Lower bound 1.0 (contention-free pipe)."""
    fct_s = flow.completion_time_s - flow.arrival_time_s
    if fct_s <= 0:
        raise ValueError(f"non-positive FCT for flow {flow}")
    t_ts = seconds_to_timeslots(fct_s, timeslot_ns)
    F = cells_for(flow.size_bytes, cell_payload)
    return t_ts / (F + prop_delay_ts)


# ---------------------------------------------------------------------
def bucket_index(size_bytes: int) -> int:
    for i, (lo, hi, _) in enumerate(SHALE_SIZE_BUCKETS):
        if lo <= size_bytes < hi:
            return i
    return len(SHALE_SIZE_BUCKETS) - 1


def percentile(xs: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile (p in [0,100])."""
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = (len(s) - 1) * (p / 100)
    lo = math.floor(k); hi = math.ceil(k)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


@dataclass
class BucketStats:
    label: str
    count: int
    p50_nfct: float
    p99_nfct: float
    p999_nfct: float
    mean_nfct: float
    max_nfct: float


def bucketed_nfct(flows: Iterable[FlowRecord], **kw) -> list[BucketStats]:
    """Return per-bucket nFCT stats matching Shale's Figures 9-11."""
    buckets: list[list[float]] = [[] for _ in SHALE_SIZE_BUCKETS]
    for f in flows:
        buckets[bucket_index(f.size_bytes)].append(normalized_fct(f, **kw))
    out = []
    for (_, _, label), vals in zip(SHALE_SIZE_BUCKETS, buckets):
        if vals:
            out.append(BucketStats(
                label=label,
                count=len(vals),
                p50_nfct=percentile(vals, 50),
                p99_nfct=percentile(vals, 99),
                p999_nfct=percentile(vals, 99.9),
                mean_nfct=sum(vals) / len(vals),
                max_nfct=max(vals),
            ))
        else:
            out.append(BucketStats(label, 0, *([float("nan")] * 5)))
    return out


# ---------------------------------------------------------------------
def normalized_goodput(flows: Sequence[FlowRecord],
                       n_nodes: int,
                       per_server_bw_bps: float,
                       window: str = "steady_state",
                       trim_frac: float = 0.10) -> float:
    """Sirius's average goodput / (N * R).  Returns a fraction in [0, 1].

    window:
      'steady_state' (default): drop the first and last `trim_frac` of
          flows (by arrival order) and measure delivered bits over the
          arrival-time span of the kept middle.  Matches how Sirius and
          Shale report "average goodput at steady state" - excluding
          warm-up (queue priming) and cool-down (final flushes that have
          no new arrivals competing for capacity).
      'arrival_span': use the arrival-time window of all flows.  Better
          than the naive end-to-end window, but still slightly
          underestimates capacity at the trailing edge.
      'end_to_end': from earliest arrival to latest completion.
          Pessimistic: the tail-off after the last arrival inflates the
          denominator without adding bits.
    """
    if not flows:
        return float("nan")
    fs = sorted(flows, key=lambda f: f.arrival_time_s)

    if window == "steady_state":
        n = len(fs)
        lo = int(n * trim_frac)
        hi = n - lo
        middle = fs[lo:hi]
        if len(middle) < 2:
            return float("nan")
        t_start = middle[0].arrival_time_s
        t_end = middle[-1].arrival_time_s
        bits = sum(f.size_bytes for f in middle) * 8.0
    elif window == "arrival_span":
        t_start = fs[0].arrival_time_s
        t_end = fs[-1].arrival_time_s
        bits = sum(f.size_bytes for f in fs) * 8.0
    elif window == "end_to_end":
        t_start = min(f.arrival_time_s for f in fs)
        t_end = max(f.completion_time_s for f in fs)
        bits = sum(f.size_bytes for f in fs) * 8.0
    else:
        raise ValueError(f"unknown window {window!r}")

    duration = t_end - t_start
    if duration <= 0:
        return float("nan")
    return bits / (n_nodes * per_server_bw_bps * duration)


# ---------------------------------------------------------------------
# Synthetic baseline for unit testing the pipeline without a simulator.
#
# An "ideal contention-free" sender finishes a flow in exactly
#     F * timeslot + P * timeslot
# wall-clock seconds.  Applied to every flow, this should produce
# nFCT = 1.0 in every bucket - the lower bound.  Anything a real
# simulator reports will sit at or above this baseline.

def ideal_completion_time_s(arrival_s: float,
                            size_bytes: int,
                            timeslot_ns: float = SHALE_TIMESLOT_NS,
                            prop_delay_ts: int = SHALE_PROP_DELAY_TIMESLOTS,
                            cell_payload: int = SHALE_CELL_PAYLOAD_BYTES
                            ) -> float:
    F = cells_for(size_bytes, cell_payload)
    duration_ns = (F + prop_delay_ts) * timeslot_ns
    return arrival_s + duration_ns * 1e-9


def synthetic_congestion_completion_time_s(arrival_s: float,
                                           size_bytes: int,
                                           rng,
                                           small_flow_stretch=(2.0, 50.0),
                                           large_flow_stretch=(1.0, 1.05),
                                           small_threshold_bytes: int = 64*1024,
                                           **kw) -> float:
    """Toy completion-time model that mimics the qualitative shape both
    papers report under egress congestion: small flows suffer large
    relative stretch (mice get queued behind elephants), large flows are
    barely affected (their own size dwarfs the propagation overhead).

    Strictly a placeholder so the bucketed-FCT chart has interesting
    shape before the real simulators are wired in.  NOT a model of any
    specific congestion mechanism.
    """
    F = cells_for(size_bytes, kw.get("cell_payload", SHALE_CELL_PAYLOAD_BYTES))
    P = kw.get("prop_delay_ts", SHALE_PROP_DELAY_TIMESLOTS)
    ideal_ts = F + P
    if size_bytes < small_threshold_bytes:
        lo, hi = small_flow_stretch
    else:
        lo, hi = large_flow_stretch
    stretch = rng.uniform(lo, hi)
    duration_ns = ideal_ts * stretch * kw.get("timeslot_ns",
                                              SHALE_TIMESLOT_NS)
    return arrival_s + duration_ns * 1e-9
