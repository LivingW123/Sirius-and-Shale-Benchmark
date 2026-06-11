"""
Validation for Phase 2 metrics (metrics.py).

No simulator is needed: we synthesize result traces with known-good
completion times so the expected metric value is exact, then assert the
module reproduces it. Covers all three deliverables plus the helpers.

Run:  python validate_metrics.py
Exits non-zero if any check fails.
"""

from __future__ import annotations

import sys

import numpy as np

import metrics as M


# Shale-like constants for the synthetic fabric.
CELL = 512          # bytes per cell
SLOT_NS = 435.0     # ns per timeslot
PROP = 6.0          # propagation delay, timeslots
N_NODES = 256
R_BPS = 50e9        # 50 Gbps per server


def _synth_result(sizes: np.ndarray, fct_slots: np.ndarray,
                  arrival_ns: np.ndarray) -> np.ndarray:
    """Build a RESULT_DTYPE array from sizes + a target FCT (in slots)."""
    n = sizes.size
    r = np.empty(n, dtype=M.RESULT_DTYPE)
    r["arrival_time_ns"] = arrival_ns.astype(np.int64)
    r["src"] = 0
    r["dst"] = 1
    r["size_bytes"] = sizes.astype(np.int64)
    r["completion_time_ns"] = (arrival_ns + fct_slots * SLOT_NS).astype(np.int64)
    return r


def check(name: str, ok: bool, detail: str = "") -> bool:
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}" + (f"  --  {detail}" if detail else ""))
    return ok


def main() -> int:
    rng = np.random.default_rng(0)
    all_ok = True

    # ----------------------------------------------------------------
    # 1. flow_length_cells: ceil division, floored at 1.
    # ----------------------------------------------------------------
    print("flow_length_cells")
    F = M.flow_length_cells(np.array([0, 1, CELL, CELL + 1, 10 * CELL]), CELL)
    all_ok &= check("ceil + floor-at-1", list(F) == [1, 1, 1, 2, 10],
                    detail=str(list(F)))

    # ----------------------------------------------------------------
    # 2. nearest-rank percentile on a known array.
    #    values 1..1000: p99.9 rank = ceil(0.999*1000)=999 -> 999.0
    #    p50 rank = ceil(0.5*1000)=500 -> 500.0
    # ----------------------------------------------------------------
    print("percentile_nearest_rank")
    v = np.arange(1, 1001, dtype=float)
    all_ok &= check("p99.9 == 999", M.percentile_nearest_rank(v, 99.9) == 999.0)
    all_ok &= check("p50 == 500", M.percentile_nearest_rank(v, 50.0) == 500.0)
    all_ok &= check("p100 == 1000", M.percentile_nearest_rank(v, 100.0) == 1000.0)

    # ----------------------------------------------------------------
    # 3. bucketize: edge value lands in the upper (right) bucket.
    #    4000 B -> index 1 ("4-16 KB"); 3999 B -> index 0 ("0-4 KB").
    #    2 GB -> top open bucket index 8.
    # ----------------------------------------------------------------
    print("bucketize")
    idx = M.bucketize(np.array([0, 3999, 4000, 64_000_000, 2_000_000_000]))
    all_ok &= check("edge -> upper bucket; top open-ended",
                    list(idx) == [0, 0, 1, 8, 8], detail=str(list(idx)))

    # ----------------------------------------------------------------
    # 4. Ideal completion -> normalized FCT == 1.0 for every flow,
    #    across seven orders of magnitude in size.
    # ----------------------------------------------------------------
    print("normalized_fct: ideal completion")
    sizes = rng.integers(64, 1_000_000_000, size=50_000, dtype=np.int64)
    Fi = M.flow_length_cells(sizes, CELL)
    ideal_slots = Fi + PROP                      # t == F + P
    arr = np.cumsum(rng.integers(1, 1000, size=sizes.size)).astype(np.int64)
    res = _synth_result(sizes, ideal_slots, arr)
    nfct = M.normalized_fct(
        M.fct_slots_from_ns(res["arrival_time_ns"],
                            res["completion_time_ns"], SLOT_NS),
        res["size_bytes"], CELL, PROP)
    # slot rounding to int ns introduces <1 ns error; allow tiny tolerance.
    all_ok &= check("all normalized FCT ~= 1.0",
                    bool(np.all(np.abs(nfct - 1.0) < 1e-3)),
                    detail=f"min={nfct.min():.6f} max={nfct.max():.6f}")

    # ----------------------------------------------------------------
    # 5. Constant inflation factor k -> every bucket p99.9 == k.
    # ----------------------------------------------------------------
    print("bucketed_normalized_fct: constant inflation")
    k = 3.5
    res_k = _synth_result(sizes, k * (Fi + PROP), arr)
    stats = M.bucketed_normalized_fct(res_k, CELL, PROP, SLOT_NS)
    populated = [s for s in stats if s.count > 0]
    worst = max(abs(s.p999_nfct - k) for s in populated)
    all_ok &= check(f"all populated buckets p99.9 ~= {k}",
                    worst < 5e-3,
                    detail=f"{len(populated)} buckets, max dev {worst:.4f}")

    # ----------------------------------------------------------------
    # 6. Tail isolation: inject a known worst case into ONE bucket and
    #    confirm p99.9 stays clean (1 outlier in 2000 = 0.05% < 0.1%)
    #    while p100 catches it.
    # ----------------------------------------------------------------
    print("bucketed_normalized_fct: tail isolation")
    small = np.full(2000, 1000, dtype=np.int64)        # 1 KB -> bucket 0
    Fs = M.flow_length_cells(small, CELL)
    fct = 1.0 * (Fs + PROP)
    fct = fct.astype(float)
    fct[0] = 10.0 * (Fs[0] + PROP)                      # one outlier
    arr_s = np.arange(2000, dtype=np.int64) * 1000
    res_s = _synth_result(small, fct, arr_s)
    st = M.bucketed_normalized_fct(res_s, CELL, PROP, SLOT_NS)[0]
    all_ok &= check("p99.9 clean (outlier below 0.1% tail)",
                    abs(st.p999_nfct - 1.0) < 1e-3,
                    detail=f"p99.9={st.p999_nfct:.3f}")
    p100 = M.percentile_nearest_rank(
        M.normalized_fct(M.fct_slots_from_ns(res_s["arrival_time_ns"],
                                             res_s["completion_time_ns"], SLOT_NS),
                         res_s["size_bytes"], CELL, PROP), 100.0)
    all_ok &= check("p100 catches outlier ~= 10",
                    abs(p100 - 10.0) < 1e-2, detail=f"p100={p100:.3f}")

    # ----------------------------------------------------------------
    # 7. normalized_goodput: hand-computed fraction.
    #    Put exactly half of N*R worth of bytes through in the window.
    # ----------------------------------------------------------------
    print("normalized_goodput")
    duration_ns = 1e9                       # 1 second
    capacity_bps = N_NODES * R_BPS
    half_bytes = int(0.5 * capacity_bps * (duration_ns * 1e-9) / 8.0)
    gp = M.normalized_goodput(half_bytes, duration_ns, N_NODES, R_BPS)
    all_ok &= check("0.5 of line rate -> 0.5", abs(gp - 0.5) < 1e-9,
                    detail=f"{gp:.6f}")

    # ----------------------------------------------------------------
    # 8. padding_overhead: a single 1-byte flow wastes (CELL-1)/CELL.
    # ----------------------------------------------------------------
    print("padding_overhead")
    one = _synth_result(np.array([1]), np.array([PROP + 1.0]), np.array([0]))
    pad = M.padding_overhead(one, CELL)
    all_ok &= check("1 B in 512 B cell", abs(pad - (CELL - 1) / CELL) < 1e-9,
                    detail=f"{pad:.6f}")

    # ----------------------------------------------------------------
    # 9. End-to-end report renders without error on a mixed trace.
    # ----------------------------------------------------------------
    print("compute_report end-to-end")
    rep = M.compute_report(res_k, CELL, PROP, SLOT_NS, N_NODES, R_BPS)
    ok_report = (rep.n_flows == sizes.size
                 and 0.0 <= rep.padding_overhead < 1.0
                 and len(rep.buckets) == len(M.SIZE_BUCKET_LABELS))
    all_ok &= check("report well-formed", ok_report)

    print()
    print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
