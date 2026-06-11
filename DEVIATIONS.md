# Deviations from the original papers (Phases 4-5)

Every departure from Shale (SIGCOMM '24) and Sirius (SIGCOMM '20) as
published, and why the relative ordering between systems should survive it.
Absolute numbers from this benchmark are NOT directly comparable to either
paper's figures.

## Scale and run length (dev profile)

N = 256 nodes (not Shale's 10,000 / Sirius's 3,072) and 5,000 flows per
point, with run windows of 450k Shale timeslots (~3.7 ms) and 1.5M Sirius
slots (150 ms) instead of 50M timeslots. Consequences: the biggest VL2
flows (up to 1 GB) cannot finish and are censored (recorded per-run in
runs.csv and gated in sanity_checks.py; buckets with >0.1% censoring are
flagged and drawn hollow in the figures). Tail estimates at p99.9 from
5k flows are indicative only. The full profile (3,072 nodes, 2M flows,
50M slots, emitted job scripts) removes this class of deviation.

Because the two simulators' windows differ in wall-clock terms (3.7 ms vs
150 ms), per-run censoring differs across systems on the empirical
workload; cross-system comparisons are reliable only for buckets where
both systems' censoring is below the 0.1% gate.

## Line rate normalization

Both systems are normalized to 50 Gbps/server (Sirius's figure) so that
the load definition L from Phase 3 means the same offered fraction for
both. Shale's paper uses 400 Gbps NICs; we keep its 52 B cell and set the
slot to 8.32 ns (52 B x 8 / 50 Gbps). This is a uniform rescaling of
Shale's clock: queue dynamics in slot units are unchanged; only the ns
label on a slot differs.

## Sirius model (the largest deviation)

Sirius's simulator is not public, so it is re-modeled on the Opera htsim
fork's event engine (sim/opera-sim/src/sirius/):

- Flat server-level rotor: every slot, server i connects to one peer via
  the cyclic shift schedule, full cycle = N-1 slots. The real Sirius
  fabric tunes lasers/AWGRs at RACK granularity (128 racks x 24 servers),
  so its cycle is ~127 with 24-way uplink parallelism per rack. The flat
  model therefore PESSIMIZES Sirius's per-pair service interval; this is
  structural, applies at every load, and grows with N. Treat Sirius's
  normalized-FCT curves as an upper bound. (Observed short-flow p99 of
  ~3 ms at dev scale still lands in Sirius Fig. 9a's millisecond range.)
- Direct single-hop only (no detours), per-destination VOQ depth 4
  (Sec. 7), infinite host backlog behind the VOQ, no transport layer, no
  drops, no reconfiguration guard band within the 100 ns slot.
- Cell = 625 B (= 50 Gbps x 100 ns); the paper's framing overhead inside
  the slot is ignored, slightly flattering Sirius's goodput.

## Shale build

Shale's published simulator is used as-is for all simulation logic. To
build without root in the sandbox, boost/tbb were replaced by two shim
headers (src/po_shim.hpp for CLI parsing/tee-logging/lexical_cast,
include/boost/circular_buffer.hpp for a deque-backed ring buffer with
boost overwrite semantics) and util.cpp's boost::accumulators mean by
std::accumulate. None of these touch packet/queue/schedule logic.
Config used: -H -P -S (hop-by-hop CC + prioritization + spray-shortest);
the paper evaluates several transports -- receiver-driven (-N) is wired
into the harness but not exercised in dev runs.

## Common parameters

Propagation delay 500 ns everywhere (P = 61 Shale slots / 5 Sirius
slots); both papers vary this. Uniform random src/dst pairs (self-flows
excluded by the generator). Same converted trace file feeds every system
at a given (workload, load, seed) -- randomness is in the trace only.

## Metrics

p99.9 via nearest-rank on completed flows only (censoring noted above);
normalized FCT t/(F+P) uses each system's own cell size for F and its own
slot for P, per Phase 2's units discipline. Goodput normalization uses
N x 50 Gbps for both.
