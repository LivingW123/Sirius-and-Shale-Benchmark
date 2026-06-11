# Workload provenance and validation notes

This document records how the canonical VL2 workload is constructed, what
choices were made, and what the validation numbers were at the time of
freezing. Phase 1 of the benchmark plan; updated as the workloads evolve.

**Status: Phases 1 & 2 complete.** Phase 1 (CDF extraction, empirical +
Pareto workloads, flow generator) and Phase 2 (size-normalized FCT,
bucketed p99.9, N·R goodput in `metrics.py`) are frozen and validated.
Next: Phase 3 — load sweep.

## Option A — empirical CDF (frozen)

### Source
- `vl2_fscdf.csv` — 17-point empirical CDF read off Greenberg et al.,
  "VL2: A Scalable and Flexible Data Center Network," SIGCOMM 2009,
  **Figure 2 (flow-size CDF, left curve)**. Sizes in bytes, CDF in
  [0, 1]. Range 100 B – 1 GB.
- The bytes-weighted CDF (Figure 2, right curve) is not stored as a
  separate table; it is reproduced as a side-effect of sampling
  (see validation).

### Sampler
- File: `workload_empirical.py`
- Method: inverse-transform sampling with **log-linear interpolation in
  size, linear in CDF** between table knots. This matters because the
  table spans seven orders of magnitude; pure linear interpolation in
  size would bias every sample toward the upper end of its bin.
- Per-sample formula, given `u ~ U(0,1)` and the bin `[s_i, s_{i+1}]`
  with CDF endpoints `F_i, F_{i+1}`:
  `size = s_i * (s_{i+1}/s_i) ^ ((u - F_i) / (F_{i+1} - F_i))`
- Output is rounded to integer bytes and clamped to `[100, 1e9]`.

### Spec consumed by Phase 1 Step 3
- `workload_empirical.yaml`. Fields `seed` and `n_flows` are left null;
  the sweep harness fills them per-run.

### Validation (seed=0, n=1,000,000)
- KS distance vs input table at the 17 knots: **0.0008** (target <0.01).
- Analytic median (log-linear interp at CDF=0.5): 970.3 B.
- Sampled stats:

| stat   | value        |
| ------ | ------------ |
| min    | 100 B        |
| median | 970 B        |
| mean   | 4.50 MB      |
| p90    | 403 KB       |
| p99    | 102 MB       |
| p99.9  | 753 MB       |
| max    | 1.00 GB      |

- Plot: `figures/vl2_validation.png` overlays the sampler's empirical
  CDF on the input table (they overlap visually) and shows the
  bytes-weighted CDF concentrating above ~10 MB and rising sharply
  between 100 MB and 1 GB — matching the qualitative shape of VL2
  Figure 2's right curve.

### Known deviations / open items
- The CDF table was reconstructed by visually reading off Figure 2;
  point coordinates are accurate to roughly ±2% in CDF and ±0.1 dex in
  size. No published machine-readable VL2 trace exists. This is the
  largest source of error in absolute FCT numbers but should not
  affect relative ordering between simulators.
- Bytes-weighted CDF has not been numerically compared against the
  right curve of Figure 2, only visually. If Phase 5 sanity checks
  show throughput off from the papers, add a few more points in the
  10 MB – 1 GB tail.

## Option B — Pareto approximation (frozen)

### Source
- Pareto Type I distribution, **shape α = 1.05, target mean 100 KB**.
  This is Sirius's reference workload (Section 7 of the Sirius paper,
  citing refs [2, 3] for the parameters — Benson/Akella DC traffic
  measurements). No table; the distribution is fully specified by
  α and the mean.

### Derivation of x_min
- Pareto Type I: `f(x) = α·x_min^α / x^(α+1)` for `x ≥ x_min`, with
  analytic mean `E[X] = α·x_min/(α−1)` when `α > 1`.
- Solving for x_min given mean: `x_min = mean · (α − 1) / α`.
- With α = 1.05 and mean = 100,000: **`x_min ≈ 4761.90 B`**.

### Sampler
- File: `workload_pareto.py`
- Method: inverse-transform sampling from the analytic Pareto CDF.
  Per-sample formula: `size = x_min · (1 − u)^(−1/α)` for `u ~ U(0,1)`.
- **Upper clamp at 1 GB.** Pareto α = 1.05 has infinite variance and an
  unbounded upper tail; without a clamp, samples can be arbitrarily
  large. The 1 GB cap matches Option A's upper bound and the largest
  flow sizes seen in real DC traces. Analytic clip probability:
  `(x_min / 1 GB)^α ≈ 2.58 × 10⁻⁶` (~2.6 per million samples).

### Spec consumed by Phase 1 Step 3
- `workload_pareto.yaml`. Same interface as `workload_empirical.yaml`
  so the Step 3 generator switches workloads via YAML swap.

### Validation (seed=0, n=1,000,000)
- KS distance vs analytic Pareto CDF on a 60-point log-spaced grid:
  **0.0008** (target <0.01).
- Analytic median (at CDF=0.5): 9,215 B; sampled median: 9,211 B —
  matches.
- Sampled mean: 47,438 B. **The 100 KB "mean" is the unbounded analytic
  mean and is not realizable when clamping at 1 GB.** The clamped
  analytic mean (the limit a finite sampler can hit) is 48,394 B; our
  sample mean is within 2% of that. The convention for Phase 3 load
  calculations is to use 100 KB anyway, matching Sirius's reporting.
- Tail: p99 = 387 KB, p99.9 = 3.36 MB, max = 1 GB (one clipped sample).
- Plot: `figures/pareto_validation.png` overlays the sampler CDF, the
  analytic Pareto CDF, and the VL2 empirical CDF.

### Why two workloads (Option A vs B), made visible by the plot
- Pareto reaches CDF = 1 by ~10 MB; VL2 has elephant flows out to 1 GB.
  Sirius's design point (short flows dominate) lives in the orange/blue
  region; Shale's design point (heavy tail of bytes) lives where the
  green curve still has 1–5% mass above 100 MB. Running both means
  each system is being tested on the workload its design assumes.

### Known deviations / open items
- Sirius's actual simulation may use the unbounded Pareto without a
  cap; sample-clamping shifts the realized mean down by ~2× at our
  cap. If Phase 5 sanity checks suggest the throughput numbers are off,
  raise the cap (or remove it) and re-validate.

## Phase 1 Step 3 — flow generator (frozen)

### Trace schema
`flow_generator.generate_trace()` returns a numpy structured array
with dtype:

| field            | type  | meaning                              |
| ---------------- | ----- | ------------------------------------ |
| arrival_time_ns  | int64 | flow start time, nanoseconds from 0  |
| src              | int32 | source node ID, 0-indexed            |
| dst              | int32 | destination node ID, 0-indexed       |
| size_bytes       | int64 | flow size in bytes                   |

Time unit is **nanoseconds** -- htsim's native unit and what
Sirius/Opera consume directly. The Phase 4 Shale adapter will divide
by Shale's slot length (≈435 ns at 9.412 Gbps with 512 B cells per
Shale §5.1) to convert to timeslots.

### Process model
- Inter-arrival times are i.i.d. `Exponential(1/lambda)` with lambda
  in flows/sec. `arrival_time_ns[k]` is the cumulative sum, in ns.
- `src ~ Uniform{0, ..., N-1}`, `dst ~ Uniform{0, ..., N-1}` with
  `src != dst` (collisions are resampled, vectorised; one round is
  almost always enough since `P(collision) = 1/N`).
- `size_bytes` comes from the sampler attached to the workload YAML.
Matches Shale §5 line 763–768 ("Flows arrive according to a Poisson
process, and sources and destinations are chosen with uniform
probability across all nodes") and Sirius §7.

### Load-to-lambda conversion
For target load `L`, network size `N`, per-server bandwidth `B`
(bits/sec), mean flow size `M` (bytes):

```
lambda = L * N * B / (8 * M)            [flows / sec]
```

Derivation: each node sends at mean rate `(lambda * M) / N` bytes/sec.
Multiplying by 8 to convert to bits and dividing by per-node bandwidth
`B` gives `L`. Solving for lambda yields the formula above. Matches
the load definition in the project plan and Sirius §7.

`M` is taken from the workload YAML / sampler:
- Option A (empirical): `EmpiricalSampler.analytic_mean()` returns
  4,440,622 B = 4.44 MB. Closed form under log-linear interp: sum over
  bins `i` of `(F[i+1] - F[i]) * (s[i+1] - s[i]) / log(s[i+1] / s[i])`,
  which is the mean of a log-uniform on each bin weighted by its mass.
- Option B (Pareto): the YAML's `mean_bytes` field = 100,000 B
  (the *unbounded* analytic mean). This matches Sirius's convention.
  Realized throughput will be lower because of the 1 GB clamp (see
  Option B's clamped-mean note above) -- this is a known nominal-vs-
  realized gap.

### Validation (`validate_generator.py`, seed=0, workload A, N=256, n=1M, L=0.25)
- IAT mean: 11,098.51 ns vs target 11,101.56 ns (error 0.03%).
- IAT KS distance vs analytic Exponential: 0.0011 (target <0.01).
- src chi-squared p-value vs Uniform: 1.0000 (target >0.01).
- dst chi-squared p-value vs Uniform: 1.0000.
- Self-loops: 0 / 1,000,000.
- Time-sorted: True.
- Plot: `figures/generator_validation.png` shows IATs against the
  analytic Exponential PDF on log-y (straight line = pure exponential)
  plus flat src/dst histograms.

### CLI
```
python flow_generator.py \
    --workload workload_empirical.yaml \
    --n-nodes 3072 \
    --n-flows 100000 \
    --load 0.25 \
    --per-server-bw-gbps 50 \
    --seed 0 \
    --out trace.npy
```

`--out` accepts `.npy` (fast, exact) or `.csv` (human-readable).
Simulator-specific output formats (htsim connection matrix, Shale
flow file) belong in Phase 4 adapters that consume this generic trace.

### Known deviations / open items
- The mean-flow-size used for `lambda` derivation matches each
  workload's nominal mean (analytic for A, unbounded 100 KB for B);
  the realized average rate at finite N may deviate, as documented in
  each option's notes.
- `validate_generator.py` runs at N=256 (small enough that the
  chi-squared per-bucket count is well above 5). The same generator
  is used for full-N runs; uniformity at N=3072 is inherited from the
  same numpy RNG draws.

## Phase 2 — normalized metrics (frozen)

File: `metrics.py`. Validation: `validate_metrics.py` (9 checks, all
passing). Consumes a `RESULT_DTYPE` array = the Phase 1 flow trace plus a
per-flow `completion_time_ns` produced by each simulator in Phase 4.

### Metric 1 — size-normalized FCT: t / (F + P)
- `t` = measured FCT in timeslots (`fct_slots_from_ns` divides
  `completion_ns - arrival_ns` by the simulator's `slot_ns`, kept
  fractional so short-flow ratios are not distorted by rounding).
- `F` = `ceil(size_bytes / cell_size_bytes)`, floored at 1.
- `P` = propagation delay in timeslots.
- Ratio is >= 1 for any physical result; a value < 1 signals a unit
  mismatch or a wrong cell/prop constant. `cell_size_bytes`, `slot_ns`,
  `prop_slots` are always passed in (never hardcoded) — Shale and Sirius
  differ.

### Metric 2 — bucketed p99.9 normalized FCT
- Shale log-4 buckets: 0-4 KB, 4-16 KB, 16-64 KB, 64-256 KB, 256 KB-1 MB,
  1-4 MB, 4-16 MB, 16-64 MB, 64 MB+ (decimal KB/MB to match
  `vl2_fscdf.csv`; edges are right-open, so a size exactly on an edge
  lands in the upper bucket).
- Per bucket: count + p99.9 (headline) + p99 + median + mean. Empty
  buckets are still emitted so the x-axis is stable across load points.
- Percentiles use **nearest-rank** (`rank = ceil(q/100 * n)`), chosen so
  estimates are comparable across simulators and degrade predictably to
  "worst observed" when a bucket is sparse. NOTE: the float product is
  rounded to 9 places before the ceil — `(99.9/100)*1000` evaluates to
  999.0000000000001 and would otherwise wrongly ceil to rank 1000 and
  inflate the tail. (Caught by validation; fixed.)

### Metric 3 — N*R-normalized goodput (Sirius §7)
- `(total_bytes * 8) / (duration_s * N * R)`, in [0, 1] = fraction of
  aggregate line rate. `total_bytes` is application payload (matches
  Sirius's goodput definition, not raw on-wire throughput).
- `padding_overhead()` reports `(wire - payload)/wire` separately so the
  goodput-vs-throughput gap from partial last cells is honest.

### Validation (`validate_metrics.py`, all passing)
- flow_length_cells ceil + floor-at-1; nearest-rank p99.9/p50/p100 on
  1..1000; bucket edge -> upper bucket + open-ended top.
- Ideal completion (t = F+P) -> normalized FCT == 1.0 across 7 orders of
  magnitude in size.
- Constant inflation k=3.5 -> every populated bucket p99.9 == 3.5.
- Tail isolation: 1 outlier in 2000 (0.05%) stays out of p99.9; p100
  catches it.
- Goodput: 0.5 of line rate -> 0.5 exactly. Padding: 1 B in 512 B cell
  -> 0.998047.

### CLI
```
python metrics.py --result result.npy \
    --cell-size-bytes 512 --slot-ns 435 --prop-slots 6 \
    --n-nodes 3072 --per-server-bw-gbps 50
```

### Tooling note
The repo's bash mount lags the file-tool writes and the in-tree
`__pycache__/*.pyc` cannot be invalidated/deleted there. Run validation
with a redirected cache to force a clean recompile, e.g.
`PYTHONPYCACHEPREFIX=/tmp/pyc python validate_metrics.py`.

### Open items for Phase 3/4
- `cell_size_bytes`, `slot_ns`, `prop_slots` are placeholders until the
  Phase 4 adapters pin each simulator's real values (Shale: 512 B, ~435
  ns; Sirius: Section 7).
- Phase 3 will call `compute_report` per load point x seed and stack the
  per-bucket p99.9 lines into the canonical chart.

## Phase 1 Step 3 — flow generator (frozen)

### Trace schema
`flow_generator.generate_trace()` returns a numpy structured array
with dtype:

| field            | type  | meaning                              |
| ---------------- | ----- | ------------------------------------ |
| arrival_time_ns  | int64 | flow start time, nanoseconds from 0  |
| src              | int32 | source node ID, 0-indexed            |
| dst              | int32 | destination node ID, 0-indexed       |
| size_bytes       | int64 | flow size in bytes                   |

Time unit is **nanoseconds** — htsim's native unit and what
Sirius/Opera consume directly. The Phase 4 Shale adapter will divide
by Shale's slot length (≈435 ns at 9.412 Gbps with 512 B cells per
Shale §5.1) to convert to timeslots.

### Process model
- Inter-arrival times are i.i.d. `Exponential(1/lambda)` with lambda
  in flows/sec. `arrival_time_ns[k]` is the cumulative sum, in ns.
- `src ~ Uniform{0, …, N-1}`, `dst ~ Uniform{0, …, N-1}` with
  `src != dst` (collisions are resampled, vectorised; one round is
  almost always enough since `P(collision) = 1/N`).
- `size_bytes` comes from the sampler attached to the workload YAML.

Matches Shale §5 line 763–768 ("Flows arrive according to a Poisson
process, and sources and destinations are chosen with uniform
probability across all nodes") and Sirius §7.

### Load-to-lambda conversion
For target load `L`, network size `N`, per-server bandwidth `B`
(bits/sec), mean flow size `M` (bytes):

```
lambda = L * N * B / (8 * M)            [flows / sec]
```

Derivation: each node sends at mean rate `(lambda * M) / N` bytes/sec.
Multiplying by 8 to convert to bits and dividing by per-node bandwidth
`B` gives `L`. Solving for lambda yields the formula above.

`M` is taken from the workload YAML / sampler:
- Option A (empirical): `EmpiricalSampler.analytic_mean()` returns
  4,440,622 B = 4.44 MB. Closed form under log-linear interp: sum over
  bins `i` of `(F[i+1] - F[i]) * (s[i+1] - s[i]) / log(s[i+1] / s[i])`,
  which is the mean of a log-uniform on each bin weighted by its mass.
- Option B (Pareto): the YAML's `mean_bytes` field = 100,000 B
  (the *unbounded* analytic mean). This matches Sirius's convention.
  Realized throughput will be lower because of the 1 GB clamp (see
  Option B's clamped-mean note above) — this is a known nominal-vs-
  realized gap.

### Validation (`validate_generator.py`, seed=0, workload A, N=256, n=1M, L=0.25)
- IAT mean: 11,098.51 ns vs target 11,101.56 ns (error 0.03%).
- IAT KS distance vs analytic Exponential: 0.0011 (target <0.01).
- src chi-squared p-value vs Uniform: 1.0000 (target >0.01).
- dst chi-squared p-value vs Uniform: 1.0000.
- Self-loops: 0 / 1,000,000.
- Time-sorted: True.
- Plot: `figures/generator_validation.png` shows IATs against the
  analytic Exponential PDF on log-y (straight line = pure exponential)
  plus flat src/dst histograms.

### CLI
```
python flow_generator.py \
    --workload workload_empirical.yaml \
    --n-nodes 3072 \
    --n-flows 100000 \
    --load 0.25 \
    --per-server-bw-gbps 50 \
    --seed 0 \
    --out trace.npy
```

`--out` accepts `.npy` (fast, exact) or `.csv` (human-readable).
Simulator-specific output formats (htsim connection matrix, Shale
flow file) belong in Phase 4 adapters that consume this generic trace.

### Known deviations / open items
- The mean-flow-size used for `lambda` derivation matches each
  workload's nominal mean (analytic for A, unbounded 100 KB for B);
  the realized average rate at finite N may deviate, as documented in
  each option's notes.
- `validate_generator.py` runs at N=256 (small enough that the
  chi-squared per-bucket count is well above 5). The same generator
  is used for full-N runs; uniformity at N=3072 is inherited from the
  same numpy RNG draws.

## Phase 3: load sweep (complete)

### Step 1 -- load definition (`load_model.py`)
Canonical, locked for the project:

```
L = (lambda * M * 8) / (N * B)        lambda = L * N * B / (8 * M)
```

- Network config: `N = 3072` (128 racks x 24), `B = 50 Gbps`
  (Sirius Sec. 7). Shale-side runs may use different (N, B); L is
  dimensionless and stays comparable -- record (N, B) in the manifest.
- `M` conventions: empirical = analytic mean under log-linear interp
  (4,440,622 B); Pareto = nominal unbounded mean 100,000 B (Sirius's
  convention). Consequence for Pareto: realized load ~= 0.484 x target
  (clamped mean 48,394 B / 100,000 B). We keep the nominal convention
  to match Sirius and record both values per run.
- `check_realized_load()` gates on *self-consistency* (realized load vs
  target x sample_mean/M, tol 2%) -- catches unit/formula errors without
  false alarms from heavy-tail sampling noise. With alpha = 1.05 the
  Pareto sample mean at n = 100k routinely sits 20%+ below the analytic
  clamped mean (the mean is carried by ~3 near-cap flows per 100k), so
  analytic convergence is reported but not gated; the empirical workload
  is additionally gated at 10% vs analytic at n = 1M.

### Step 2 -- sweep grid (`sweep.yaml` + `sweep.py`)
- Loads (union, deduped): base {0.1, 0.25, 0.5, 0.75, 0.9};
  Shale-guarantee points {0.12, 0.20, 0.24, 0.28} (h=4 guarantee and a
  bracket around h=2's 0.24); Sirius knee {0.80, 0.85, 0.88} (throughput
  should track line rate to ~0.85, Fig. 9).
- Seeds {0, 1, 2} per point for CIs.
- Sizing: fixed flow count, not fixed duration -- at L = 0.9 the Pareto
  lambda is 1.73e8 flows/s, so fixed duration would explode trace sizes.
  Profiles: `dev` = 100k flows (smoke/validation), `full` = 10M flows
  (Phase 4 input; resize if the largest size bucket has < ~10k flows,
  which p99.9 needs).
- Outputs: `traces/{name}_L{load:.2f}_s{seed}.npy` + per-profile
  manifest CSV (lambda, mean, duration, realized/consistent/analytic
  load, wiring flag).

### Validation (`validate_load.py`, all pass)
- lambda <-> L round-trip exact; hand-checked magnitude
  (empirical L=0.25 -> lambda = 1.0809e6 /s).
- Pareto clamp ratio matches YAML clamped mean (0.48394).
- n=1M traces: wiring within 2% for both workloads at L = 0.25 / 0.85;
  empirical realized load within 10% of analytic.
- Full dev grid (72 points) generated; 0 wiring failures
  (`traces/manifest_dev.csv`).

### Status
Phases 1-3 complete. Next: **Phase 4 step 1** -- clone Shale's
simulator and write the trace -> Shale input adapter (ns -> timeslot
conversion lives there), plus the htsim/Sirius stand-in adapter.

## Phase 4-5 progress (2026-06-11)

Phase 4 done: Shale simulator built (boost-free shims, logic untouched,
sim/shale-simulator); Sirius modeled on the Opera htsim fork
(sim/opera-sim/src/sirius); shared trace converter + run harness +
canonical RESULT_DTYPE outputs (sim/*.py). Dev matrix complete: 54 runs
(3 systems x 2 workloads x L in {0.12,0.24,0.5} x 3 seeds) in
sim/results/dev/. Full-scale job scripts (216) in sim/results/full/jobs/.

Phase 5 done at dev scale: sanity_checks.py all hard checks pass
(conservation, t/(F+P)>=1, load monotonicity); Sirius short-flow p99
~3 ms matches Fig. 9a's range; figures in sim/results/dev/figures/;
deviations documented in DEVIATIONS.md. Next: run full profile on a
real machine and regenerate figures with --profile full.
