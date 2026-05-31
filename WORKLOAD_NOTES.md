# Workload provenance and validation notes

This document records how the canonical VL2 workload is constructed, what
choices were made, and what the validation numbers were at the time of
freezing. Phase 1 of the benchmark plan; updated as the workloads evolve.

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
