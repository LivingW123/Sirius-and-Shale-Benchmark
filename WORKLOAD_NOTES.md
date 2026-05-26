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

## Option B — Pareto approximation (not yet built)
- Shape α = 1.05, mean 100 KB (Sirius refs [2, 3]). Sampler form:
  `size = x_min * (1 - u)^(-1/α)` with `x_min` chosen so the mean
  equals 100 KB.
- Will be `workload_pareto.py` + `workload_pareto.yaml`, consumed by
  the same Step 3 generator.
