# Benchmarking Sirius via the Shale Simulator

This is the complete, reproducible workflow we walked through. It uses Shale's
open-source packet-level simulator to evaluate Sirius's schedule by setting
the tuning parameter `h = 1` — which the Shale paper explicitly states is
"identical to Rotornet, Shoal, and Sirius."

## Setup

```bash
# Clone simulator
git clone https://github.com/reconfigurable-networks/shale-simulator.git
cd shale-simulator

# Install dependencies (Ubuntu/Debian)
sudo apt-get install -y libtbb-dev libboost-program-options-dev \
                        libboost-system-dev libboost-filesystem-dev \
                        libboost-iostreams-dev clang

# Build
make
```

You should now have a `sim` binary in the repo root.

## Generating the workload

The simulator reads CSV flow traces:

```
flow_id,source,dest,size_bytes,start_time_seconds
```

We generate a Pareto-distributed heavy-tailed workload matching Sirius's
SIGCOMM '20 evaluation (shape=1.05, mean=100 KB). Save `gen_workload.py`
in `workloads/` and run:

```bash
./gen_workload.py -N 144 -R 50 -L 0.20 \
    --max-flows 30000 --max-size 10000000 \
    -o bench_N144.csv
```

This generates 30K flows targeting load factor 0.20 on a 144-node, 50 Gbps system.

## Running the comparison

We run three configurations on the **same workload file**, varying only the
schedule/routing parameters. The key flag is `-l` (h):

```bash
# Sirius-equivalent: h=1 (paper §5.2: "identical to Rotornet, Shoal, and Sirius")
./sim -i workloads/bench_N144.csv -o results/sirius_h1 \
      -l 1 -n 144 -p 562 -s 100e-9 -d 500e-9 \
      -t 5000000 -f 28000

# Shale h=2 without congestion control
./sim -i workloads/bench_N144.csv -o results/shale_h2 \
      -l 2 -n 144 -p 562 -s 100e-9 -d 500e-9 \
      -t 5000000 -f 28000

# Shale h=2 with hop-by-hop + spray (paper default congestion control)
./sim -i workloads/bench_N144.csv -o results/shale_h2_hbh \
      -l 2 -n 144 -p 562 -s 100e-9 -d 500e-9 \
      -t 5000000 -f 28000 -H -S
```

Flag reference:
- `-l 1` — h=1, the Sirius schedule
- `-n 144` — 144 nodes (so h=2 gets a clean 12×12 grid)
- `-p 562` — Sirius cell payload (bytes)
- `-s 100e-9` — Sirius slot duration (100 ns)
- `-d 500e-9` — 500 ns propagation delay (matches Shale paper)
- `-f 28000` — stop after 28K flows complete (clean cross-system comparison)
- `-H` — enable hop-by-hop congestion control
- `-S` — spray via shortest queue

**Important:** the simulator models a single-lane abstraction. By using the same
`-p` and `-s` across all three runs, we hold per-node bandwidth constant
(45 Gbps effective) and isolate the routing/scheduling effect.

## Analyzing results

Each run writes `results/<name>/fct.csv` with columns
`flow_id, num_frames, duration_ticks, start_tick`.

Run `analyze.py` from this directory. It computes Shale's size-normalized FCT
metric per bucket:

```
norm_fct = duration / (num_frames + prop_delay_ticks)
```

This normalizes by line-rate single-hop transmission time, so 1.0 means a flow
finished in optimal time. Values >1 indicate queuing/multi-hop delays.

## What we found

On N=144 nodes, L=0.20, 28K flows:

```
                    p99 norm FCT   short flows   long flows
Sirius (h=1)              19.22       slower       faster
Shale (h=2, no CC)        92.40       much slower  slower
Shale (h=2, HBH+spray)    11.67       faster       slower
```

The key findings, visible in `comparison.png`:

1. **Short flows (4-16 kB)**: Shale h=2 + HBH wins (p99 norm 12.6 vs Sirius 21.0).
   This reproduces the Shale paper's main claim that the h=2 schedule reduces
   short-flow latency.

2. **Long flows (>1 MB)**: Sirius wins. h=1 has 2× the per-pair throughput
   guarantee compared to h=2 (50% vs 25% of line rate). Big flows benefit.

3. **The crossover at ~64-256 kB** is the Pareto-optimal tradeoff the paper
   describes — there is no single "winner," it depends on flow size.

4. **Without congestion control, Shale loses badly across the board** (gray line).
   This validates the paper's argument that the new HBH+spray CC is essential
   to making h=2 viable.

## Caveats and limitations

This is a *small-scale* benchmark designed to run on a laptop in ~1 minute.
The Shale paper's results that show h=2 dominating are at N=10,000 nodes,
where the SRRD scaling penalty has kicked in. At N=144, Sirius/h=1 is
genuinely competitive and even wins on large flows. To replicate paper-scale
findings, increase N to 10,000 and the workload to several million flows
(requires hours on a workstation or a Slurm cluster).

This setup uses Shale's congestion control as a stand-in for Sirius's
request-grant protocol — they bound queues by similar mechanisms but the
exact numbers differ from those in the Sirius paper. For pure-Sirius
fidelity, the request-grant protocol described in Sirius §4.3 would need
to be implemented in the simulator. For comparing schedules and routing,
which is what the Shale paper itself does at h=1, this benchmark is the
right tool.

## Files in this benchmark

- `gen_workload.py` — Pareto heavy-tailed flow generator
- `analyze.py` — bucketed FCT statistics
- `plot.py` — generates comparison.png
- `comparison.png` — the headline plot
