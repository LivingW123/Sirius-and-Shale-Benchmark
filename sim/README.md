# Phase 4: simulators, harness, and run matrix

## Layout

    shale-simulator/      Shale's public packet simulator (SIGCOMM '24 artifact),
                          patched only to build without boost/tbb:
                          src/po_shim.hpp + include/boost/circular_buffer.hpp
                          replace CLI/logging plumbing; SIMULATION LOGIC UNTOUCHED.
    opera-sim/            Opera htsim fork (NSDI '20), sparse copy (src only;
                          the 150 MB of Matlab traces were not needed).
      src/sirius/         NEW: Sirius stand-in on htsim's event engine
                          (cyclic AWGR rotor schedule, 100 ns slots,
                          per-dest VOQ depth 4, direct single-hop delivery).
    convert_trace.py      .npy trace -> "flow_id,src,dst,bytes,start_sec" CSV
                          consumed by BOTH simulators (one trace per point
                          feeds every system -- shared randomness).
    phase4.yaml           per-system constants + dev/full profiles.
                          Both systems normalized to 50 Gbps/server:
                          Shale 52 B cell / 8.32 ns slot, Sirius 625 B / 100 ns.
    run_matrix.py         the harness (generate -> convert -> run -> collect).
    parse_outputs.py      raw fct.csv (both formats) -> RESULT_DTYPE .npy
                          per run + results/<profile>/runs.csv index.
    build.sh              builds both binaries (g++, make; WSL on Windows).

## Dev profile (already run, results in results/dev/)

256 nodes (= 16^2 = 4^4, exact for both Shale phase counts), 5k flows,
L in {0.12, 0.24, 0.5}, seeds {0,1,2}, 3 systems = 54 runs. Tick caps
(450k Shale / 1.5M Sirius slots) censor the biggest flows -- expected;
parse_outputs.py records per-run censoring and sanity_checks.py gates on it.

## Full profile (paper-faithful; run on a real machine)

    ./sim/build.sh
    python3 sim/run_matrix.py --profile full --emit-scripts
    # then execute sim/results/full/jobs/*.sh (one per run; Slurm-able,
    # independent, resumable). 3072 nodes, 2M flows, 50M timeslots:
    # expect HOURS per Shale job. Run jobs in parallel.
    python3 sim/parse_outputs.py --profile full

## Output schema (canonical, both systems)

Per run: result.npy with metrics.py's RESULT_DTYPE
(arrival_time_ns, src, dst, size_bytes, completion_time_ns) -- all
Phase-2/5 metrics are computed from this one format so no system gets
its own post-processing path.

Sim-native outputs kept for debugging:
Shale fct.csv = flow_id,F_cells,duration_ticks,start_tick;
Sirius fct.csv = flow_id,F_cells,duration_ns,start_ns.
