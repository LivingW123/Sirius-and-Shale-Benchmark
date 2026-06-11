"""
Phase 4 run harness.

Drives the full matrix {workload} x {load} x {seed} x {system}:

  1. generates the trace at the profile's N via ../flow_generator.py
     (the trace, not simulator RNG, is the shared randomness -- the same
     trace file feeds every system at a given point),
  2. converts it once via convert_trace.py,
  3. runs each simulator,
  4. leaves raw outputs under results/<profile>/<system>/<point>/.

Modes:
  python3 run_matrix.py --profile dev               # run here, serially
  python3 run_matrix.py --profile full --emit-scripts
        # writes one bash script per run to results/full/jobs/ for
        # execution on a beefier machine (Linux/WSL); nothing is run.

parse_outputs.py turns the raw outputs into the canonical per-flow schema.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shlex
import shutil
import subprocess
import tempfile
import sys
import time
from pathlib import Path

import yaml

SIM_DIR = Path(__file__).resolve().parent
ROOT = SIM_DIR.parent


def point_name(wl_name: str, load: float, seed: int) -> str:
    return f"{wl_name}_L{load:.2f}_s{seed}"


def shale_cmd(scfg: dict, n_nodes: int, trace_csv: Path, out_dir: Path,
              max_ticks: int, shale_bin: Path) -> list[str]:
    cmd = [str(shale_bin),
           "-i", str(trace_csv), "-o", str(out_dir),
           "-n", str(n_nodes), "-l", str(scfg["h"]),
           "-p", str(scfg["payload_bytes"]),
           "-s", repr(scfg["slot_sec"]),
           "-d", repr(scfg["prop_sec"]),
           "-t", str(max_ticks)]
    cmd += shlex.split(scfg.get("flags", ""))
    return cmd


def sirius_cmd(scfg: dict, n_nodes: int, trace_csv: Path, out_dir: Path,
               max_slots: int, sirius_bin: Path) -> list[str]:
    return [str(sirius_bin),
            "--trace", str(trace_csv), "--out", str(out_dir),
            "--nodes", str(n_nodes),
            "--slot-ns", str(scfg["slot_ns"]),
            "--rate-gbps", str(scfg["rate_gbps"]),
            "--voq", str(scfg["voq_depth"]),
            "--prop-ns", str(scfg["prop_ns"]),
            "--max-slots", str(max_slots)]


def _main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(SIM_DIR / "phase4.yaml"))
    p.add_argument("--profile", default="dev", choices=["dev", "full"])
    p.add_argument("--systems", nargs="*", default=None)
    p.add_argument("--loads", type=float, nargs="*", default=None)
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    p.add_argument("--workloads", nargs="*", default=None)
    p.add_argument("--shale-bin",
                   default=str(SIM_DIR / "shale-simulator" / "sim"))
    p.add_argument("--sirius-bin",
                   default=str(SIM_DIR / "opera-sim" / "src" / "sirius"
                               / "htsim_sirius"))
    p.add_argument("--results", default=str(SIM_DIR / "results"))
    p.add_argument("--emit-scripts", action="store_true",
                   help="write per-run bash scripts instead of executing")
    p.add_argument("--skip-existing", action="store_true", default=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--budget-sec", type=float, default=0,
                   help="stop starting new runs after this much wall time")
    a = p.parse_args()
    t_start = time.time()

    cfg = yaml.safe_load(open(a.config))
    prof = cfg["profiles"][a.profile]
    systems = {k: v for k, v in cfg["systems"].items()
               if a.systems is None or k in a.systems}
    loads = a.loads if a.loads is not None else prof["loads"]
    seeds = a.seeds if a.seeds is not None else prof["seeds"]
    workloads = a.workloads if a.workloads is not None else cfg["workloads"]
    n_nodes = prof["n_nodes"]

    res_root = Path(a.results) / a.profile
    trace_dir = res_root / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir = res_root / "jobs"
    if a.emit_scripts:
        jobs_dir.mkdir(parents=True, exist_ok=True)

    n_run = n_skip = 0
    for wl_path, load, seed in itertools.product(workloads, loads, seeds):
        wl_name = Path(wl_path).stem.replace("workload_", "vl2_")
        pt = point_name(wl_name, load, seed)
        npy = trace_dir / f"{pt}.npy"
        csv = trace_dir / f"{pt}.csv"

        gen_cmds = []
        if not npy.exists():
            gen_cmds.append([sys.executable, str(ROOT / "flow_generator.py"),
                             "--workload", str((SIM_DIR / wl_path).resolve()),
                             "--n-nodes", str(n_nodes),
                             "--n-flows", str(prof["n_flows"]),
                             "--load", str(load), "--seed", str(seed),
                             "--out", str(npy)])
        if not csv.exists():
            gen_cmds.append([sys.executable, str(SIM_DIR / "convert_trace.py"),
                             str(npy), str(csv), "--n-nodes", str(n_nodes)])

        for sys_name, scfg in systems.items():
            out_dir = res_root / sys_name / pt
            meta_f = out_dir / "run_meta.json"
            done = (meta_f.exists()
                    and json.loads(meta_f.read_text()).get("returncode") == 0)
            if done and a.skip_existing and not a.emit_scripts:
                n_skip += 1
                continue
            if scfg["sim"] == "shale":
                cmd = shale_cmd(scfg, n_nodes, csv, out_dir,
                                prof["shale_max_ticks"], Path(a.shale_bin))
            else:
                cmd = sirius_cmd(scfg, n_nodes, csv, out_dir,
                                 prof["sirius_max_slots"], Path(a.sirius_bin))

            if a.emit_scripts:
                # portable: replace this machine's absolute paths with $ROOT
                # (resolved relative to the script's own location) and let
                # the binaries be found via $ROOT/sim/...
                def port(args: list[str]) -> str:
                    out = []
                    for c in args:
                        c = c.replace(str(ROOT), "$ROOT")
                        c = c.replace(sys.executable, "python3")
                        out.append(c)
                    return " ".join(out)
                job = jobs_dir / f"{sys_name}_{pt}.sh"
                with open(job, "w") as f:
                    f.write('#!/bin/bash\nset -e\n'
                            'ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"\n'
                            'cd "$ROOT"\n')
                    for g in gen_cmds:
                        f.write(port(g) + "\n")
                    f.write(f'mkdir -p {port([str(out_dir)])}\n')
                    f.write(port(cmd) + "\n")
                job.chmod(0o755)
                n_run += 1
                continue

            if a.budget_sec and time.time() - t_start > a.budget_sec:
                print("budget exhausted; resume with the same command")
                return 0
            print(f"[{sys_name}] {pt}", flush=True)
            if a.dry_run:
                print("   ", shlex.join(cmd))
                continue
            for g in gen_cmds:
                subprocess.run(g, check=True, capture_output=True,
                               cwd=str(ROOT))
            gen_cmds = []
            # run in fast local scratch, then move to results (network
            # mounts make the simulators' line-buffered writes crawl)
            scratch = Path(tempfile.mkdtemp(prefix="p4_"))
            run_cmd = [c.replace(str(out_dir), str(scratch)) for c in cmd]
            t0 = time.time()
            r = subprocess.run(run_cmd, capture_output=True, text=True)
            if out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(scratch), str(out_dir))
            meta = {"cmd": shlex.join(cmd), "system": sys_name,
                    "workload": wl_name, "load": load, "seed": seed,
                    "n_nodes": n_nodes, "profile": a.profile,
                    "wall_sec": round(time.time() - t0, 1),
                    "returncode": r.returncode}
            (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=1))
            if r.returncode != 0:
                print("    FAILED:", r.stderr[-500:])
            n_run += 1

    verb = "emitted" if a.emit_scripts else "ran"
    print(f"{verb} {n_run} jobs, skipped {n_skip} existing")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
