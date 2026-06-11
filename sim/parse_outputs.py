"""
Phase 4: canonical output schema.

Reads each run directory under results/<profile>/<system>/<point>/ and
emits one RESULT_DTYPE .npy per run (metrics.py's input format:
arrival_time_ns, src, dst, size_bytes, completion_time_ns) plus a
results/<profile>/runs.csv index with per-run metadata and censoring
counts. Both simulators' outputs funnel through here so Phase 5 computes
every metric through the identical code path.

Simulator output formats handled:
  Shale  fct.csv:  flow_id, num_frames, duration_ticks, start_tick
  Sirius fct.csv:  flow_id, num_cells,  duration_ns,    start_ns
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

SIM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM_DIR.parent))
from metrics import RESULT_DTYPE  # noqa: E402


def load_trace_csv(path: Path) -> dict[int, tuple[int, int, int, int]]:
    """flow_id -> (src, dst, size_bytes, arrival_ns)."""
    out = {}
    with open(path) as f:
        for line in f:
            fid, src, dst, size, start = line.strip().split(",")
            out[int(fid)] = (int(src), int(dst), int(size),
                             int(round(float(start) * 1e9)))
    return out


def parse_run(run_dir: Path, scfg: dict, trace: dict) -> tuple[np.ndarray, dict]:
    fct = run_dir / "fct.csv"
    rows = []
    is_shale = scfg["sim"] == "shale"
    slot_ns = scfg["slot_sec"] * 1e9 if is_shale else scfg["slot_ns"]
    with open(fct) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 4:
                continue
            fid, _cells, dur, start = (int(parts[0]), int(parts[1]),
                                       int(parts[2]), int(parts[3]))
            if is_shale:  # ticks -> ns
                dur_ns = dur * slot_ns
                start_ns = start * slot_ns
            else:
                dur_ns, start_ns = dur, start
            src, dst, size, arr_ns = trace[fid]
            rows.append((arr_ns, src, dst, size,
                         int(round(start_ns + dur_ns))))
    res = np.array(rows, dtype=RESULT_DTYPE)
    inc_file = run_dir / "incomplete-flows.csv"
    n_inc = sum(1 for _ in open(inc_file)) if inc_file.exists() else 0
    info = {"n_completed": len(res), "n_incomplete": n_inc,
            "n_trace": len(trace), "slot_ns": slot_ns}
    return res, info


def _main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(SIM_DIR / "phase4.yaml"))
    p.add_argument("--profile", default="dev")
    p.add_argument("--results", default=str(SIM_DIR / "results"))
    a = p.parse_args()

    cfg = yaml.safe_load(open(a.config))
    res_root = Path(a.results) / a.profile
    trace_dir = res_root / "traces"
    index = []
    trace_cache: dict[str, dict] = {}

    for sys_name, scfg in cfg["systems"].items():
        sys_dir = res_root / sys_name
        if not sys_dir.is_dir():
            continue
        for run_dir in sorted(sys_dir.iterdir()):
            if not (run_dir / "fct.csv").exists():
                continue
            pt = run_dir.name
            if pt not in trace_cache:
                trace_cache[pt] = load_trace_csv(trace_dir / f"{pt}.csv")
            res, info = parse_run(run_dir, scfg, trace_cache[pt])
            out_npy = run_dir / "result.npy"
            np.save(out_npy, res)
            meta = {}
            mf = run_dir / "run_meta.json"
            if mf.exists():
                meta = json.loads(mf.read_text())
            wl, load, seed = pt.rsplit("_", 2)
            index.append({
                "system": sys_name, "point": pt, "workload": wl,
                "load": float(load[1:]), "seed": int(seed[1:]),
                "n_nodes": meta.get("n_nodes", ""),
                "wall_sec": meta.get("wall_sec", ""),
                **info,
                "censored_frac": round(info["n_incomplete"]
                                       / max(info["n_trace"], 1), 5),
                "result_npy": str(out_npy.relative_to(res_root)),
            })
            print(f"[{sys_name}] {pt}: {info['n_completed']} done, "
                  f"{info['n_incomplete']} censored")

    if index:
        out_csv = res_root / "runs.csv"
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(index[0].keys()))
            w.writeheader()
            w.writerows(index)
        print(f"index: {out_csv} ({len(index)} runs)")
    else:
        print("no completed runs found")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
