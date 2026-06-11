"""
Phase 5 Step 2: comparison plots.

Produces, under results/<profile>/figures/:
  fct_buckets_<workload>.png   p99.9 normalized FCT vs flow-size bucket,
                               one panel per system, one line per load,
                               min-max band across seeds. The chart shape
                               both papers use.
  fct_overlay_<workload>.png   cross-system overlay at each load.
  goodput_vs_load.png          normalized goodput vs offered load.

Buckets whose run had >0.1% censoring are drawn hollow (tail unreliable).
"""
from __future__ import annotations
import argparse, csv, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIM_DIR = Path(__file__).resolve().parent
if not (SIM_DIR / "phase4.yaml").exists():
    SIM_DIR = Path("/sessions/affectionate-amazing-noether/mnt/Sirius-and-Shale-Benchmark/sim")
sys.path.insert(0, str(SIM_DIR.parent))
from metrics import (SIZE_BUCKET_LABELS, normalized_fct, bucketize,
                     percentile_nearest_rank)
import yaml

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="dev")
    ap.add_argument("--results", default=str(SIM_DIR / "results"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(SIM_DIR / "phase4.yaml"))
    root = Path(a.results) / a.profile
    figdir = root / "figures"; figdir.mkdir(exist_ok=True)
    runs = list(csv.DictReader(open(root / "runs.csv")))

    # collect p99.9 nfct per (system, workload, load, seed, bucket) + goodput
    P999 = defaultdict(list)   # (sys,wl,load,bucket) -> [per-seed values]
    CENS = defaultdict(bool)
    GP = defaultdict(list)
    for run in runs:
        sysn, wl = run["system"], run["workload"]
        L = float(run["load"])
        scfg = cfg["systems"][sysn]
        is_sh = scfg["sim"] == "shale"
        slot_ns = scfg["slot_sec"]*1e9 if is_sh else scfg["slot_ns"]
        cell = scfg["payload_bytes"] if is_sh else int(scfg["rate_gbps"]*scfg["slot_ns"]/8)
        prop_ns = scfg["prop_sec"]*1e9 if is_sh else scfg["prop_ns"]
        P = math.ceil(prop_ns/slot_ns - 1e-9)
        res = np.load(root / run["result_npy"])
        if len(res) == 0: continue
        t = (res["completion_time_ns"]-res["arrival_time_ns"])/slot_ns
        nf = normalized_fct(t, res["size_bytes"], cell, P)
        idx = bucketize(res["size_bytes"])
        for b in range(len(SIZE_BUCKET_LABELS)):
            sel = idx == b
            if sel.sum() >= 20:   # need some mass for a tail estimate
                P999[(sysn, wl, L, b)].append(
                    percentile_nearest_rank(np.asarray(nf[sel]), 99.9))
                if float(run["censored_frac"]) > 0.001:
                    CENS[(sysn, wl, L, b)] = True
        dur = float(res["completion_time_ns"].max()-res["arrival_time_ns"].min())
        GP[(sysn, wl, L)].append(float(res["size_bytes"].sum())*8/(dur*1e-9*int(run["n_nodes"])*50e9))

    systems = list(cfg["systems"])
    workloads = sorted({r["workload"] for r in runs})
    loads = sorted({float(r["load"]) for r in runs})
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(loads)))
    X = np.arange(len(SIZE_BUCKET_LABELS))

    for wl in workloads:
        fig, axes = plt.subplots(1, len(systems), figsize=(5*len(systems), 4),
                                 sharey=True)
        for ax, sysn in zip(np.atleast_1d(axes), systems):
            for L, c in zip(loads, colors):
                xs, med, lo, hi, hollow = [], [], [], [], []
                for b in range(len(SIZE_BUCKET_LABELS)):
                    v = P999.get((sysn, wl, L, b))
                    if not v: continue
                    xs.append(b); med.append(np.median(v))
                    lo.append(min(v)); hi.append(max(v))
                    hollow.append(CENS[(sysn, wl, L, b)])
                if not xs: continue
                ax.plot(xs, med, "-o", color=c, label=f"L={L}", ms=5,
                        markerfacecolor="none" if any(hollow) else None)
                ax.fill_between(xs, lo, hi, color=c, alpha=0.15)
            ax.set_yscale("log"); ax.set_title(sysn)
            ax.set_xticks(X); ax.set_xticklabels(SIZE_BUCKET_LABELS,
                                                 rotation=45, ha="right")
            ax.grid(alpha=0.3)
        np.atleast_1d(axes)[0].set_ylabel("p99.9 normalized FCT  t/(F+P)")
        np.atleast_1d(axes)[0].legend(fontsize=8)
        fig.suptitle(f"{wl} -- p99.9 size-normalized FCT (dev scale, "
                     f"hollow markers = censored tail)")
        fig.tight_layout()
        fig.savefig(figdir / f"fct_buckets_{wl}.png", dpi=140)
        plt.close(fig)

        # overlay: one panel per load, systems compared
        fig, axes = plt.subplots(1, len(loads), figsize=(5*len(loads), 4),
                                 sharey=True)
        scol = {"shale-h2": "tab:blue", "shale-h4": "tab:cyan",
                "sirius": "tab:red"}
        for ax, L in zip(np.atleast_1d(axes), loads):
            for sysn in systems:
                xs, med = [], []
                for b in range(len(SIZE_BUCKET_LABELS)):
                    v = P999.get((sysn, wl, L, b))
                    if not v: continue
                    xs.append(b); med.append(np.median(v))
                if xs:
                    ax.plot(xs, med, "-o", ms=5, color=scol.get(sysn),
                            label=sysn)
            ax.set_yscale("log"); ax.set_title(f"L={L}")
            ax.set_xticks(X); ax.set_xticklabels(SIZE_BUCKET_LABELS,
                                                 rotation=45, ha="right")
            ax.grid(alpha=0.3)
        np.atleast_1d(axes)[0].set_ylabel("p99.9 normalized FCT")
        np.atleast_1d(axes)[0].legend(fontsize=8)
        fig.suptitle(f"{wl} -- cross-system overlay (dev scale)")
        fig.tight_layout()
        fig.savefig(figdir / f"fct_overlay_{wl}.png", dpi=140)
        plt.close(fig)

    # goodput vs load
    fig, axes = plt.subplots(1, len(workloads), figsize=(5*len(workloads), 4))
    for ax, wl in zip(np.atleast_1d(axes), workloads):
        for sysn in systems:
            xs = [L for L in loads if (sysn, wl, L) in GP]
            med = [np.median(GP[(sysn, wl, L)]) for L in xs]
            ax.plot(xs, med, "-o", label=sysn)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="offered")
        ax.set_xlabel("offered load L"); ax.set_title(wl)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("goodput / (N*R)")
    fig.suptitle("normalized goodput vs offered load (dev scale; censoring "
                 "depresses empirical points)")
    fig.tight_layout()
    fig.savefig(figdir / "goodput_vs_load.png", dpi=140)
    plt.close(fig)
    print("figures ->", figdir)

if __name__ == "__main__":
    main()
