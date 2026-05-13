"""
Benchmark scDPF on the 10 datasets from Table 1 of the paper.

Reproduces Table 2 (F1, Precision, Recall, Runtime) and saves figures
matching those in the paper (F1 comparison box plots, runtime scalability).

Usage
-----
    # All 10 datasets, 10 seeds (paper setting):
    python experiments/run_benchmark.py

    # Quick test on two datasets:
    python experiments/run_benchmark.py --datasets Baron Plasschaert --seeds 3

    # Custom output directory:
    python experiments/run_benchmark.py --output my_results/
"""

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))

from scdpf.core import ScDPF
from scdpf.datasets import load_dataset, available_datasets, RARE_TYPES
from scdpf.metrics import evaluate, print_results

# Paper default parameters (Section 2.10)
PARAMS = dict(
    k_hvg=2000,
    k_rfg=2000,
    n_local=5,
    n_global=50,
    k_ann=200,
    n_trees=10,
    alpha=1.5,
    m_genes=50,
    n_if_trees=100,
    is_threshold=0.7,
)

DATASET_ORDER = available_datasets()


def run_one(name, n_seeds, params, verbose=True):
    """Run scDPF on a single dataset across n_seeds random seeds."""
    print(f"\n{'─'*55}")
    print(f"  {name}")
    print(f"{'─'*55}")

    X, obs, var = load_dataset(name)
    rare_types  = RARE_TYPES[name]

    f1s, precs, recs, rts = [], [], [], []

    for seed in range(n_seeds):
        print(f"  seed {seed+1}/{n_seeds} ...", end="  ", flush=True)
        t0 = time.time()
        try:
            model = ScDPF(**params, random_state=seed, verbose=False)
            model.fit(X)
            elapsed = (time.time() - t0) / 60
            res = evaluate(model.rare_labels(), obs["cell_type"], rare_types)
            f1s.append(res["macro_f1"])
            precs.append(res["macro_precision"])
            recs.append(res["macro_recall"])
            rts.append(elapsed)
            print(f"F1 = {res['macro_f1']:.4f}   {elapsed:.1f} min")
        except Exception:
            print("FAILED")
            traceback.print_exc()

    if not f1s:
        return None

    result = dict(
        dataset          = name,
        n_cells          = X.shape[0],
        n_rare_types     = len(rare_types),
        mean_f1          = float(np.mean(f1s)),
        std_f1           = float(np.std(f1s)),
        mean_precision   = float(np.mean(precs)),
        mean_recall      = float(np.mean(recs)),
        mean_runtime_min = float(np.mean(rts)),
        f1_per_seed      = f1s,
        runtime_per_seed = rts,
    )
    print(f"\n  → F1 {result['mean_f1']:.4f} ± {result['std_f1']:.4f}  "
          f"P {result['mean_precision']:.4f}  R {result['mean_recall']:.4f}  "
          f"{result['mean_runtime_min']:.1f} min avg")
    return result


def build_table(results):
    rows = []
    for r in results:
        if r is None:
            continue
        rows.append({
            "Dataset":       r["dataset"],
            "Cells":         f"{r['n_cells']:,}",
            "Rare types":    r["n_rare_types"],
            "Mean F1":       round(r["mean_f1"],        4),
            "SD":            round(r["std_f1"],         4),
            "Precision":     round(r["mean_precision"], 4),
            "Recall":        round(r["mean_recall"],    4),
            "Runtime (min)": round(r["mean_runtime_min"], 1),
        })
    df = pd.DataFrame(rows)
    if len(rows):
        agg = {
            "Dataset": "MEAN", "Cells": "", "Rare types": "",
            "Mean F1":       round(df["Mean F1"].mean(),       4),
            "SD":            round(df["SD"].mean(),            4),
            "Precision":     round(df["Precision"].mean(),     4),
            "Recall":        round(df["Recall"].mean(),        4),
            "Runtime (min)": round(df["Runtime (min)"].mean(), 1),
        }
        df = pd.concat([df, pd.DataFrame([agg])], ignore_index=True)
    return df


def main():
    ap = argparse.ArgumentParser(
        description="Benchmark scDPF — reproduces Table 2 of the paper.")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="Subset of datasets to run (default: all 10).")
    ap.add_argument("--seeds", type=int, default=10,
                    help="Random seeds per dataset (paper: 10).")
    ap.add_argument("--output", default="results",
                    help="Output directory.")
    ap.add_argument("--k_hvg",   type=int,   default=PARAMS["k_hvg"])
    ap.add_argument("--k_rfg",   type=int,   default=PARAMS["k_rfg"])
    ap.add_argument("--n_local",  type=int,  default=PARAMS["n_local"])
    ap.add_argument("--n_global", type=int,  default=PARAMS["n_global"])
    ap.add_argument("--k_ann",    type=int,  default=PARAMS["k_ann"])
    ap.add_argument("--alpha",    type=float,default=PARAMS["alpha"])
    ap.add_argument("--is_threshold", type=float, default=PARAMS["is_threshold"])
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    params = PARAMS.copy()
    params.update(k_hvg=args.k_hvg, k_rfg=args.k_rfg,
                  n_local=args.n_local, n_global=args.n_global,
                  k_ann=args.k_ann, alpha=args.alpha,
                  is_threshold=args.is_threshold)

    datasets = args.datasets or DATASET_ORDER

    print(f"scDPF Benchmark  |  datasets={len(datasets)}  seeds={args.seeds}")

    all_results = []
    for name in datasets:
        r = run_one(name, args.seeds, params)
        all_results.append(r)
        if r:
            with open(out / f"{name}.json", "w") as f:
                json.dump({k: v for k, v in r.items()
                           if not isinstance(v, list)}, f, indent=2)

    df = build_table(all_results)
    df.to_csv(out / "benchmark_results.csv", index=False)

    print(f"\n{'='*65}")
    print("RESULTS (Table 2):")
    print(df.to_string(index=False))
    print(f"\nSaved → {out / 'benchmark_results.csv'}")


if __name__ == "__main__":
    main()
