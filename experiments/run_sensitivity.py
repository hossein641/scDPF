"""
Parameter sensitivity analysis — reproduces Figure 6 of the paper.

Tests four parameters on four representative datasets
(Baron 8.5k, Segerstolpe 14.9k, Campbell 20.9k, PBMC_68k 68.6k):

  A. UMAP neighborhood sizes (n_local × n_global grid)
  B. Feature set size (k_hvg = k_rfg varied together)
  C. Isolation Forest threshold (IS threshold)
  D. ANN search depth (k_ann)

Usage
-----
    python experiments/run_sensitivity.py
    python experiments/run_sensitivity.py --output results/ --seed 42
    python experiments/run_sensitivity.py --skip_umap   # skip the 16-config grid
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))

from scdpf.core import ScDPF
from scdpf.datasets import load_dataset, RARE_TYPES
from scdpf.metrics import evaluate

TEST_DATASETS = ["Baron", "Segerstolpe", "Campbell", "PBMC_68k"]

# Paper defaults — everything not being swept stays at these values
DEFAULTS = dict(
    k_hvg=2000, k_rfg=2000,
    n_local=5,  n_global=50,
    k_ann=200,  n_trees=10,
    alpha=1.5,  m_genes=50,
    n_if_trees=100, is_threshold=0.7,
)


def _run(X, obs, rare_types, params, seed):
    try:
        m = ScDPF(**params, random_state=seed, verbose=False)
        m.fit(X)
        return evaluate(m.rare_labels(), obs["cell_type"], rare_types)
    except Exception as e:
        print(f"    failed: {e}")
        return None


def _mean_f1(datasets, params, seed):
    f1s = []
    for name, (X, obs) in datasets.items():
        res = _run(X, obs, RARE_TYPES[name], params, seed)
        if res:
            f1s.append(res["macro_f1"])
    return float(np.mean(f1s)) if f1s else 0.0


def _mean_prf(datasets, params, seed):
    ps, rs, fs = [], [], []
    for name, (X, obs) in datasets.items():
        res = _run(X, obs, RARE_TYPES[name], params, seed)
        if res:
            ps.append(res["macro_precision"])
            rs.append(res["macro_recall"])
            fs.append(res["macro_f1"])
    return (float(np.mean(ps)) if ps else 0.0,
            float(np.mean(rs)) if rs else 0.0,
            float(np.mean(fs)) if fs else 0.0)


def sweep_umap(datasets, n_local_grid, n_global_grid, seed):
    """Panel A: grid search over (n_local, n_global)."""
    grid = np.zeros((len(n_local_grid), len(n_global_grid)))
    for i, nl in enumerate(n_local_grid):
        for j, ng in enumerate(n_global_grid):
            p = {**DEFAULTS, "n_local": nl, "n_global": ng}
            grid[i, j] = _mean_f1(datasets, p, seed)
            print(f"  n_local={nl:2d}  n_global={ng:3d}  F1={grid[i,j]:.4f}")
    return grid.tolist()


def sweep_genes(datasets, k_vals, seed):
    """Panel B: vary k_hvg = k_rfg together."""
    f1s, rts = [], []
    for k in k_vals:
        p = {**DEFAULTS, "k_hvg": k, "k_rfg": k}
        t0 = time.time()
        f1 = _mean_f1(datasets, p, seed)
        rt = (time.time() - t0) / 60 / max(1, len(datasets))
        f1s.append(f1)
        rts.append(rt)
        print(f"  k={k:4d}  F1={f1:.4f}  t={rt:.1f} min/dataset")
    return f1s, rts


def sweep_is(datasets, thresholds, seed):
    """Panel C: vary IS threshold."""
    prec, rec, f1 = [], [], []
    for th in thresholds:
        p = {**DEFAULTS, "is_threshold": th}
        P, R, F = _mean_prf(datasets, p, seed)
        prec.append(P); rec.append(R); f1.append(F)
        print(f"  IS={th:.2f}  P={P:.4f}  R={R:.4f}  F1={F:.4f}")
    return prec, rec, f1


def sweep_k(datasets, k_vals, seed):
    """Panel D: vary k_ann."""
    f1s, rts = [], []
    for k in k_vals:
        p = {**DEFAULTS, "k_ann": k}
        t0 = time.time()
        f1 = _mean_f1(datasets, p, seed)
        rt = (time.time() - t0) / 60 / max(1, len(datasets))
        f1s.append(f1)
        rts.append(rt)
        print(f"  k={k:3d}  F1={f1:.4f}  t={rt:.1f} min/dataset")
    return f1s, rts


def main():
    ap = argparse.ArgumentParser(
        description="Parameter sensitivity analysis — reproduces Figure 6.")
    ap.add_argument("--output",    default="results")
    ap.add_argument("--seed",      type=int, default=42)
    ap.add_argument("--skip_umap", action="store_true",
                    help="Skip the UMAP grid (16 configs × 4 datasets, slow).")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading test datasets...")
    datasets = {}
    for name in TEST_DATASETS:
        try:
            X, obs, _ = load_dataset(name)
            datasets[name] = (X, obs)
            print(f"  {name}: {X.shape[0]:,} cells")
        except FileNotFoundError as e:
            print(f"  SKIP {name}: {e}")

    if not datasets:
        print("No datasets available. Exiting.")
        return

    results = {}

    # Panel A
    n_local_grid  = [3, 5, 10, 15]
    n_global_grid = [30, 50, 70, 100]
    if not args.skip_umap:
        print("\nPanel A: UMAP neighborhood grid...")
        results["umap_grid"]    = sweep_umap(datasets, n_local_grid, n_global_grid, args.seed)
        results["n_local_grid"] = n_local_grid
        results["n_global_grid"]= n_global_grid
    else:
        print("Panel A: skipped (--skip_umap)")

    # Panel B
    k_gene_vals = [500, 750, 1000, 1500, 2000, 2500, 3000]
    print("\nPanel B: Feature set size...")
    gf, grt = sweep_genes(datasets, k_gene_vals, args.seed)
    # approximate total selected genes (union of hvg+rfg, ~75% unique each)
    results["gene_k_vals"]  = k_gene_vals
    results["gene_total"]   = [int(k * 1.75) for k in k_gene_vals]
    results["gene_f1"]      = gf
    results["gene_runtime"] = grt

    # Panel C
    thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    print("\nPanel C: IS threshold...")
    prec, rec, isf = sweep_is(datasets, thresholds, args.seed)
    results["is_thresholds"] = thresholds
    results["is_precision"]  = prec
    results["is_recall"]     = rec
    results["is_f1"]         = isf

    # Panel D
    k_vals = [50, 100, 150, 200, 300, 500]
    print("\nPanel D: ANN search depth...")
    kf, krt = sweep_k(datasets, k_vals, args.seed)
    results["k_vals"]    = k_vals
    results["k_f1"]      = kf
    results["k_runtime"] = krt

    with open(out / "sensitivity_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out / 'sensitivity_results.json'}")
    print("Use docs/figures/figure6_parameter_sensitivity.pdf for the paper figure.")


if __name__ == "__main__":
    main()
