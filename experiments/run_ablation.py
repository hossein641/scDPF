"""
Ablation study — reproduces Table 3 and Figure 10 of the paper.

Five configurations evaluated across all 10 datasets, 10 seeds each:
  1. Full scDPF (baseline)
  2. Single-scale UMAP  (n_neighbors=15, 2-dim instead of 4-dim)
  3. HVG-only feature selection  (no Random Forest genes)
  4. No Isolation Forest validation  (all candidates accepted)
  5. Exact KNN  (sklearn BallTree instead of Annoy)

Usage
-----
    python experiments/run_ablation.py
    python experiments/run_ablation.py --datasets Baron Plasschaert --seeds 3
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))

from scdpf.core import (ScDPF, preprocess, select_features,
                         _highly_variable_genes, dual_umap,
                         build_index, query_knn,
                         compute_rho, compute_delta,
                         find_centres, assign_labels,
                         candidate_rare, validate_clusters)
from scdpf.datasets import load_dataset, available_datasets, RARE_TYPES
from scdpf.metrics import evaluate

DATASETS = available_datasets()


# ---------------------------------------------------------------------------
# Configuration runners
# ---------------------------------------------------------------------------

def _full(X, obs, rare_types, seed):
    model = ScDPF(random_state=seed, verbose=False)
    model.fit(X)
    return evaluate(model.rare_labels(), obs["cell_type"], rare_types)["macro_f1"]


def _single_umap(X, obs, rare_types, seed, n_neighbors=15):
    """Single-scale 2-dim UMAP instead of the dual-scale 4-dim embedding."""
    import umap as umap_lib
    X_norm, _ = preprocess(X)
    _, X_sel  = select_features(X_norm, random_state=seed)
    U = umap_lib.UMAP(n_components=2, n_neighbors=n_neighbors,
                       metric="euclidean", min_dist=0.1,
                       random_state=seed).fit_transform(X_sel)
    ann  = build_index(U)
    nb, ds = query_knn(ann, U, 200)
    rho  = compute_rho(nb, ds)
    dlt  = compute_delta(rho, nb, ds, ann, U)
    ctrs, _ = find_centres(rho, dlt)
    lbl  = assign_labels(rho, nb, ds, ann, U, ctrs)
    R, *_ = candidate_rare(lbl, rho)
    R_v, _ = validate_clusters(X_sel, lbl, R, random_state=seed)
    out = np.full(len(lbl), -1, dtype=int)
    for k in R_v:
        out[lbl == k] = k
    return evaluate(out, obs["cell_type"], rare_types)["macro_f1"]


def _hvg_only(X, obs, rare_types, seed):
    """HVG-only: skip Random Forest gene selection."""
    X_norm, _ = preprocess(X)
    idx  = _highly_variable_genes(X_norm, 2000)
    X_sel = X_norm[:, idx]
    U    = dual_umap(X_sel, random_state=seed)
    ann  = build_index(U)
    nb, ds = query_knn(ann, U, 200)
    rho  = compute_rho(nb, ds)
    dlt  = compute_delta(rho, nb, ds, ann, U)
    ctrs, _ = find_centres(rho, dlt)
    lbl  = assign_labels(rho, nb, ds, ann, U, ctrs)
    R, *_ = candidate_rare(lbl, rho)
    R_v, _ = validate_clusters(X_sel, lbl, R, random_state=seed)
    out = np.full(len(lbl), -1, dtype=int)
    for k in R_v:
        out[lbl == k] = k
    return evaluate(out, obs["cell_type"], rare_types)["macro_f1"]


def _no_if(X, obs, rare_types, seed):
    """No Isolation Forest: accept all candidate rare clusters."""
    X_norm, _ = preprocess(X)
    _, X_sel  = select_features(X_norm, random_state=seed)
    U    = dual_umap(X_sel, random_state=seed)
    ann  = build_index(U)
    nb, ds = query_knn(ann, U, 200)
    rho  = compute_rho(nb, ds)
    dlt  = compute_delta(rho, nb, ds, ann, U)
    ctrs, _ = find_centres(rho, dlt)
    lbl  = assign_labels(rho, nb, ds, ann, U, ctrs)
    R, *_ = candidate_rare(lbl, rho)
    out  = np.full(len(lbl), -1, dtype=int)
    for k in R:
        out[lbl == k] = k
    return evaluate(out, obs["cell_type"], rare_types)["macro_f1"]


def _exact_knn(X, obs, rare_types, seed):
    """Exact KNN via sklearn BallTree instead of Annoy."""
    from sklearn.neighbors import BallTree
    X_norm, _ = preprocess(X)
    _, X_sel  = select_features(X_norm, random_state=seed)
    U    = dual_umap(X_sel, random_state=seed)
    tree = BallTree(U, metric="euclidean")
    ds, nb = tree.query(U, k=201)
    nb, ds = nb[:, 1:].astype(np.int32), ds[:, 1:].astype(np.float32)
    # Still use Annoy index for delta computation (expand search)
    ann  = build_index(U)
    rho  = compute_rho(nb, ds)
    dlt  = compute_delta(rho, nb, ds, ann, U)
    ctrs, _ = find_centres(rho, dlt)
    lbl  = assign_labels(rho, nb, ds, ann, U, ctrs)
    R, *_ = candidate_rare(lbl, rho)
    R_v, _ = validate_clusters(X_sel, lbl, R, random_state=seed)
    out  = np.full(len(lbl), -1, dtype=int)
    for k in R_v:
        out[lbl == k] = k
    return evaluate(out, obs["cell_type"], rare_types)["macro_f1"]


CONFIGS = [
    ("Full scDPF",             _full),
    ("Single-scale UMAP",      _single_umap),
    ("HVG-only (no RFG)",      _hvg_only),
    ("No Isolation Forest",    _no_if),
    ("Exact KNN (no Annoy)",   _exact_knn),
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Ablation study — reproduces Table 3 and Figure 10.")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--seeds",    type=int, default=10)
    ap.add_argument("--output",   default="results")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    datasets = args.datasets or DATASETS
    all_f1s  = {cfg: [] for cfg, _ in CONFIGS}

    for name in datasets:
        print(f"\n{'─'*55}\n  {name}\n{'─'*55}")
        try:
            X, obs, _ = load_dataset(name)
            rt        = RARE_TYPES[name]
        except FileNotFoundError as e:
            print(f"  SKIP: {e}")
            continue

        for cfg, fn in CONFIGS:
            f1s = []
            for seed in range(args.seeds):
                try:
                    f1 = fn(X, obs, rt, seed)
                    f1s.append(f1)
                except Exception as e:
                    print(f"  {cfg} seed={seed} FAILED: {e}")
                    f1s.append(0.0)
            all_f1s[cfg].extend(f1s)
            print(f"  {cfg:<30} F1 = {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")

    # Summary table
    baseline = all_f1s["Full scDPF"]
    rows = []
    print(f"\n{'='*65}")
    print("ABLATION RESULTS (Table 3):")
    print(f"{'Configuration':<32} {'Mean F1':>8} {'SD':>7} {'ΔF1':>8} {'p-value':>10}")
    print("─" * 65)
    for cfg, _ in CONFIGS:
        f1s    = all_f1s[cfg]
        mean   = np.mean(f1s)
        std    = np.std(f1s)
        delta  = (mean - np.mean(baseline)) / np.mean(baseline) * 100
        if cfg == "Full scDPF":
            pval, pstr = None, "—"
        else:
            _, pval = stats.ttest_rel(
                baseline[:len(f1s)], f1s[:len(baseline)])
            pstr = f"{pval:.4f}"
        rows.append(dict(Configuration=cfg, Mean_F1=round(mean, 4),
                         SD=round(std, 4), Delta_pct=round(delta, 1),
                         p_value=pstr))
        print(f"  {cfg:<30} {mean:>8.4f} {std:>7.4f} "
              f"{delta:>+7.1f}%  {pstr:>10}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "ablation_results.csv", index=False)
    print(f"\nSaved → {out / 'ablation_results.csv'}")


if __name__ == "__main__":
    main()
