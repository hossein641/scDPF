"""
Evaluation metrics — Section 2.10 of the paper.

Protocol:
  - F1 at the rare-TYPE level (not per-cell)
  - Cluster-to-type matching via greedy maximum-overlap bipartite strategy
    using Jaccard index J(c, r) = |c ∩ r| / |c ∪ r|
  - Predicted clusters with max Jaccard < 0.10 counted as false positives
  - Metrics macro-averaged over rare types, then across datasets
  - Detection success: Recall >= 0.30
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def _jaccard(a, b):
    a, b   = set(a), set(b)
    inter  = len(a & b)
    union  = len(a | b)
    return inter / union if union else 0.0


def _prf(c_cells, r_cells):
    """Per-type Precision, Recall, F1 for matched pair (c, r)."""
    c, r   = set(c_cells), set(r_cells)
    inter  = len(c & r)
    P      = inter / len(c) if c else 0.0
    R      = inter / len(r) if r else 0.0
    F1     = 2 * P * R / (P + R) if (P + R) else 0.0
    return P, R, F1


def evaluate(pred_labels, true_labels, rare_types,
             jaccard_min=0.10, recall_min=0.30):
    """
    Evaluate rare cell detection against ground-truth annotations.

    Parameters
    ----------
    pred_labels : array-like, shape (n,)
        Output of ScDPF.rare_labels(): -1 for non-rare, >=0 for rare cluster.
    true_labels : array-like, shape (n,)
        Cell type strings or integer codes.
    rare_types : list
        Values in true_labels that are considered rare populations.
    jaccard_min : float
        Minimum Jaccard index to count a match (default 0.10).
    recall_min : float
        Minimum recall to consider a rare type "successfully detected" (0.30).

    Returns
    -------
    dict with:
        macro_f1, macro_precision, macro_recall  — overall scores
        per_type                                  — list of per-type dicts
        n_detected, n_types                       — detection counts
    """
    pred = np.asarray(pred_labels)
    true = np.asarray(true_labels)

    # Ground-truth cell sets per rare type
    gt = {}
    for rt in rare_types:
        mask = np.array([str(c) == str(rt) or c == rt for c in true])
        if mask.sum():
            gt[rt] = set(np.where(mask)[0])

    if not gt:
        return dict(macro_f1=0.0, macro_precision=0.0, macro_recall=0.0,
                    per_type=[], n_detected=0, n_types=0)

    # Predicted rare cluster cell sets
    pred_sets = {}
    for k in np.unique(pred):
        if k >= 0:
            pred_sets[k] = set(np.where(pred == k)[0])

    if not pred_sets:
        per = [dict(type=rt, precision=0.0, recall=0.0, f1=0.0,
                    jaccard=0.0, detected=False) for rt in gt]
        return dict(macro_f1=0.0, macro_precision=0.0, macro_recall=0.0,
                    per_type=per, n_detected=0, n_types=len(gt))

    # Jaccard matrix: rows = ground-truth types, cols = predicted clusters
    gt_list   = list(gt.keys())
    pred_list = list(pred_sets.keys())
    J = np.zeros((len(gt_list), len(pred_list)))
    for i, rt in enumerate(gt_list):
        for j, k in enumerate(pred_list):
            J[i, j] = _jaccard(gt[rt], pred_sets[k])

    # Hungarian assignment (maximise total Jaccard)
    row_idx, col_idx = linear_sum_assignment(-J)

    per_type = []
    matched_gt = set()
    for ri, ci in zip(row_idx, col_idx):
        rt, k  = gt_list[ri], pred_list[ci]
        j_val  = J[ri, ci]
        matched_gt.add(rt)
        if j_val >= jaccard_min:
            P, R, F = _prf(pred_sets[k], gt[rt])
        else:
            P = R = F = 0.0
        per_type.append(dict(type=rt, precision=P, recall=R, f1=F,
                             jaccard=j_val, detected=R >= recall_min))

    for rt in gt_list:
        if rt not in matched_gt:
            per_type.append(dict(type=rt, precision=0.0, recall=0.0, f1=0.0,
                                 jaccard=0.0, detected=False))

    macro_f1  = float(np.mean([d["f1"]        for d in per_type]))
    macro_P   = float(np.mean([d["precision"] for d in per_type]))
    macro_R   = float(np.mean([d["recall"]    for d in per_type]))

    return dict(
        macro_f1        = macro_f1,
        macro_precision = macro_P,
        macro_recall    = macro_R,
        per_type        = per_type,
        n_detected      = sum(1 for d in per_type if d["detected"]),
        n_types         = len(gt),
    )


def print_results(res, title=""):
    """Print a summary of evaluate() output."""
    if title:
        print(f"\n{'='*55}")
        print(f"  {title}")
        print(f"{'='*55}")
    print(f"  F1        {res['macro_f1']:.4f}")
    print(f"  Precision {res['macro_precision']:.4f}")
    print(f"  Recall    {res['macro_recall']:.4f}")
    print(f"  Detected  {res['n_detected']}/{res['n_types']} "
          f"(recall >= 0.30)")
    print("  Per type:")
    for d in res["per_type"]:
        mark = "✓" if d["detected"] else "✗"
        print(f"    {mark} {d['type']:<38} "
              f"P={d['precision']:.3f}  R={d['recall']:.3f}  F1={d['f1']:.3f}")
