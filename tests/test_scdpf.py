"""
Basic correctness tests for scDPF.

Run with:  pytest tests/
"""

import numpy as np
import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))


def make_data(n_abundant=400, n_rare=8, n_genes=300, seed=0):
    """
    Synthetic dataset: n_abundant background cells + n_rare cells with
    strong signal in the first 40 genes.  n_rare / (n_abundant + n_rare)
    must be below tau(n) for the rare cells to be flagged.
    """
    rng = np.random.default_rng(seed)
    X = rng.poisson(3.0, (n_abundant + n_rare, n_genes)).astype(float)
    X[:n_rare, :40] = rng.poisson(60.0, (n_rare, 40))
    return X, n_rare


class TestPreprocess:
    def test_gene_filtering(self):
        from scdpf.core import preprocess
        X = np.zeros((10, 5))
        X[:, 0] = 1      # gene 0 expressed in all cells
        X[0, 1] = 1      # gene 1 expressed in only 1 cell → filtered (min_cells=3)
        X[:3, 2] = 1     # gene 2 expressed in 3 cells → kept
        Xn, mask = preprocess(X, min_cells=3)
        assert Xn.shape[1] == 2   # genes 0 and 2 kept

    def test_output_nonnegative(self):
        from scdpf.core import preprocess
        rng = np.random.default_rng(1)
        X = rng.poisson(5, (50, 100)).astype(float)
        Xn, _ = preprocess(X)
        assert (Xn >= 0).all()


class TestTau:
    def test_thresholds(self):
        from scdpf.core import _tau
        assert _tau(1000)   == 0.02
        assert _tau(5000)   == 0.01
        assert _tau(50000)  == 0.005
        assert _tau(100000) == 0.005


class TestMetrics:
    def test_perfect_detection(self):
        from scdpf.metrics import evaluate
        n = 100
        pred  = np.full(n, -1, dtype=int)
        true  = np.full(n, "common", dtype=object)
        pred[:5]  = 0
        true[:5]  = "ionocyte"
        res = evaluate(pred, true, ["ionocyte"])
        assert res["macro_f1"] == pytest.approx(1.0)
        assert res["n_detected"] == 1

    def test_no_prediction(self):
        from scdpf.metrics import evaluate
        pred = np.full(50, -1, dtype=int)
        true = np.array(["a"] * 45 + ["rare"] * 5)
        res  = evaluate(pred, true, ["rare"])
        assert res["macro_f1"] == 0.0
        assert res["n_detected"] == 0

    def test_jaccard_threshold(self):
        from scdpf.metrics import _jaccard
        assert _jaccard([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)
        assert _jaccard([0, 1, 2], [3, 4, 5]) == pytest.approx(0.0)
        assert _jaccard([0, 1],    [1, 2])    == pytest.approx(1/3)


class TestScDPF:
    def test_fit_runs(self):
        from scdpf.core import ScDPF
        X, _ = make_data(seed=42)
        m = ScDPF(k_hvg=100, k_rfg=100, k_ann=50, n_trees=3,
                  n_if_trees=10, verbose=False, random_state=0)
        m.fit(X)
        assert m.labels_ is not None
        assert m.rare_clusters_ is not None
        assert len(m.labels_) == X.shape[0]

    def test_tau_determines_candidates(self):
        """Cells above the tau threshold should not be flagged as rare."""
        from scdpf.core import ScDPF, _tau
        X, n_rare = make_data(n_abundant=50, n_rare=5, n_genes=200, seed=1)
        n = X.shape[0]
        freq = n_rare / n
        tau  = _tau(n)
        # 5/55 = 9.1% >> tau=2% → should NOT be flagged
        assert freq > tau, "Test setup: rare cells should exceed tau"
        m = ScDPF(k_hvg=80, k_rfg=80, k_ann=30, n_trees=3,
                  n_if_trees=10, verbose=False, random_state=0)
        m.fit(X)
        # The injected group is above tau, so it should not appear in rare_clusters_
        injected_cluster = m.labels_[:n_rare]
        # It's OK if some rare cells land in the same cluster as abundant cells
        # The point is that f_k >= tau so the cluster is not in R
        for k in m.rare_clusters_:
            f_k = (m.labels_ == k).sum() / n
            assert f_k < tau, f"Cluster {k} frequency {f_k:.3f} exceeds tau {tau}"

    def test_masks_consistent(self):
        from scdpf.core import ScDPF
        X, _ = make_data(seed=7)
        m = ScDPF(k_hvg=100, k_rfg=100, k_ann=50, n_trees=3,
                  n_if_trees=10, verbose=False, random_state=0)
        m.fit(X)
        mask   = m.rare_mask()
        labels = m.rare_labels()
        assert mask.dtype == bool
        assert (labels[mask] >= 0).all()
        assert (labels[~mask] == -1).all()
