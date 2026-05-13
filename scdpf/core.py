"""
scDPF core algorithm.

Reference: Mohammadi et al., Computers in Biology and Medicine (2025)
           CIBM-D-26-01023

All equations referenced as (Eq N) correspond to the paper's Methods section.
Variable names match the paper: rho (density), delta (dist to higher density),
gamma (rho*delta), tau (rarity threshold), alpha (density relaxation), IS_k.
"""

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
import umap
from annoy import AnnoyIndex
import warnings

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Preprocessing  (Eq 1-2)
# ---------------------------------------------------------------------------

def preprocess(X, min_cells=3):
    """
    Quality control and log-normalisation.

    Genes expressed in fewer than min_cells cells are removed.
    Each cell is normalised by its size factor (Eq 1), then log2-transformed
    with a pseudocount of 1 (Eq 2).

    Parameters
    ----------
    X : array-like or scipy.sparse, shape (n_cells, n_genes)
        Raw count matrix.
    min_cells : int
        Minimum number of cells a gene must appear in.

    Returns
    -------
    X_norm : np.ndarray, shape (n_cells, n_genes_kept)
    gene_mask : np.ndarray of bool
        Which genes from the original matrix were retained.
    """
    if sp.issparse(X):
        X = X.toarray()
    X = np.array(X, dtype=np.float64)

    gene_mask = (X > 0).sum(axis=0) >= min_cells
    X = X[:, gene_mask]

    totals = X.sum(axis=1)                      # total counts per cell
    s = totals / np.median(totals)              # size factors  (Eq 1)
    X_norm = np.log2(X / s[:, None] + 1)       # log-normalise  (Eq 2)

    return X_norm, gene_mask


# ---------------------------------------------------------------------------
# Ensemble feature selection  (Eq 3-6)
# ---------------------------------------------------------------------------

def _highly_variable_genes(X_norm, k=2000):
    """
    Variance-to-mean dispersion for each gene (Eq 3).
    Returns indices of top-k genes by dispersion.
    """
    mu  = X_norm.mean(axis=0)
    var = X_norm.var(axis=0)
    d   = var / (mu + 0.01)          # d_j  (Eq 3)
    return np.argsort(d)[::-1][:k]


def _random_forest_genes(X_norm, k=2000, random_state=42):
    """
    Random Forest importance scores from preliminary cluster labels (Eq 4-5).
    Returns indices of top-k genes by importance.
    """
    n = X_norm.shape[0]

    # Quick initial clustering: PCA → kNN graph → connected components
    n_pcs = min(50, X_norm.shape[1] - 1)
    Z = PCA(n_components=n_pcs, random_state=random_state).fit_transform(X_norm)

    from sklearn.neighbors import kneighbors_graph
    A = kneighbors_graph(Z, n_neighbors=15, mode='connectivity', include_self=False)
    n_comp, labels = sp.csgraph.connected_components(A, directed=False)

    if n_comp > n / 10:
        n_clust = min(20, max(2, n // 100))
        labels  = MiniBatchKMeans(n_clusters=n_clust, random_state=random_state,
                                  n_init=3).fit_predict(Z)

    rf = RandomForestClassifier(n_estimators=500, max_depth=10,
                                n_jobs=-1, random_state=random_state)
    rf.fit(X_norm, labels)
    return np.argsort(rf.feature_importances_)[::-1][:k]


def select_features(X_norm, k_hvg=2000, k_rfg=2000, random_state=42):
    """
    Union of HVGs and RFGs (Eq 6): G_selected = HVG ∪ RFG.

    Returns
    -------
    idx : np.ndarray of int   — selected gene column indices
    X_sel : np.ndarray        — reduced expression matrix
    """
    hvg = _highly_variable_genes(X_norm, k_hvg)
    rfg = _random_forest_genes(X_norm, k_rfg, random_state)
    idx = np.union1d(hvg, rfg)
    return idx, X_norm[:, idx]


# ---------------------------------------------------------------------------
# Multi-resolution UMAP  (Eq 7-8)
# ---------------------------------------------------------------------------

def dual_umap(X_sel, n_local=5, n_global=50, random_state=42):
    """
    Two UMAP embeddings concatenated into a 4-dimensional representation.

    U_local   uses n_neighbors=n_local  to capture fine-grained isolation.
    U_global  uses n_neighbors=n_global to capture tissue-level context.
    U_combined = [U_local | U_global]   (Eq 8)
    """
    kwargs = dict(n_components=2, metric='euclidean',
                  min_dist=0.1, random_state=random_state)

    U_local  = umap.UMAP(n_neighbors=n_local,  **kwargs).fit_transform(X_sel)
    U_global = umap.UMAP(n_neighbors=n_global, **kwargs).fit_transform(X_sel)

    return np.concatenate([U_local, U_global], axis=1)   # shape (n, 4)


# ---------------------------------------------------------------------------
# Approximate nearest neighbour infrastructure  (Section 2.5)
# ---------------------------------------------------------------------------

def build_index(U, n_trees=10):
    """Build an Annoy index on the 4-dim embedding. O(n log n)."""
    idx = AnnoyIndex(U.shape[1], 'euclidean')
    for i, v in enumerate(U):
        idx.add_item(i, v.tolist())
    idx.build(n_trees)
    return idx


def query_knn(ann, U, k, search_k=None):
    """
    Retrieve k approximate nearest neighbours for every cell.
    search_k defaults to k * 10, matching the paper's search_k=2000 for k=200.

    Returns
    -------
    nbrs : (n, k) int32   — neighbour indices
    dsts : (n, k) float32 — Euclidean distances
    """
    if search_k is None:
        search_k = k * 10
    n = U.shape[0]
    nbrs = np.empty((n, k), dtype=np.int32)
    dsts = np.empty((n, k), dtype=np.float32)
    for i in range(n):
        nn, dd = ann.get_nns_by_item(i, k + 1, search_k=search_k,
                                      include_distances=True)
        nbrs[i] = nn[1:k+1]
        dsts[i] = dd[1:k+1]
    return nbrs, dsts


# ---------------------------------------------------------------------------
# Multi-scale density  (Eq 9-12)
# ---------------------------------------------------------------------------

def compute_rho(nbrs, dsts,
                percentiles=(5, 10, 15, 20, 25),
                weights=(0.3, 0.25, 0.20, 0.15, 0.10)):
    """
    Weighted multi-scale local density rho_i.

    Cutoff distances d_c^(l) are set to percentiles of the empirical
    kNN distance distribution (Eq 11).  Density at each scale is the
    count of neighbours within that cutoff (Eq 9), normalised by the
    maximum at that scale.  Final rho is the weighted sum (Eq 12).

    Returns
    -------
    rho : np.ndarray, shape (n,)
    """
    all_d = dsts.ravel()
    cutoffs = np.percentile(all_d, percentiles)   # Eq 11

    rho = np.zeros(len(dsts))
    for dc, w in zip(cutoffs, weights):
        counts = (dsts < dc).sum(axis=1).astype(float)   # Eq 9
        mx = counts.max()
        rho += w * (counts / mx if mx > 0 else counts)   # Eq 12

    return rho


# ---------------------------------------------------------------------------
# Distance to higher density  (Eq 13-16)
# ---------------------------------------------------------------------------

def compute_delta(rho, nbrs, dsts, ann, U, k_expand=1000):
    """
    delta_i = min distance to any cell with strictly higher density.

    Two-stage search: first within the k-NN set (Eq 14), then expand to
    k'=1000 neighbours if needed (Eq 15).  The global density maximum
    gets delta set to its maximum neighbour distance (Eq 16).
    """
    n = len(rho)
    delta = np.full(n, np.inf)

    for i in range(n):
        mask = rho[nbrs[i]] > rho[i]
        if mask.any():
            delta[i] = dsts[i][mask].min()           # Eq 14
        else:
            nn2, dd2 = ann.get_nns_by_item(
                i, k_expand + 1, search_k=k_expand * 5,
                include_distances=True)
            nn2, dd2 = np.array(nn2[1:]), np.array(dd2[1:])
            mask2 = rho[nn2] > rho[i]
            if mask2.any():
                delta[i] = dd2[mask2].min()           # Eq 15

    # Global density maximum: delta = max distance to any neighbour (Eq 16)
    top = int(np.argmax(rho))
    _, dd_top = ann.get_nns_by_item(top, k_expand + 1,
                                     search_k=k_expand * 5,
                                     include_distances=True)
    delta[top] = max(dd_top[1:]) if len(dd_top) > 1 else 0.0

    return delta


# ---------------------------------------------------------------------------
# Cluster centre detection  (Eq 17-21)
# ---------------------------------------------------------------------------

def find_centres(rho, delta, sigma=5):
    """
    gamma_i = rho_i * delta_i  (Eq 17).

    Sort gamma descending, smooth with Gaussian (Eq 18), find elbow
    via maximum absolute second derivative (Eq 19-21).

    Returns
    -------
    centres : np.ndarray of int   — cell indices of cluster centres
    gamma   : np.ndarray          — gamma values for all cells
    """
    gamma  = rho * delta                              # Eq 17
    order  = np.argsort(gamma)[::-1]
    g_sort = gamma[order].astype(float)
    g_sm   = gaussian_filter1d(g_sort, sigma=sigma)  # Eq 18

    d1   = np.diff(g_sm)                             # Eq 19
    d2   = np.diff(d1)                               # Eq 20
    elbow = int(np.argmax(np.abs(d2))) + 1 if len(d2) else 1
    elbow = max(2, elbow)                             # at least 2 clusters

    centres = order[:elbow]                           # Eq 21
    return centres, gamma


# ---------------------------------------------------------------------------
# Cluster assignment  (Eq 22)
# ---------------------------------------------------------------------------

def assign_labels(rho, nbrs, dsts, ann, U, centres, k_expand=1000):
    """
    Each non-centre cell follows its nearest higher-density neighbour (Eq 22).
    Single pass in decreasing density order guarantees consistency.

    Returns
    -------
    labels : np.ndarray of int, shape (n,)
    """
    n = len(rho)
    labels = np.full(n, -1, dtype=int)
    for cid, ci in enumerate(centres):
        labels[ci] = cid

    for i in np.argsort(rho)[::-1]:
        if labels[i] >= 0:
            continue
        mask = rho[nbrs[i]] > rho[i]
        if mask.any():
            j = nbrs[i][mask][np.argmin(dsts[i][mask])]
        else:
            nn2, dd2 = ann.get_nns_by_item(
                i, k_expand + 1, search_k=k_expand * 5,
                include_distances=True)
            nn2, dd2 = np.array(nn2[1:]), np.array(dd2[1:])
            mask2 = rho[nn2] > rho[i]
            j = nn2[mask2][np.argmin(dd2[mask2])] if mask2.any() else i
        labels[i] = labels[j] if labels[j] >= 0 else 0

    return labels


# ---------------------------------------------------------------------------
# Candidate rare cluster identification  (Eq 23-28)
# ---------------------------------------------------------------------------

def _tau(n):
    """Adaptive rarity threshold tau(n)  (Eq 25)."""
    if n < 5000:
        return 0.02
    elif n < 50000:
        return 0.01
    return 0.005


def candidate_rare(labels, rho, alpha=1.5):
    """
    Size and density filtering to identify candidate rare clusters (Eq 23-28).

    A cluster k is a candidate if:
      f_k < tau(n)                      (Eq 24, 25)
      rho_bar_k < alpha * rho_median    (Eq 26, 27, 28)

    Returns
    -------
    R : set of int   — candidate rare cluster ids
    stats : dict     — per-cluster statistics
    tau : float      — threshold used
    """
    n   = len(labels)
    tau = _tau(n)
    uq  = np.unique(labels)

    stats = {}
    for k in uq:
        m         = labels == k
        N_k       = m.sum()
        f_k       = N_k / n
        rho_bar_k = rho[m].mean()
        stats[k]  = dict(N_k=N_k, f_k=f_k, rho_bar_k=rho_bar_k)

    rho_median = np.median([v['rho_bar_k'] for v in stats.values()])

    R = {k for k, v in stats.items()
         if v['f_k'] < tau and v['rho_bar_k'] < alpha * rho_median}

    return R, stats, tau


# ---------------------------------------------------------------------------
# Isolation Forest validation  (Eq 29-32)
# ---------------------------------------------------------------------------

def validate_clusters(X_sel, labels, R,
                      m_genes=50, n_trees=100,
                      threshold=0.7, random_state=42):
    """
    For each candidate cluster k in R:
      1. Select top m_genes by median expression difference (Eq 29).
      2. Train IsolationForest on all n cells with those features (Eq 30-31).
      3. Compute Independence Score IS_k (Eq 32).
      4. Accept if IS_k > threshold.

    Returns
    -------
    R_val : set of int   — validated rare cluster ids
    IS    : dict         — {k: IS_k}
    """
    n     = X_sel.shape[0]
    R_val = set()
    IS    = {}

    for k in R:
        I_k   = np.where(labels == k)[0]
        I_kc  = np.where(labels != k)[0]
        N_k   = len(I_k)
        if N_k == 0:
            continue

        # Cluster-specific genes  (Eq 29)
        med_in  = np.median(X_sel[I_k],  axis=0)
        med_out = np.median(X_sel[I_kc], axis=0)
        top     = np.argsort(np.abs(med_in - med_out))[::-1][:m_genes]

        # Anomaly scores across all cells  (Eq 30-31)
        iso     = IsolationForest(n_estimators=n_trees, contamination='auto',
                                  random_state=random_state)
        iso.fit(X_sel[:, top])
        scores  = -iso.score_samples(X_sel[:, top])   # higher = more anomalous

        # Independence Score  (Eq 32)
        T_k     = set(np.argsort(scores)[::-1][:N_k])
        IS_k    = len(T_k & set(I_k.tolist())) / N_k
        IS[k]   = IS_k

        if IS_k > threshold:
            R_val.add(k)

    return R_val, IS


# ---------------------------------------------------------------------------
# ScDPF class
# ---------------------------------------------------------------------------

class ScDPF:
    """
    Single-cell Density Peak Finding.

    Integrates multi-resolution manifold learning with adaptive density peak
    finding to identify rare cell populations in scRNA-seq data while
    maintaining O(n log n) computational complexity.

    Parameters
    ----------
    k_hvg : int           Highly variable genes to select (default 2000).
    k_rfg : int           Random Forest discriminative genes (default 2000).
    n_local : int         UMAP local n_neighbors (default 5).
    n_global : int        UMAP global n_neighbors (default 50).
    k_ann : int           ANN neighbours for density (default 200).
    n_trees : int         Annoy trees (default 10).
    alpha : float         Density relaxation factor alpha (default 1.5).
    m_genes : int         Cluster-specific genes for validation (default 50).
    n_if_trees : int      Isolation Forest trees (default 100).
    is_threshold : float  Independence Score cutoff (default 0.7).
    random_state : int    Random seed (default 42).
    verbose : bool        Print progress (default True).
    """

    def __init__(self,
                 k_hvg=2000, k_rfg=2000,
                 n_local=5, n_global=50,
                 k_ann=200, n_trees=10,
                 alpha=1.5,
                 m_genes=50, n_if_trees=100, is_threshold=0.7,
                 random_state=42, verbose=True):

        self.k_hvg        = k_hvg
        self.k_rfg        = k_rfg
        self.n_local      = n_local
        self.n_global     = n_global
        self.k_ann        = k_ann
        self.n_trees      = n_trees
        self.alpha        = alpha
        self.m_genes      = m_genes
        self.n_if_trees   = n_if_trees
        self.is_threshold = is_threshold
        self.random_state = random_state
        self.verbose      = verbose

        # Populated by fit()
        self.labels_         = None   # cluster assignment for every cell
        self.rare_clusters_  = None   # validated rare cluster ids (set)
        self.is_scores_      = None   # IS_k per candidate cluster
        self.rho_            = None   # density per cell
        self.delta_          = None   # distance to higher density
        self.gamma_          = None   # rho * delta
        self.U_              = None   # 4-dim UMAP embedding
        self.X_sel_          = None   # selected gene expression matrix
        self.gene_idx_       = None   # which genes were selected

    def _log(self, msg):
        if self.verbose:
            print(f"[scDPF] {msg}", flush=True)

    def fit(self, X):
        """
        Run the full pipeline on raw count matrix X.

        Parameters
        ----------
        X : array-like or scipy.sparse, shape (n_cells, n_genes)
            Raw counts (not log-normalised).

        Returns
        -------
        self
        """
        self._log("Step 1: Preprocessing...")
        X_norm, _ = preprocess(X)
        n, g      = X_norm.shape
        self._log(f"  {n:,} cells × {g:,} genes after QC")

        self._log("Step 2: Feature selection (HVG + RFG)...")
        idx, X_sel = select_features(X_norm, self.k_hvg, self.k_rfg,
                                      self.random_state)
        self._log(f"  {len(idx):,} genes selected")
        self.gene_idx_ = idx
        self.X_sel_    = X_sel

        self._log("Step 3: Dual-scale UMAP embedding "
                  f"(local={self.n_local}, global={self.n_global})...")
        U = dual_umap(X_sel, self.n_local, self.n_global, self.random_state)
        self.U_ = U

        self._log(f"Step 4: Building Annoy index ({self.n_trees} trees)...")
        ann = build_index(U, self.n_trees)

        self._log(f"Step 5: Querying {self.k_ann} nearest neighbours per cell...")
        nbrs, dsts = query_knn(ann, U, self.k_ann)

        self._log("Step 6: Multi-scale density estimation...")
        rho = compute_rho(nbrs, dsts)
        self.rho_ = rho

        self._log("Step 7: Computing delta (distance to higher density)...")
        delta = compute_delta(rho, nbrs, dsts, ann, U)
        self.delta_ = delta

        self._log("Step 8: Detecting cluster centres via elbow on gamma curve...")
        centres, gamma = find_centres(rho, delta)
        self.gamma_ = gamma
        self._log(f"  K = {len(centres)} cluster centres")

        self._log("Step 9: Assigning cells to clusters...")
        labels = assign_labels(rho, nbrs, dsts, ann, U, centres)
        self.labels_ = labels

        self._log("Step 10: Identifying candidate rare clusters...")
        R, stats, tau = candidate_rare(labels, rho, self.alpha)
        self._log(f"  tau(n={n}) = {tau:.4f}  →  {len(R)} candidate(s)")

        self._log("Step 11: Isolation Forest validation...")
        R_val, IS = validate_clusters(
            X_sel, labels, R,
            m_genes=self.m_genes, n_trees=self.n_if_trees,
            threshold=self.is_threshold, random_state=self.random_state)

        self.rare_clusters_ = R_val
        self.is_scores_     = IS

        self._log(f"\nResult: {len(R_val)} validated rare cluster(s)")
        for k in sorted(R_val):
            nc   = (labels == k).sum()
            freq = nc / n * 100
            self._log(f"  cluster {k}: {nc} cells ({freq:.2f}%)  IS={IS[k]:.3f}")

        return self

    def rare_mask(self):
        """Boolean array, True for cells assigned to a validated rare cluster."""
        if self.labels_ is None:
            raise RuntimeError("Call fit() first.")
        return np.isin(self.labels_, list(self.rare_clusters_))

    def rare_labels(self):
        """
        Integer labels: cluster id for rare cells, -1 for non-rare cells.
        Used by the evaluation protocol in metrics.py.
        """
        out = np.full(len(self.labels_), -1, dtype=int)
        for k in self.rare_clusters_:
            out[self.labels_ == k] = k
        return out
