"""
Dataset loaders for the 10 scDPF benchmark datasets.

Each loader returns (X, obs, var) where:
  X   : raw count matrix, shape (n_cells, n_genes)
  obs : dict — at minimum 'cell_type' (str array) and 'is_rare' (bool array)
  var : dict — at minimum 'gene_name' (str array)

Expected directory layout under data/:
  data/<DatasetName>/<DatasetName>.h5ad

Rare cell type definitions are taken directly from the paper (Table 1 and
Section 3.3).  Partial string matching is used so that annotation style
differences across versions of the same dataset do not cause misses.
"""

import numpy as np
import scipy.sparse as sp
from pathlib import Path

# Two levels up from this file → repo root → data/
DATA_ROOT = Path(__file__).parents[1] / "data"


# ---------------------------------------------------------------------------
# Rare cell types per dataset  (from paper Table 1 and Section 3.3)
# ---------------------------------------------------------------------------

RARE_TYPES = {
    # Zhang et al. 2021, GSE152938 — benign tissue
    "Zhang_ccRCC_benign": [
        "Mast cell",
        "Plasmacytoid dendritic cell",
    ],
    # Montoro et al. 2018, GSE103354 — mouse trachea
    "Montoro": [
        "Ionocyte",
        "Tuft cell",
    ],
    # Baron et al. 2016, GSE84133 — human pancreas
    # Paper: epsilon cells (0.16%), Schwann cells (0.18%), mast cells (0.33%), T cells
    "Baron": [
        "Epsilon cell",
        "Schwann cell",
        "Mast cell",
        "T cell",
    ],
    # Segerstolpe et al. 2016, E-MTAB-5061 — human pancreas
    # Paper: epsilon cells (0.22%), gamma cells (0.35%), delta cells (0.54%)
    "Segerstolpe": [
        "Epsilon cell",
        "Gamma cell",
        "Delta cell",
    ],
    # Campbell et al. 2017, GSE93374 — mouse hypothalamus (7 rare subtypes)
    # Paper lists: oligodendrocytes (0.87%), fibroblasts (0.63%), astrocytes (0.50%),
    #              mural cells (0.11%) — remaining 3 are the smallest populations
    "Campbell": [
        "Oligodendrocyte",
        "Fibroblast",
        "Astrocyte",
        "Mural cell",
        "Ependymal cell",
        "Macrophage",
        "Neuronal cell",
    ],
    # Zhang et al. 2021, GSE152938 — tumor tissue
    # Paper: CD4+ effector T (0.35%), CD1C+ DC (0.29%), mast cells (0.26%), pDC
    "Zhang_ccRCC_tumor": [
        "CD4 effector T",
        "CD1C+ DC",
        "Mast cell",
        "Plasmacytoid dendritic cell",
    ],
    # Xin et al. 2016, GSE81608 — human pancreas
    # Paper: alpha cell subtypes (0.18%), gamma cells (0.31%), delta cells (0.41%)
    "Xin": [
        "Alpha cell",
        "Gamma cell",
        "Delta cell",
    ],
    # Plasschaert et al. 2018, GSE102580 — mouse trachea
    # Paper: ionocytes (0.14%), tuft cells (0.23%), neuroendocrine (0.38%), rare basal (0.62%)
    "Plasschaert": [
        "Ionocyte",
        "Tuft cell",
        "Neuroendocrine cell",
        "Rare basal",
    ],
    # Zheng et al. 2017 / 10x Genomics — 68k PBMCs
    # Paper: pDC (0.12%), CD34+ progenitor, megakaryocyte, dendritic cell (up to 0.48%)
    "PBMC_68k": [
        "Plasmacytoid dendritic cell",
        "CD34+ progenitor",
        "Megakaryocyte",
        "Dendritic cell",
    ],
    # Hao et al. 2021, GSE164378 — T cell subset
    # Paper: 5 rare types, frequencies 0.07%–0.65%
    "Hao_Tcells": [
        "MAIT cell",
        "gdT cell",
        "NKT cell",
        "Regulatory T cell",
        "Cycling T cell",
    ],
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_h5ad(path):
    import anndata
    ad  = anndata.read_h5ad(path)
    X   = ad.X
    if not sp.issparse(X):
        X = np.array(X)

    # Cell type — try common column names used by different annotation tools
    for col in ("cell_type", "celltype", "CellType", "cell.type",
                "annotation", "label", "cluster"):
        if col in ad.obs.columns:
            ct = np.array(ad.obs[col].astype(str))
            break
    else:
        ct = np.array(["unknown"] * ad.n_obs)

    obs = {c: np.array(ad.obs[c]) for c in ad.obs.columns}
    obs["cell_type"] = ct
    var = {"gene_name": np.array(ad.var_names)}
    return X, obs, var


def _load_10x_mtx(directory):
    from scipy.io import mmread
    mtx  = directory / "matrix.mtx"
    bars = directory / "barcodes.tsv"
    feat = (directory / "features.tsv"
            if (directory / "features.tsv").exists()
            else directory / "genes.tsv")
    X        = mmread(mtx).T.tocsr()
    barcodes = np.loadtxt(bars, dtype=str)
    genes    = np.loadtxt(feat, dtype=str,
                          usecols=1 if "features" in feat.name else 0)
    obs = {"barcode": barcodes, "cell_type": np.array(["unknown"] * X.shape[0])}
    var = {"gene_name": genes}
    return X, obs, var


def _load_h5_10x(path):
    import h5py
    with h5py.File(path, "r") as f:
        if "matrix" in f:
            g = f["matrix"]
            X = sp.csc_matrix(
                (g["data"][:], g["indices"][:], g["indptr"][:]),
                shape=tuple(g["shape"][:])
            ).T.tocsr()
            bars  = np.array([b.decode() for b in g["barcodes"][:]])
            genes = np.array([n.decode() for n in g["features"]["name"][:]])
        else:
            key = list(f.keys())[0]
            g   = f[key]
            X   = sp.csc_matrix(
                (g["data"][:], g["indices"][:], g["indptr"][:]),
                shape=tuple(g["shape"][:])
            ).T.tocsr()
            bars  = np.array([b.decode() for b in g["barcodes"][:]])
            genes = np.array([n.decode() for n in g["gene_names"][:]])
    obs = {"barcode": bars, "cell_type": np.array(["unknown"] * X.shape[0])}
    var = {"gene_name": genes}
    return X, obs, var


def _mark_rare(obs, dataset_name):
    """
    Add obs['is_rare'] using partial case-insensitive string matching against
    RARE_TYPES[dataset_name].  This tolerates annotation style differences
    (e.g. "ionocyte" vs "Ionocyte" vs "CFTR-rich ionocyte").
    """
    rare_types = RARE_TYPES.get(dataset_name, [])
    ct = obs["cell_type"]
    is_rare = np.zeros(len(ct), dtype=bool)
    for rt in rare_types:
        rt_lc = rt.lower()
        for i, c in enumerate(ct):
            if rt_lc in str(c).lower():
                is_rare[i] = True
    obs["is_rare"] = is_rare
    return obs


def _not_found(name, primary_path, source_url, note=""):
    msg = (
        f"\nDataset '{name}' not found.\n"
        f"Expected: {primary_path}\n"
        f"Download: {source_url}\n"
    )
    if note:
        msg += note + "\n"
    msg += "See data/README.md for detailed instructions.\n"
    raise FileNotFoundError(msg)


# ---------------------------------------------------------------------------
# Per-dataset loaders
# ---------------------------------------------------------------------------

def _load(name, candidates, source_url, note=""):
    """Try each candidate path; load h5ad from the first that exists."""
    for p in candidates:
        p = Path(p)
        if p.exists() and p.suffix == ".h5ad":
            X, obs, var = _load_h5ad(p)
            obs = _mark_rare(obs, name)
            return X, obs, var
        if p.exists() and p.is_dir():
            # 10x MEX directory
            X, obs, var = _load_10x_mtx(p)
            obs = _mark_rare(obs, name)
            return X, obs, var
        if p.exists() and p.suffix in (".h5",):
            X, obs, var = _load_h5_10x(p)
            obs = _mark_rare(obs, name)
            return X, obs, var
    _not_found(name, candidates[0], source_url, note)


def load_zhang_ccrcc_benign():
    """Zhang et al. 2021. Clear cell renal carcinoma, benign. 6,046 cells."""
    d = DATA_ROOT / "Zhang_ccRCC_benign"
    return _load("Zhang_ccRCC_benign",
                 [d / "Zhang_ccRCC_benign.h5ad", d / "benign.h5ad"],
                 "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152938",
                 "Use the benign tissue sample files from GSE152938.")


def load_montoro():
    """Montoro et al. 2018. Mouse tracheal epithelium. 7,193 cells."""
    d = DATA_ROOT / "Montoro"
    return _load("Montoro",
                 [d / "Montoro.h5ad", d / "trachea.h5ad"],
                 "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE103354")


def load_baron():
    """Baron et al. 2016. Human pancreatic islets. 8,569 cells."""
    d = DATA_ROOT / "Baron"
    return _load("Baron",
                 [d / "Baron.h5ad", d / "baron_human.h5ad"],
                 "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133")


def load_segerstolpe():
    """Segerstolpe et al. 2016. Human pancreatic islets. 14,890 cells."""
    d = DATA_ROOT / "Segerstolpe"
    return _load("Segerstolpe",
                 [d / "Segerstolpe.h5ad", d / "segerstolpe.h5ad"],
                 "https://www.ebi.ac.uk/arrayexpress/experiments/E-MTAB-5061/")


def load_campbell():
    """Campbell et al. 2017. Mouse hypothalamic arc-ME. 20,921 cells."""
    d = DATA_ROOT / "Campbell"
    return _load("Campbell",
                 [d / "Campbell.h5ad", d / "hypothalamus.h5ad"],
                 "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE93374",
                 "Use cell_type_all_filt column for annotations.")


def load_zhang_ccrcc_tumor():
    """Zhang et al. 2021. Clear cell renal carcinoma, tumor. 20,748 cells."""
    d = DATA_ROOT / "Zhang_ccRCC_tumor"
    return _load("Zhang_ccRCC_tumor",
                 [d / "Zhang_ccRCC_tumor.h5ad", d / "tumor.h5ad"],
                 "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152938",
                 "Use the tumor tissue sample files from GSE152938.")


def load_xin():
    """Xin et al. 2016. Human pancreatic islets. 33,504 cells."""
    d = DATA_ROOT / "Xin"
    return _load("Xin",
                 [d / "Xin.h5ad", d / "xin_pancreas.h5ad"],
                 "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81608")


def load_plasschaert():
    """Plasschaert et al. 2018. Mouse airway epithelium. 42,056 cells."""
    d = DATA_ROOT / "Plasschaert"
    return _load("Plasschaert",
                 [d / "Plasschaert.h5ad", d / "airway.h5ad"],
                 "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE102580")


def load_pbmc68k():
    """Zheng et al. 2017. Human PBMCs. 68,579 cells."""
    d = DATA_ROOT / "PBMC_68k"
    return _load("PBMC_68k",
                 [d / "PBMC_68k.h5ad",
                  d / "pbmc68k.h5ad",
                  d / "filtered_matrices_mex",
                  d / "pbmc68k_reduced.h5"],
                 "https://support.10xgenomics.com/single-cell-gene-expression/"
                 "datasets/1.1.0/fresh_68k_pbmc_donor_a")


def load_hao_tcells():
    """Hao et al. 2021. Human T cell populations. 73,259 cells."""
    d = DATA_ROOT / "Hao_Tcells"
    return _load("Hao_Tcells",
                 [d / "Hao_Tcells.h5ad", d / "tcells.h5ad"],
                 "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378",
                 "Subset the full PBMC object to T cells (CD3D+, ~73k cells).")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

LOADERS = {
    "Zhang_ccRCC_benign": load_zhang_ccrcc_benign,
    "Montoro":            load_montoro,
    "Baron":              load_baron,
    "Segerstolpe":        load_segerstolpe,
    "Campbell":           load_campbell,
    "Zhang_ccRCC_tumor":  load_zhang_ccrcc_tumor,
    "Xin":                load_xin,
    "Plasschaert":        load_plasschaert,
    "PBMC_68k":           load_pbmc68k,
    "Hao_Tcells":         load_hao_tcells,
}

# Ordered by size, matching Table 1 of the paper
DATASET_ORDER = list(LOADERS.keys())


def load_dataset(name):
    """
    Load a benchmark dataset by name.

    Parameters
    ----------
    name : str   One of the 10 benchmark dataset names.

    Returns
    -------
    X   : array-like, shape (n_cells, n_genes)   raw counts
    obs : dict   includes 'cell_type' and 'is_rare'
    var : dict   includes 'gene_name'
    """
    if name not in LOADERS:
        raise ValueError(f"Unknown dataset '{name}'. "
                         f"Available: {DATASET_ORDER}")
    return LOADERS[name]()


def available_datasets():
    """Names of all 10 benchmark datasets, in order of increasing cell count."""
    return DATASET_ORDER
