# Datasets

Place each dataset in its own subdirectory as an `.h5ad` file
(AnnData format).  The file must contain raw counts in `adata.X` and
cell type annotations in `adata.obs`.

```
data/
├── Zhang_ccRCC_benign/Zhang_ccRCC_benign.h5ad
├── Montoro/Montoro.h5ad
├── Baron/Baron.h5ad
├── Segerstolpe/Segerstolpe.h5ad
├── Campbell/Campbell.h5ad
├── Zhang_ccRCC_tumor/Zhang_ccRCC_tumor.h5ad
├── Xin/Xin.h5ad
├── Plasschaert/Plasschaert.h5ad
├── PBMC_68k/PBMC_68k.h5ad
└── Hao_Tcells/Hao_Tcells.h5ad
```

**Important:** save raw integer counts, not log-normalised values.
scDPF performs its own normalisation (Section 2.2 of the paper).

---

## Downloads

### Zhang_ccRCC_benign  —  6,046 cells
GEO: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152938  
Zhang Y et al. PNAS 2021;118(24):e2103240118.  
Use the benign tissue samples.  Cell type column: `cell_type`.

### Montoro  —  7,193 cells
GEO: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE103354  
Montoro DT et al. Nature 2018;560:319–324.  
Cell type column: `celltype`  (ionocytes and tuft cells are labelled).

### Baron  —  8,569 cells
GEO: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133  
Baron M et al. Cell Systems 2016;3:346–360.  
Human samples only.  Cell type column: `cell_type` or `assigned_cluster`.

### Segerstolpe  —  14,890 cells
ArrayExpress: https://www.ebi.ac.uk/arrayexpress/experiments/E-MTAB-5061/  
Segerstolpe Å et al. Cell Metabolism 2016;24:593–607.  
Cell type column: `cell_type`.

### Campbell  —  20,921 cells
GEO: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE93374  
Campbell JN et al. Nature Neuroscience 2017;20:484–496.  
Cell type column: `cell_type_all_filt`.  Rare types include oligodendrocytes,
fibroblasts, astrocytes, mural cells, ependymal cells, macrophages, neuronal.

### Zhang_ccRCC_tumor  —  20,748 cells
Same GEO accession as Zhang_ccRCC_benign (GSE152938).  
Use the tumor tissue samples.

### Xin  —  33,504 cells
GEO: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81608  
Xin Y et al. Cell Metabolism 2016;24:608–615.

### Plasschaert  —  42,056 cells
GEO: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE102580  
Plasschaert LW et al. Nature 2018;560:377–381.  
Cell type column: `celltype`.  Ionocytes, tuft cells clearly labelled.

### PBMC_68k  —  68,579 cells
10x Genomics: https://support.10xgenomics.com/single-cell-gene-expression/datasets/1.1.0/fresh_68k_pbmc_donor_a  
Zheng GXY et al. Nature Communications 2017;8:14049.  
Download `fresh_68k_pbmc_donor_a_filtered_gene_bc_matrices.tar.gz`.
The loader also accepts the directory directly (10x MEX format).

### Hao_Tcells  —  73,259 cells
GEO: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378  
Hao Y et al. Cell 2021;184:3573–3587.  
Subset the full PBMC object to T lineage cells (CD3D+).  
Cell type column: `celltype.l2`.  Rare types: MAIT, gdT, NKT, Treg, cycling T.

---

## Converting to h5ad

If you have data in another format:

```python
import scanpy as sc

# From 10x MEX directory
adata = sc.read_10x_mtx('path/to/filtered_matrix/')

# Attach cell type annotations
import pandas as pd
meta = pd.read_csv('metadata.csv', index_col=0)
adata.obs['cell_type'] = meta.loc[adata.obs_names, 'cell_type']

# Save as h5ad (raw counts, do not normalise first)
adata.write_h5ad('Baron/Baron.h5ad')
```

## Quick check

```python
from scdpf.datasets import load_dataset
X, obs, var = load_dataset('Baron')
print(X.shape, obs['is_rare'].sum(), 'rare cells')
```
