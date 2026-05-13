# scDPF

Official implementation of:

> **scDPF: Scalable rare cell detection through multi-resolution manifold
> learning and adaptive density peak finding**  
> Hossein Mohammadi, Maziyar Baranpouyan, Thirunarayan Krishnaprasad,
> Hojjat Torabi Goudarzi  
> *Computers in Biology and Medicine*, 2025

---

## Method

scDPF identifies rare cell populations in scRNA-seq data.
The pipeline has nine steps grouped into three modules:

1. **Preprocessing** — gene QC, size-factor log-normalisation
2. **Feature selection** — union of highly variable genes (HVG) and
   Random Forest discriminative genes (RFG)
3. **Dual-scale UMAP** — local (n=5) and global (n=50) embeddings
   concatenated into a 4-dimensional representation
4. **ANN index** — Annoy with 10 trees for O(n log n) neighbour queries
5. **Multi-scale density** — rho computed at five adaptive cutoff distances
6. **Delta** — distance to the nearest higher-density cell
7. **Cluster centres** — elbow detection on the sorted gamma = rho × delta curve
8. **Candidate rare clusters** — size and density thresholds
9. **Isolation Forest validation** — Independence Score per candidate cluster

![Workflow](docs/figures/scDPF_workflow_diagram.pdf)

---

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

Python 3.8 or later required.

---

## Quick start

```python
from scdpf import ScDPF

# X is a raw count matrix: np.ndarray or scipy.sparse, shape (cells, genes)
model = ScDPF(verbose=True)
model.fit(X)

mask   = model.rare_mask()      # boolean array
labels = model.rare_labels()    # -1 = not rare, >=0 = cluster id
```

---

## Reproducing paper results

Download the 10 benchmark datasets (see `data/README.md`), then:

```bash
# Table 2 — benchmark across all 10 datasets, 10 seeds
python experiments/run_benchmark.py

# Table 3 / Figure 10 — ablation study
python experiments/run_ablation.py

# Figure 6 — parameter sensitivity
python experiments/run_sensitivity.py

# Plasschaert case study notebook
cd notebooks && jupyter notebook tutorial_plasschaert.ipynb
```

All paper figures are in `docs/figures/`.

---

## Paper figures included

| File | Paper reference |
|---|---|
| `scDPF_workflow_diagram.pdf` | Figure 1 |
| `scDPF_density_peak_decision_graph.pdf` | Figure 2 |
| `figure_all_methods_f1_comparison.pdf` | Figure 3 |
| `figure_all_methods_runtime.pdf` | Figure 4 |
| `figure_all_methods_rankings.pdf` | Figure 5 |
| `figure6_parameter_sensitivity.pdf` | Figure 6 |
| `figure_realistic_scdpf_airway.pdf` | Figure 7 |
| `figure_alpha_IS_sensitivity.pdf` | Figure 8 |
| `figure_null_calibration.pdf` | Figure 9 (new, revised version) |
| `figure_multiseed_stability.pdf` | Figure 10 (new) |
| `figure_ablation_study.pdf` | Figure 11 (new) |
| `figure_knn_comparison.pdf` | Figure 12 (new) |
| `figure_precision_recall_comparison.pdf` | Figure 13 (new) |
| `figure_scalability_updated.pdf` | Figure 14 (new) |

---

## Repository layout

```
scDPF/
├── scdpf/
│   ├── core.py        # algorithm — all equations labelled
│   ├── datasets.py    # loaders for the 10 benchmark datasets
│   ├── metrics.py     # F1 evaluation with bipartite Jaccard matching
│   └── __init__.py
├── experiments/
│   ├── run_benchmark.py   # Table 2
│   ├── run_ablation.py    # Table 3, Figure 11
│   └── run_sensitivity.py # Figure 6
├── notebooks/
│   └── tutorial_plasschaert.ipynb
├── docs/figures/          # all paper figures
├── data/
│   └── README.md          # download instructions
├── requirements.txt
├── setup.py
├── CITATION.cff
└── LICENSE
```

---

## Key parameters

| Parameter | Default | Description |
|---|---|---|
| `k_hvg` | 2000 | Highly variable genes |
| `k_rfg` | 2000 | Random Forest genes |
| `n_local` | 5 | UMAP local n_neighbors |
| `n_global` | 50 | UMAP global n_neighbors |
| `k_ann` | 200 | ANN neighbours for density |
| `alpha` | 1.5 | Density relaxation factor |
| `is_threshold` | 0.7 | Independence Score cutoff |

---

## Citation

```bibtex
@article{mohammadi2025scdpf,
  title  = {scDPF: Scalable rare cell detection through multi-resolution
             manifold learning and adaptive density peak finding},
  author = {Mohammadi, Hossein and Baranpouyan, Maziyar and
            Krishnaprasad, Thirunarayan and {Torabi Goudarzi}, Hojjat},
  journal= {Computers in Biology and Medicine},
  year   = {2025}
}
```

## License

MIT
