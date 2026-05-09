# Cancer-SOM-Paper: Stability–Interpretability Trade-Off Analysis

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

Code and experimental artifacts for the paper:

> **Quantifying the Stability–Interpretability Trade-Off Between K-Means and Self-Organizing Maps for Unsupervised Cancer Subtype Discovery from RNA Expression**
> Imtiaz Ahmed, Hamdy Soliman
> *AI for Engineering*, 2026 (under review)

This repository implements a head-to-head multi-seed comparison of K-means
and Self-Organizing Maps (SOMs) on a TCGA-derived RNA expression compendium
of 10,095 samples spanning 19 cancer types. It quantifies how the two methods
trade off **partition stability** against **per-class coverage consistency**,
and demonstrates that consensus K-means—the standard remedy for K-means
instability—does not rescue minority-class coverage.

---

## Headline Findings

- **K-means is more stable on aggregate** (pairwise NMI 0.782 ± 0.036 vs.
  0.625 ± 0.010 for SOM across 300 paired runs each), with statistical
  significance well beyond Cohen's *d* > 5.
- **K-means systematically fails on minority classes:** zero pancreas-dominant
  clusters across all 25 runs; very high run-to-run variance (std 0.27–0.34)
  for Sarcoma, Ovary, Thymus, Testes.
- **Consensus K-means improves aggregate stability further** (NMI 0.649 vs.
  truth) but *eliminates* minority-class coverage that single runs occasionally
  provided (Testes, Thymus, Ovary all drop to zero coverage).
- **SOM produces consistent low-variance coverage of minority classes**
  (std 0.10–0.24) that no K-means variant achieves.
- **SOM exposes gradient-organized cancers** (Kidney, Uterus) visible only
  through topology preservation.

We frame these as two complementary forms of stability: K-means delivers
*aggregate partition stability* on majority structure; SOM delivers
*per-class coverage consistency* on minority structure.

---

## Repository Layout

```
.
├── scripts/                          11 self-contained Python scripts (01-11)
├── outputs/
│   ├── metrics/                      All result CSVs (~50 KB total)
│   │   └── assignments/              50 per-seed assignment vectors (~4 MB)
│   ├── figures/                      14 figures, both .png (300 DPI) and .pdf
│   └── logs/                         Experiment logs
├── paper/                            LaTeX source and BibTeX
├── data/
│   └── README.md                     Notes on dataset (not included; see below)
├── docs/
│   └── reproduction_guide.md         Step-by-step reproduction
├── requirements.txt                  Python dependencies
├── LICENSE                           MIT
└── README.md                         (this file)
```

---

## Dataset

**The expression matrix is not included in this repository** because of size
(~2.5 GB CSV) and provenance. The dataset is derived from
[The Cancer Genome Atlas (TCGA)](https://portal.gdc.cancer.gov/) and was
prepared as described in our prior work:

> I. Ahmed and H. Soliman, "Machine learning modeling for identifying cancer
> subtypes from gene expressions," (in press), 2026.

The expected input is a CSV file `tcga_expression.csv` with:
- 10,095 rows × 13,635 columns
- First column `Unnamed: 0` containing sample IDs of form `<cancer>.<n>`
  (e.g., `brain.391`)
- Remaining 13,634 columns are gene expression values (already log-scale)

Place the CSV at `data/tcga_expression.csv` before running the pipeline.

See `data/README.md` for full dataset details and access instructions.

---

## Quick Start

### Requirements

- Python 3.10 or newer
- ~10 GB RAM (for the standardized matrix and consensus matrix)
- ~10 hours of multi-core CPU time for the full stability run (single
  workstation; no GPU required)

### Setup

```bash
git clone https://github.com/<your-username>/cancer-som-paper.git
cd cancer-som-paper
pip install -r requirements.txt
```

Place `tcga_expression.csv` in `data/`.

### Reproduce the full pipeline

```bash
# ~30 sec: load CSV, standardize, save .npy files
python scripts/01_preprocess.py

# ~5 min: smoke test on 1000-sample subset
python scripts/02_som_smoketest.py

# ~90 min: grid-size sweep (4 SOMs)
python scripts/03_grid_sweep.py

# ~8 hours: 25-seed stability run for SOM and K-means
# (resumable — saved assignments are skipped if rerun)
python scripts/04_stability.py

# ~5 min: case studies on operating-point SOM
python scripts/05_case_studies.py

# ~2 min: per-cancer aggregation across 25 runs
python scripts/06_aggregate_per_cancer.py

# ~10 sec: stability boxplot figures
python scripts/07_stability_plots.py

# ~5 sec: significance tests (Mann-Whitney U + Cohen's d)
python scripts/08_significance_tests.py

# ~3 min: consensus K-means + minority-class analysis
python scripts/09_consensus_kmeans.py

# ~5 sec: three-method comparison plot
python scripts/10_three_method_plot.py

# ~3 min: re-render all figures at 300 DPI + PDF
python scripts/11_render_high_quality_figures.py
```

For step-by-step explanations of each script, see
[`docs/reproduction_guide.md`](docs/reproduction_guide.md).

### Reproduce just the figures and analysis (no SOM training)

If you trust the saved assignment vectors in
`outputs/metrics/assignments/`, you can regenerate all aggregated metrics
and figures in a few minutes without rerunning the 8-hour SOM stability
training:

```bash
python scripts/06_aggregate_per_cancer.py
python scripts/07_stability_plots.py
python scripts/08_significance_tests.py
python scripts/09_consensus_kmeans.py
python scripts/10_three_method_plot.py
python scripts/11_render_high_quality_figures.py
```

---

## Pre-Computed Results

The full set of per-run metrics and assignment vectors is included in
`outputs/`:

- `outputs/metrics/som_per_run.csv` — QE, TE, training time, BMU time per SOM seed
- `outputs/metrics/kmeans_per_run.csv` — inertia, training time per K-means seed
- `outputs/metrics/pairwise_stability.csv` — 300 pairwise NMI/ARI per method
- `outputs/metrics/vs_truth.csv` — per-replicate NMI/ARI vs.\ recorded labels
- `outputs/metrics/per_cancer_aggregated.csv` — 19-cancer × 2-method stability
- `outputs/metrics/consensus_per_cancer.csv` — consensus K-means per-cancer
- `outputs/metrics/assignments/*.npy` — 50 assignment vectors (25 SOM + 25 K-means)

Hyperparameters, random seeds, and software versions are documented in each
script and in the paper's Methods section.

---

## Hyperparameters

All experiments use:

| Component | Value |
|-----------|-------|
| Preprocessing | Per-gene z-score (StandardScaler, sklearn) |
| SOM lattice | 20 × 20 (400 nodes) |
| SOM topology | Rectangular |
| SOM neighborhood | Gaussian, σ_init = 10, exp.\ decay |
| SOM learning rate | 0.5, exp.\ decay |
| SOM iterations | 20,000 |
| SOM init | PCA |
| K-means k | 20 (matches Part 1) |
| K-means n_init | 1 (deliberately, for fair stability comparison) |
| Random seeds | 1000–1024 (25 seeds per method) |

Grid sizes 15×15, 25×25, 30×30 were also tested and reported in
`outputs/metrics/grid_sweep.csv`.

---

## Citing This Work

If you use this code or the framework, please cite:

```bibtex
@article{Ahmed_Soliman_part2_2026,
  author  = {Ahmed, Imtiaz and Soliman, Hamdy},
  title   = {Quantifying the Stability--Interpretability Trade-Off Between
             {K-Means} and Self-Organizing Maps for Unsupervised Cancer
             Subtype Discovery from {RNA} Expression},
  journal = {AI for Engineering},
  year    = {2026},
  note    = {Under review}
}
```

And, if relevant, our prior K-means analysis:

```bibtex
@article{Ahmed_Soliman_part1,
  author  = {Ahmed, Imtiaz and Soliman, Hamdy},
  title   = {Machine learning modeling for identifying cancer subtypes from
             gene expressions},
  year    = {2026},
  note    = {In press}
}
```

---

## License

MIT License — see [LICENSE](LICENSE).

---

## Acknowledgments

This work was supported by Subcontract No. 612048 from Triad National
Security, LLC, Los Alamos National Laboratory.

We thank Dr. Subhasish Mazumdar and Md. Helalaluddin for valuable
discussions.

---

## Contact

- Imtiaz Ahmed — `imtiaz.ahmed@student.nmt.edu`
- Hamdy Soliman — `Hamdy.Soliman@nmt.edu`

Department of Computer Science and Engineering, New Mexico Institute of
Mining and Technology.