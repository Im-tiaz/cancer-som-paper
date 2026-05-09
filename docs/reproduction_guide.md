# Reproduction Guide

Step-by-step instructions to reproduce the experimental results in our paper.

## Prerequisites

- Python 3.10 or newer (we used 3.10.20 with Miniconda)
- ~10 GB RAM
- ~10 hours total compute time on a multi-core CPU workstation
  (no GPU required; SOM is CPU-only and uses multi-threaded BLAS)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Stage 0: Obtain the dataset

The expression CSV is not included in this repository. See
[`data/README.md`](../data/README.md) for instructions to obtain it.
Place the file at `data/tcga_expression.csv` before proceeding.

## Stage 1: Preprocessing (~30 seconds)

```bash
python scripts/01_preprocess.py
```

Loads the 2.5 GB CSV, parses sample IDs into cancer-type labels, applies
per-gene z-score standardization, and saves binary `.npy` files for fast
downstream loading. Outputs:

- `data/X.npy` — standardized matrix (10,095 × 13,634, float32, ~526 MB)
- `data/y_labels.npy` — cancer labels (10,095,)
- `data/gene_names.npy` — gene names (13,634,)
- `data/sample_ids.npy` — original sample IDs (10,095,)
- `outputs/logs/01_preprocess.log` — class distribution and sanity checks

Verify your output matches:
- 10,095 samples, 19 cancer types
- After standardization: per-gene mean ≈ 0, std = 1

## Stage 2: SOM smoke test (~5 minutes)

```bash
python scripts/02_som_smoketest.py
```

Trains a small 10×10 SOM on a 1,045-sample stratified subset to verify
the pipeline. Saves a U-Matrix to `outputs/figures/smoketest_umatrix.png`.
Inspect this output before proceeding.

## Stage 3: Grid-size sweep (~90 minutes)

```bash
python scripts/03_grid_sweep.py
```

Trains four SOMs at 15×15, 20×20, 25×25, and 30×30 to choose an
operating point. Outputs:

- `outputs/models/som_weights_grid{15,20,25,30}.npy` — trained weights
- `outputs/figures/umatrix_grid{15,20,25,30}.png` — U-matrices per grid
- `outputs/metrics/grid_sweep.csv` — QE, TE, purity, occupancy per grid

Our analysis selects 20×20 as operating point: 97% node occupancy with
TE ≈ 1%, balancing granularity and tractability.

## Stage 4: 25-seed stability run (~8 hours)

```bash
python scripts/04_stability.py
```

Trains 25 SOMs at 20×20 with seeds 1000–1024 and 25 K-means runs at k=20
with the same seeds. Computes pairwise NMI/ARI within each method (300
pairs each) and agreement with recorded labels (25 per method).

The script is **resumable**: completed seeds are skipped if rerun. To
restart from scratch, delete `outputs/metrics/assignments/*.npy`.

We recommend running in a `tmux` session for an 8-hour job:

```bash
tmux new-session -d -s stability "python scripts/04_stability.py 2>&1 | tee outputs/logs/04_stability.log"
tmux attach -t stability   # to monitor; Ctrl-B then D to detach
```

Outputs:
- `outputs/metrics/assignments/som_seed{1000..1024}.npy` — per-sample assignments
- `outputs/metrics/assignments/kmeans_seed{1000..1024}.npy` — likewise for K-means
- `outputs/metrics/som_per_run.csv` — QE, TE, train time per SOM seed
- `outputs/metrics/kmeans_per_run.csv` — inertia per K-means seed
- `outputs/metrics/pairwise_stability.csv` — 600 rows (300 pairs × 2 methods)
- `outputs/metrics/vs_truth.csv` — 50 rows (25 runs × 2 methods)

## Stage 5: Case studies (~5 minutes)

```bash
python scripts/05_case_studies.py
```

Generates per-cancer figures using the operating-point 20×20 SOM (seed=42)
saved during the grid sweep. Outputs:

- `outputs/figures/global_hit_map.png` — sample density per node
- `outputs/figures/global_dominant_label.png` — dominant cancer per node
- `outputs/figures/global_purity_map.png` — per-node label purity
- `outputs/figures/case_{brain,kidney,pancreas,uterus}_density_and_purity.png`
- `outputs/metrics/per_cancer_purity.csv` — 19-cancer summary
- `outputs/metrics/per_node_summary.csv` — per-node details

## Stage 6: Per-cancer aggregation (~2 minutes)

```bash
python scripts/06_aggregate_per_cancer.py
```

Aggregates capture rate and purity per cancer across all 25 runs of each
method.

Output: `outputs/metrics/per_cancer_aggregated.csv`

## Stage 7: Stability boxplots (~10 seconds)

```bash
python scripts/07_stability_plots.py
```

Outputs:
- `outputs/figures/stability_boxplot.png` — pairwise NMI/ARI distributions
- `outputs/figures/vs_truth_boxplot.png` — vs-truth NMI/ARI distributions
- `outputs/figures/per_cancer_tradeoff.png` — 2-method per-cancer (superseded by 3-method below)

## Stage 8: Significance tests (~5 seconds)

```bash
python scripts/08_significance_tests.py
```

Reports Mann-Whitney U test, Welch's t-test, and Cohen's *d* for each
stability metric. Output goes to terminal and
`outputs/metrics/significance_tests.txt`.

Expected results:
- All four pairwise differences: U = 0, p < 10⁻⁹, Cohen's *d* ≥ 5.4

## Stage 9: Consensus K-means (~3 minutes)

```bash
python scripts/09_consensus_kmeans.py
```

Builds a co-assignment matrix from the 25 K-means runs and applies
average-linkage agglomerative clustering at k=20.

Outputs:
- `outputs/metrics/consensus_kmeans_assignment.npy` — single-partition assignment
- `outputs/metrics/consensus_per_cancer.csv` — per-cancer effective coverage

## Stage 10: Three-method comparison plot (~5 seconds)

```bash
python scripts/10_three_method_plot.py
```

Output: `outputs/figures/per_cancer_three_method.png` — the headline
trade-off figure of the paper.

## Stage 11: High-quality figure render (~3 minutes)

```bash
python scripts/11_render_high_quality_figures.py
```

Re-renders all 14 paper figures at 300 DPI in both PNG and PDF. Outputs go
to `outputs/figures/hq/`. Use the PDF versions for journal submission.

## Sanity-check Your Reproduction

After running the full pipeline, verify your headline numbers match the
paper (tolerable variation ~0.001 due to floating-point and BLAS
non-determinism on different hardware):

| Metric | Expected |
|--------|----------|
| SOM pairwise NMI | 0.625 ± 0.010 |
| K-means pairwise NMI | 0.782 ± 0.036 |
| SOM NMI vs truth | 0.434 ± 0.015 |
| K-means NMI vs truth | 0.620 ± 0.010 |
| Consensus K-means NMI vs truth | 0.649 |
| Brain capture rate (SOM) | 0.907 ± 0.027 |
| Pancreas capture rate (K-means) | 0.000 |

If your numbers diverge by more than ~0.01 on any of these, please open an
issue with details about your environment.

## Faster Reproduction (Skip Stages 1–4)

If you only want to reproduce the analysis and figures from the saved
assignment files (which are committed to this repo), skip Stages 1–4 and
run only Stages 6–11. This avoids the 8-hour stability run and takes
about 10 minutes total.