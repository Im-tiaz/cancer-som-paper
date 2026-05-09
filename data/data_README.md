# Dataset

This folder is intentionally empty in the repository. The full expression
matrix is excluded from version control because of its size (~2.5 GB) and
provenance (TCGA processed data).

## What goes here

The pipeline expects a single CSV file:

```
data/tcga_expression.csv
```

with the following structure:

| Property | Value |
|----------|-------|
| Shape | 10,095 rows × 13,635 columns |
| First column | `Unnamed: 0` containing sample IDs |
| Sample ID format | `<cancer_type>.<n>` (e.g., `brain.391`, `kidney.21`) |
| Remaining 13,634 columns | Gene expression values, log-scale |
| Cancer types | 19 (squamous, breast, kidney, brain, colorectal, lung, thyroid, uterus, prostate, melanoma, liver, stomach, ovary, sarcoma, adrenal, leukemia, pancreas, testes, thymus) |

## How to obtain the data

The compendium is derived from
[The Cancer Genome Atlas (TCGA)](https://portal.gdc.cancer.gov/),
processed for our prior work:

> I. Ahmed and H. Soliman, "Machine learning modeling for identifying cancer
> subtypes from gene expressions," (in press), 2026.

For access to the exact processed CSV used in this paper, please contact:

- **Imtiaz Ahmed** — `imtiaz.ahmed@student.nmt.edu`

We can share the file via cloud storage on request for replication purposes.

## After placing the CSV

Run the preprocessing script. It will create the standardized `.npy` files
that the rest of the pipeline expects:

```bash
python scripts/01_preprocess.py
```

This produces:
- `data/X.npy` — z-scored expression matrix (10,095 × 13,634, float32)
- `data/y_labels.npy` — cancer-type label per sample
- `data/gene_names.npy` — gene names
- `data/sample_ids.npy` — original sample identifiers

These `.npy` files are also gitignored. Regenerate them locally before
running the rest of the pipeline.