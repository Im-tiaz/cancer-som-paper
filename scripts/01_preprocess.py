"""
01_preprocess.py
----------------
Day 1: Load TCGA expression CSV (pre-standardized), parse labels, verify
standardization, save fast-loading binary files for downstream use.
"""
import os
import time
import numpy as np
import pandas as pd

# -------- CONFIG --------
DATA_DIR = os.path.expanduser("~/cancer-som-paper/data")
LOG_DIR = os.path.expanduser("~/cancer-som-paper/outputs/logs")
INPUT_CSV = os.path.join(DATA_DIR, "tcga_expression.csv")
LABEL_COL = "Unnamed: 0"
# ------------------------

os.makedirs(LOG_DIR, exist_ok=True)
log_path = os.path.join(LOG_DIR, "01_preprocess.log")
log_lines = []

def log(msg):
    print(msg)
    log_lines.append(str(msg))

t0 = time.time()
log(f"=== Day 1: Preprocessing ===")
log(f"Input: {INPUT_CSV}")
log(f"File size: {os.path.getsize(INPUT_CSV)/1e9:.2f} GB")

log("\nLoading CSV (this takes a few minutes on a 2.5 GB file) ...")
df = pd.read_csv(INPUT_CSV)
log(f"Loaded shape: {df.shape}  in {time.time()-t0:.1f}s")
log(f"First col: {df.columns[0]!r}, last col: {df.columns[-1]!r}")

# Separate labels and features
sample_ids = df[LABEL_COL].astype(str).values
y_labels = np.array([s.split(".")[0].lower() for s in sample_ids])

unique_labels, counts = np.unique(y_labels, return_counts=True)
log(f"\nUnique cancer types: {len(unique_labels)}")
log("Class distribution (sorted by count):")
for c, n in sorted(zip(unique_labels, counts), key=lambda x: -x[1]):
    log(f"  {c:>12s}: {n:>5d}")
log(f"  {'TOTAL':>12s}: {counts.sum():>5d}")

# Feature matrix
gene_cols = [c for c in df.columns if c != LABEL_COL]
log(f"\nNumber of genes: {len(gene_cols)}")

X = df[gene_cols].to_numpy(dtype=np.float32)
log(f"Feature matrix shape: {X.shape}  dtype={X.dtype}")

# Free memory from the dataframe
del df

# Sanity checks
log("\n--- Sanity checks ---")
log(f"Overall: mean={X.mean():.4f}, std={X.std():.4f}, "
    f"min={X.min():.3f}, max={X.max():.3f}")

n_nan = int(np.isnan(X).sum())
n_inf = int(np.isinf(X).sum())
log(f"NaN count: {n_nan}, Inf count: {n_inf}")
if n_nan > 0 or n_inf > 0:
    log("WARNING: Found NaN/Inf. Replacing with 0.")
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

# Verify per-gene (column-wise) standardization
gene_means = X.mean(axis=0)
gene_stds = X.std(axis=0)
log(f"\nPer-gene mean stats:  median={np.median(gene_means):.4f}, "
    f"abs-max={np.abs(gene_means).max():.4f}")
log(f"Per-gene std stats:   median={np.median(gene_stds):.4f}, "
    f"min={gene_stds.min():.4f}, max={gene_stds.max():.4f}")

if np.abs(gene_means).max() < 0.05 and abs(np.median(gene_stds) - 1.0) < 0.1:
    log("=> Looks like per-GENE z-scoring (good, this is what we want).")
elif np.abs(X.mean(axis=1)).max() < 0.05:
    log("=> WARNING: Looks like per-SAMPLE standardization, not per-gene.")
    log("   This is unusual for SOM input. We may need to re-standardize.")
else:
    log("=> Standardization status unclear. Inspect manually.")

# Constant-gene check
n_constant = int((gene_stds < 1e-8).sum())
log(f"\nConstant (zero-variance) genes: {n_constant}")
if n_constant > 0:
    keep = gene_stds >= 1e-8
    X = X[:, keep]
    gene_cols = [g for g, k in zip(gene_cols, keep) if k]
    log(f"After dropping constant genes: {X.shape}")

# Save binary outputs
log("\n--- Saving binary files ---")
np.save(os.path.join(DATA_DIR, "X.npy"), X)
np.save(os.path.join(DATA_DIR, "y_labels.npy"), y_labels)
np.save(os.path.join(DATA_DIR, "gene_names.npy"), np.array(gene_cols))
np.save(os.path.join(DATA_DIR, "sample_ids.npy"), sample_ids)

log(f"  X.npy             shape={X.shape}  size={X.nbytes/1e9:.2f} GB")
log(f"  y_labels.npy      shape={y_labels.shape}")
log(f"  gene_names.npy    n_genes={len(gene_cols)}")
log(f"  sample_ids.npy    shape={sample_ids.shape}")
log(f"\nTotal time: {time.time()-t0:.1f}s")

with open(log_path, "w") as f:
    f.write("\n".join(log_lines))
log(f"\nLog saved to {log_path}")
log("=== Done ===")