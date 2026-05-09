"""
02_som_smoketest.py
-------------------
Day 1, Step 2: Verify MiniSom works on this machine. Train a small SOM
on a 1000-sample stratified subset and produce a basic U-Matrix plot.
This should run in well under 2 minutes and prove the pipeline works
before we scale to the full dataset.
"""
import os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from minisom import MiniSom

DATA_DIR = os.path.expanduser("~/cancer-som-paper/data")
FIG_DIR = os.path.expanduser("~/cancer-som-paper/outputs/figures")
LOG_DIR = os.path.expanduser("~/cancer-som-paper/outputs/logs")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

t0 = time.time()
print("Loading data ...")
X = np.load(os.path.join(DATA_DIR, "X.npy"))
y = np.load(os.path.join(DATA_DIR, "y_labels.npy"))
print(f"  X: {X.shape}  y unique: {len(np.unique(y))}")

# --- Stratified subset: ~50 per class for speed, capped at total ~1000 ---
rng = np.random.default_rng(seed=42)
idx_per_class = []
for c in np.unique(y):
    cls_idx = np.where(y == c)[0]
    take = min(len(cls_idx), 55)  # ~55 * 19 ≈ 1045
    idx_per_class.append(rng.choice(cls_idx, size=take, replace=False))
sub_idx = np.concatenate(idx_per_class)
rng.shuffle(sub_idx)
X_sub = X[sub_idx].astype(np.float32)
y_sub = y[sub_idx]
print(f"Subset: X_sub {X_sub.shape}, classes {len(np.unique(y_sub))}")

# --- Tiny SOM ---
GRID = 10  # 10x10 lattice
N_FEATURES = X_sub.shape[1]
print(f"Initializing SOM: {GRID}x{GRID}, input dim {N_FEATURES}")
som = MiniSom(
    x=GRID, y=GRID,
    input_len=N_FEATURES,
    sigma=2.0,
    learning_rate=0.5,
    neighborhood_function="gaussian",
    topology="rectangular",
    random_seed=42,﻿
)
print("PCA-init weights ...")
som.pca_weights_init(X_sub)

print("Training (5000 iterations) ...")
t1 = time.time()
som.train_random(X_sub, num_iteration=5000, verbose=False)
print(f"  trained in {time.time()-t1:.1f}s")

# --- Quality metrics ---
qe = som.quantization_error(X_sub)
te = som.topographic_error(X_sub)
print(f"Quantization error: {qe:.4f}")
print(f"Topographic error:  {te:.4f}")

# --- U-Matrix plot ---
print("Plotting U-Matrix ...")
umat = som.distance_map()  # (GRID, GRID), values in [0,1]
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(umat.T, cmap="bone_r", origin="lower")
ax.set_title(f"SOM U-Matrix (smoke test, {GRID}x{GRID}, n={len(X_sub)})")
ax.set_xlabel("SOM x")
ax.set_ylabel("SOM y")
plt.colorbar(im, ax=ax, label="avg dist to neighbors (normalized)")
plt.tight_layout()
out_path = os.path.join(FIG_DIR, "smoketest_umatrix.png")
plt.savefig(out_path, dpi=150)
plt.close()
print(f"Saved: {out_path}")

# --- BMU label distribution sanity ---
print("\nBMU label distribution (top 5 nodes by hit count):")
bmus = np.array([som.winner(x) for x in X_sub])
node_counts = {}
node_labels = {}
for (bx, by), lab in zip(bmus, y_sub):
    node_counts[(bx, by)] = node_counts.get((bx, by), 0) + 1
    node_labels.setdefault((bx, by), []).append(lab)
top = sorted(node_counts.items(), key=lambda kv: -kv[1])[:5]
for (bx, by), n in top:
    labs = node_labels[(bx, by)]
    uniq, cts = np.unique(labs, return_counts=True)
    dom = uniq[cts.argmax()]
    purity = cts.max() / n
    print(f"  node ({bx},{by}): n={n}, dominant='{dom}', purity={purity:.2f}")

print(f"\nTotal smoke-test time: {time.time()-t0:.1f}s")
print("=== Smoke test complete ===")