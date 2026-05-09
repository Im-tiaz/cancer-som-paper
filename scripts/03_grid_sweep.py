"""
03_grid_sweep.py
----------------
Day 2: Sweep SOM grid size on the FULL dataset to choose an operating point.
For each grid size, train one SOM, record QE/TE/time, compute global
label-purity weighted by node hits. Save metrics CSV and per-config U-Matrix.

Runtime estimate: ~5-25 minutes per grid size (4 grid sizes -> 20-90 min total).
"""
import os, time, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from minisom import MiniSom

DATA_DIR = os.path.expanduser("~/cancer-som-paper/data")
FIG_DIR = os.path.expanduser("~/cancer-som-paper/outputs/figures")
MET_DIR = os.path.expanduser("~/cancer-som-paper/outputs/metrics")
LOG_DIR = os.path.expanduser("~/cancer-som-paper/outputs/logs")
MOD_DIR = os.path.expanduser("~/cancer-som-paper/outputs/models")
for d in (FIG_DIR, MET_DIR, LOG_DIR, MOD_DIR):
    os.makedirs(d, exist_ok=True)

# -------- CONFIG --------
GRID_SIZES = [15, 20, 25, 30]
N_ITER = 20000
SEED = 42
LEARNING_RATE = 0.5
# ------------------------

print("Loading data ...")
X = np.load(os.path.join(DATA_DIR, "X.npy")).astype(np.float32)
y = np.load(os.path.join(DATA_DIR, "y_labels.npy"))
print(f"  X: {X.shape}, y unique: {len(np.unique(y))}")
N, D = X.shape

def weighted_label_purity(som, X, y, grid):
    """Mean purity of each non-empty BMU node, weighted by node hit count."""
    bmus = np.array([som.winner(x) for x in X])
    node_labels = {}
    for (bx, by), lab in zip(bmus, y):
        node_labels.setdefault((bx, by), []).append(lab)
    total = 0
    weighted_pure = 0.0
    n_nonempty = 0
    for node, labs in node_labels.items():
        n = len(labs)
        uniq, cts = np.unique(labs, return_counts=True)
        purity = cts.max() / n
        weighted_pure += purity * n
        total += n
        n_nonempty += 1
    occupancy = n_nonempty / (grid * grid)
    return weighted_pure / total, occupancy

def plot_umatrix(som, grid, out_path, title):
    umat = som.distance_map()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(umat.T, cmap="bone_r", origin="lower")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="avg neighbor distance (norm.)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

results = []
log_lines = ["=== Day 2: Grid sweep ==="]
log_lines.append(f"Dataset: N={N}, D={D}")
log_lines.append(f"Iterations per run: {N_ITER}, seed: {SEED}\n")

for grid in GRID_SIZES:
    print(f"\n--- Grid {grid}x{grid} ({grid*grid} nodes) ---")
    sigma_init = grid / 2.0
    som = MiniSom(
        x=grid, y=grid,
        input_len=D,
        sigma=sigma_init,
        learning_rate=LEARNING_RATE,
        neighborhood_function="gaussian",
        topology="rectangular",
        random_seed=SEED,
    )
    print(f"  PCA init ...")
    som.pca_weights_init(X)

    print(f"  Training {N_ITER} iters ...")
    t1 = time.time()
    som.train_random(X, num_iteration=N_ITER, verbose=False)
    train_time = time.time() - t1
    print(f"  trained in {train_time:.1f}s")

    qe = som.quantization_error(X)
    te = som.topographic_error(X)
    purity, occ = weighted_label_purity(som, X, y, grid)
    print(f"  QE={qe:.3f}  TE={te:.4f}  weighted_purity={purity:.4f}  occupancy={occ:.2f}")

    # Save model + U-Matrix
    np.save(os.path.join(MOD_DIR, f"som_weights_grid{grid}.npy"), som.get_weights())
    plot_umatrix(
        som, grid,
        os.path.join(FIG_DIR, f"umatrix_grid{grid}.png"),
        title=f"U-Matrix, {grid}x{grid}, QE={qe:.2f} TE={te:.3f} purity={purity:.3f}"
    )

    results.append({
        "grid": grid, "n_nodes": grid * grid,
        "qe": qe, "te": te,
        "weighted_purity": purity, "occupancy": occ,
        "train_time_s": train_time,
    })
    log_lines.append(f"grid={grid}x{grid}  QE={qe:.3f}  TE={te:.4f}  "
                     f"purity={purity:.4f}  occ={occ:.2f}  time={train_time:.1f}s")

# Save metrics
df = pd.DataFrame(results)
df.to_csv(os.path.join(MET_DIR, "grid_sweep.csv"), index=False)
print("\n=== Summary ===")
print(df.to_string(index=False))

# Quick comparison plot
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(df["grid"], df["qe"], "o-"); axes[0].set_xlabel("grid"); axes[0].set_ylabel("QE"); axes[0].set_title("Quantization Error")
axes[1].plot(df["grid"], df["te"], "o-"); axes[1].set_xlabel("grid"); axes[1].set_ylabel("TE"); axes[1].set_title("Topographic Error")
axes[2].plot(df["grid"], df["weighted_purity"], "o-"); axes[2].set_xlabel("grid"); axes[2].set_ylabel("purity"); axes[2].set_title("Weighted Label Purity")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "grid_sweep_summary.png"), dpi=150)
plt.close()

with open(os.path.join(LOG_DIR, "03_grid_sweep.log"), "w") as f:
    f.write("\n".join(log_lines))
print(f"\nSaved metrics to {MET_DIR}/grid_sweep.csv")
print(f"Saved figures to {FIG_DIR}/umatrix_grid*.png and grid_sweep_summary.png")