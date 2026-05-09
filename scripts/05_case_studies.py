"""
05_case_studies.py
------------------
Generate per-cancer case study figures using the 20x20 SOM trained
during the grid sweep (seed=42, saved as som_weights_grid20.npy).

Outputs:
  outputs/figures/global_label_map.png
  outputs/figures/global_hit_map.png
  outputs/figures/global_dominant_label.png
  outputs/figures/case_<cancer>_density.png  (one per case study)
  outputs/figures/case_<cancer>_purity_distribution.png
  outputs/metrics/per_cancer_purity.csv
  outputs/metrics/per_node_summary.csv
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from minisom import MiniSom

DATA_DIR = os.path.expanduser("~/cancer-som-paper/data")
FIG_DIR = os.path.expanduser("~/cancer-som-paper/outputs/figures")
MET_DIR = os.path.expanduser("~/cancer-som-paper/outputs/metrics")
MOD_DIR = os.path.expanduser("~/cancer-som-paper/outputs/models")
os.makedirs(FIG_DIR, exist_ok=True); os.makedirs(MET_DIR, exist_ok=True)

GRID = 20
CASE_STUDIES = ["brain", "kidney", "pancreas", "uterus"]

print("Loading data and SOM weights ...")
X = np.load(os.path.join(DATA_DIR, "X.npy")).astype(np.float32)
y = np.load(os.path.join(DATA_DIR, "y_labels.npy"))
N, D = X.shape
print(f"  X: {X.shape}")

W = np.load(os.path.join(MOD_DIR, "som_weights_grid20.npy"))
print(f"  Weights: {W.shape}")

# Reconstruct a MiniSom and load weights so .winner() works
som = MiniSom(x=GRID, y=GRID, input_len=D,
              sigma=GRID/2.0, learning_rate=0.5,
              neighborhood_function="gaussian", topology="rectangular",
              random_seed=42)
som._weights = W  # MiniSom stores weights internally as ._weights

print("Computing BMUs for all samples ...")
bmus = np.array([som.winner(x) for x in X])  # shape (N, 2)

# Build a per-node summary table
print("Building per-node summary ...")
nodes = {}
for i, ((bx, by), lab) in enumerate(zip(bmus, y)):
    key = (int(bx), int(by))
    if key not in nodes:
        nodes[key] = {"hits": 0, "labels": []}
    nodes[key]["hits"] += 1
    nodes[key]["labels"].append(lab)

rows = []
for (bx, by), info in nodes.items():
    labs = info["labels"]
    uniq, cts = np.unique(labs, return_counts=True)
    dom_idx = cts.argmax()
    dom_label = uniq[dom_idx]
    purity = cts[dom_idx] / len(labs)
    rows.append({
        "node_x": bx, "node_y": by,
        "hits": info["hits"],
        "dominant_label": dom_label,
        "dominant_count": int(cts[dom_idx]),
        "purity": purity,
        "n_labels_present": len(uniq),
    })
df_nodes = pd.DataFrame(rows).sort_values(["node_x", "node_y"]).reset_index(drop=True)
df_nodes.to_csv(os.path.join(MET_DIR, "per_node_summary.csv"), index=False)
print(f"  Saved per_node_summary.csv  (n_nonempty_nodes={len(df_nodes)})")

# ---------- Per-cancer purity table ----------
print("\nPer-cancer purity table ...")
unique_cancers = sorted(np.unique(y))
cancer_rows = []
for c in unique_cancers:
    cls_idx = np.where(y == c)[0]
    cls_bmus = bmus[cls_idx]
    flat_nodes = cls_bmus[:, 0] * GRID + cls_bmus[:, 1]
    n_samples = len(cls_idx)
    n_nodes_used = len(np.unique(flat_nodes))
    # Of nodes where this cancer dominates, what fraction of class samples are captured?
    dom_nodes = df_nodes[df_nodes.dominant_label == c]
    captured = 0
    for _, r in dom_nodes.iterrows():
        node_key = (r.node_x, r.node_y)
        labs = nodes[node_key]["labels"]
        captured += sum(1 for l in labs if l == c)
    pct_in_dom_nodes = captured / n_samples if n_samples > 0 else 0.0
    avg_dom_purity = dom_nodes.purity.mean() if len(dom_nodes) else np.nan
    cancer_rows.append({
        "cancer": c,
        "n_samples": n_samples,
        "n_unique_bmus": n_nodes_used,
        "n_dominant_nodes": len(dom_nodes),
        "pct_class_in_dominant_nodes": pct_in_dom_nodes,
        "avg_dominant_node_purity": avg_dom_purity,
    })
df_cancer = pd.DataFrame(cancer_rows).sort_values("cancer")
df_cancer.to_csv(os.path.join(MET_DIR, "per_cancer_purity.csv"), index=False)
print(df_cancer.to_string(index=False))

# ---------- Global figures ----------
print("\nGenerating global figures ...")

# Hit map
hit = np.zeros((GRID, GRID))
for (bx, by), info in nodes.items():
    hit[bx, by] = info["hits"]
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(hit.T, cmap="viridis", origin="lower")
ax.set_title("SOM Hit Map (20x20, all 10,095 samples)")
ax.set_xlabel("SOM x"); ax.set_ylabel("SOM y")
plt.colorbar(im, ax=ax, label="samples per node")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "global_hit_map.png"), dpi=150)
plt.close()

# Dominant label map (colored by cancer type)
cancer_to_idx = {c: i for i, c in enumerate(unique_cancers)}
dom_grid = np.full((GRID, GRID), -1, dtype=int)
for _, r in df_nodes.iterrows():
    dom_grid[int(r.node_x), int(r.node_y)] = cancer_to_idx[r.dominant_label]

fig, ax = plt.subplots(figsize=(8, 6))
cmap = cm.get_cmap("tab20", len(unique_cancers))
masked = np.ma.masked_where(dom_grid < 0, dom_grid)
im = ax.imshow(masked.T, cmap=cmap, origin="lower",
               vmin=0, vmax=len(unique_cancers)-1)
ax.set_title("Dominant cancer label per SOM node (20x20)")
ax.set_xlabel("SOM x"); ax.set_ylabel("SOM y")
cbar = plt.colorbar(im, ax=ax, ticks=range(len(unique_cancers)))
cbar.ax.set_yticklabels(unique_cancers, fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "global_dominant_label.png"), dpi=150)
plt.close()

# Purity heatmap
pur = np.full((GRID, GRID), np.nan)
for _, r in df_nodes.iterrows():
    pur[int(r.node_x), int(r.node_y)] = r.purity
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(pur.T, cmap="RdYlGn", origin="lower", vmin=0, vmax=1)
ax.set_title("Per-node label purity (20x20)")
ax.set_xlabel("SOM x"); ax.set_ylabel("SOM y")
plt.colorbar(im, ax=ax, label="purity (max class / hits)")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "global_purity_map.png"), dpi=150)
plt.close()

# ---------- Per-cancer case study figures ----------
print("\nGenerating per-cancer case study figures ...")
for c in CASE_STUDIES:
    cls_idx = np.where(y == c)[0]
    if len(cls_idx) == 0:
        print(f"  WARN: no samples for {c}")
        continue
    cls_bmus = bmus[cls_idx]
    density = np.zeros((GRID, GRID))
    for bx, by in cls_bmus:
        density[bx, by] += 1

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    im0 = axes[0].imshow(density.T, cmap="magma", origin="lower")
    axes[0].set_title(f"{c.capitalize()} density on SOM (n={len(cls_idx)})")
    axes[0].set_xlabel("SOM x"); axes[0].set_ylabel("SOM y")
    plt.colorbar(im0, ax=axes[0], label=f"# {c} samples")

    # Show purity for nodes where this cancer dominates
    dom_nodes = df_nodes[df_nodes.dominant_label == c]
    pur_grid = np.full((GRID, GRID), np.nan)
    for _, r in dom_nodes.iterrows():
        pur_grid[int(r.node_x), int(r.node_y)] = r.purity
    im1 = axes[1].imshow(pur_grid.T, cmap="RdYlGn", origin="lower", vmin=0, vmax=1)
    axes[1].set_title(f"{c.capitalize()}-dominant nodes: purity")
    axes[1].set_xlabel("SOM x"); axes[1].set_ylabel("SOM y")
    plt.colorbar(im1, ax=axes[1], label="purity")

    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"case_{c}_density_and_purity.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  saved {out}")

print("\n=== Case study generation complete ===")
print(f"Figures: {FIG_DIR}/")
print(f"Tables:  {MET_DIR}/per_cancer_purity.csv, per_node_summary.csv")