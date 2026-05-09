"""
11_render_high_quality_figures.py
---------------------------------
Re-render all paper figures at journal-submission quality:
  - 300 DPI PNG (raster fallback)
  - PDF (vector preferred for journals)

Outputs go to outputs/figures/hq/ alongside originals.

Figures regenerated (matching paper_draft_v2_3.tex):
  Section 4.1 Grid sweep:
    umatrix_grid15.png/.pdf
    umatrix_grid20.png/.pdf
    umatrix_grid25.png/.pdf
    umatrix_grid30.png/.pdf
  Section 4.2 Stability:
    stability_boxplot.png/.pdf
    vs_truth_boxplot.png/.pdf
  Section 4.3 Per-cancer three-method:
    per_cancer_three_method.png/.pdf
  Section 4.4 Global views:
    global_hit_map.png/.pdf
    global_dominant_label.png/.pdf
    global_purity_map.png/.pdf
  Section 4.5 Case studies:
    case_brain_density_and_purity.png/.pdf
    case_kidney_density_and_purity.png/.pdf
    case_pancreas_density_and_purity.png/.pdf
    case_uterus_density_and_purity.png/.pdf
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from minisom import MiniSom

# ============== CONFIG ==============
DATA_DIR = os.path.expanduser("~/cancer-som-paper/data")
MET_DIR = os.path.expanduser("~/cancer-som-paper/outputs/metrics")
MOD_DIR = os.path.expanduser("~/cancer-som-paper/outputs/models")
FIG_DIR = os.path.expanduser("~/cancer-som-paper/outputs/figures/hq")
os.makedirs(FIG_DIR, exist_ok=True)

# Journal-quality settings
DPI = 300
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
    "pdf.fonttype": 42,   # TrueType (editable text in PDFs)
    "ps.fonttype": 42,
})

def save_both(fig, name):
    """Save figure as both PNG (300 DPI) and PDF (vector)."""
    png_path = os.path.join(FIG_DIR, name + ".png")
    pdf_path = os.path.join(FIG_DIR, name + ".pdf")
    fig.savefig(png_path, dpi=DPI)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"  saved {name}.png + .pdf")

# ============== LOAD DATA ==============
print("Loading data ...")
X = np.load(os.path.join(DATA_DIR, "X.npy")).astype(np.float32)
y = np.load(os.path.join(DATA_DIR, "y_labels.npy"))
N, D = X.shape
print(f"  X: {X.shape}")

# ============== 1. GRID SWEEP U-MATRICES ==============
print("\n=== Grid sweep U-matrices (4 figures) ===")
grid_csv = pd.read_csv(os.path.join(MET_DIR, "grid_sweep.csv"))
for _, row in grid_csv.iterrows():
    g = int(row["grid"])
    weights_path = os.path.join(MOD_DIR, f"som_weights_grid{g}.npy")
    if not os.path.exists(weights_path):
        print(f"  WARN: missing {weights_path}, skipping grid {g}")
        continue
    W = np.load(weights_path)
    # Build a temp SOM and load weights so we can call distance_map()
    som = MiniSom(x=g, y=g, input_len=D, sigma=g/2.0, learning_rate=0.5,
                  neighborhood_function="gaussian", topology="rectangular",
                  random_seed=42)
    som._weights = W
    umat = som.distance_map()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(umat.T, cmap="bone_r", origin="lower")
    title = (f"U-Matrix, {g}x{g}, "
             f"QE={row['qe']:.2f} TE={row['te']:.3f} "
             f"purity={row['weighted_purity']:.3f}")
    ax.set_title(title)
    ax.set_xlabel("SOM x")
    ax.set_ylabel("SOM y")
    plt.colorbar(im, ax=ax, label="avg neighbor distance (norm.)")
    save_both(fig, f"umatrix_grid{g}")

# ============== 2. STABILITY BOXPLOTS (Section 4.2) ==============
print("\n=== Stability boxplots (2 figures) ===")
df_pw = pd.read_csv(os.path.join(MET_DIR, "pairwise_stability.csv"))
df_truth = pd.read_csv(os.path.join(MET_DIR, "vs_truth.csv"))

# Pairwise within-method
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, metric, title in zip(axes, ["nmi", "ari"],
                              ["Pairwise NMI", "Pairwise ARI"]):
    data = [df_pw[df_pw.method == "SOM"][metric].values,
            df_pw[df_pw.method == "KMeans"][metric].values]
    bp = ax.boxplot(data, tick_labels=["SOM\n(20x20, 400 nodes)", "K-means\n(k=20)"],
                    patch_artist=True, widths=0.5, showmeans=True,
                    meanprops={"marker": "D", "markerfacecolor": "white",
                               "markeredgecolor": "black", "markersize": 6})
    for patch, color in zip(bp["boxes"], ["#7FB3D5", "#F1948A"]):
        patch.set_facecolor(color); patch.set_alpha(0.85)
    ax.set_ylabel(metric.upper())
    ax.set_title(title + " (300 pairs per method)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_both(fig, "stability_boxplot")

# vs ground truth
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, metric, title in zip(axes, ["nmi_vs_truth", "ari_vs_truth"],
                              ["NMI vs ground-truth labels",
                               "ARI vs ground-truth labels"]):
    data = [df_truth[df_truth.method == "SOM"][metric].values,
            df_truth[df_truth.method == "KMeans"][metric].values]
    bp = ax.boxplot(data, tick_labels=["SOM", "K-means"],
                    patch_artist=True, widths=0.5, showmeans=True,
                    meanprops={"marker": "D", "markerfacecolor": "white",
                               "markeredgecolor": "black", "markersize": 6})
    for patch, color in zip(bp["boxes"], ["#7FB3D5", "#F1948A"]):
        patch.set_facecolor(color); patch.set_alpha(0.85)
    ax.set_ylabel(metric.upper().replace("_VS_TRUTH", ""))
    ax.set_title(title + " (25 runs per method)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_both(fig, "vs_truth_boxplot")

# ============== 3. PER-CANCER THREE-METHOD (Section 4.3) ==============
print("\n=== Per-cancer three-method comparison ===")
agg = pd.read_csv(os.path.join(MET_DIR, "per_cancer_aggregated.csv"))
cons = pd.read_csv(os.path.join(MET_DIR, "consensus_per_cancer.csv"))

som = agg[agg.method == "som"].set_index("cancer")
km = agg[agg.method == "kmeans"].set_index("cancer")
cn = cons.set_index("cancer")

som["eff"] = som.pct_in_dom_mean * som.mean_dom_purity_mean
km["eff"] = km.pct_in_dom_mean.fillna(0) * km.mean_dom_purity_mean.fillna(0)
cn["eff"] = cn.effective_coverage

class_sizes = {
    "squamous": 1507, "breast": 1153, "kidney": 974, "brain": 696,
    "colorectal": 659, "lung": 599, "thyroid": 553, "uterus": 530,
    "prostate": 525, "melanoma": 512, "liver": 455, "stomach": 433,
    "ovary": 357, "sarcoma": 320, "adrenal": 256, "leukemia": 199,
    "pancreas": 151, "testes": 110, "thymus": 106,
}
order = sorted(som.index, key=lambda c: -class_sizes[c])
som = som.loc[order]; km = km.loc[order]; cn = cn.loc[order]

x = np.arange(len(order))
width = 0.27

fig, axes = plt.subplots(2, 1, figsize=(13, 8.5))

# Capture rate
ax = axes[0]
ax.bar(x - width, som.pct_in_dom_mean, width, yerr=som.pct_in_dom_std,
       label="SOM (20x20)", color="#7FB3D5", capsize=2, alpha=0.85)
ax.bar(x, km.pct_in_dom_mean.fillna(0), width,
       yerr=km.pct_in_dom_std.fillna(0),
       label="K-means single-run (k=20)", color="#F1948A", capsize=2, alpha=0.85)
ax.bar(x + width, cn.capture, width,
       label="K-means consensus (k=20)", color="#A98ED2", alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(order, rotation=45, ha="right")
ax.set_ylabel("% of class in dominant clusters/nodes")
ax.set_title("Class capture: SOM vs single-run K-means vs consensus K-means")
ax.legend(loc="upper right")
ax.set_ylim(0, 1.05)
ax.grid(axis="y", alpha=0.3)

# Effective coverage
ax = axes[1]
ax.bar(x - width, som["eff"], width, label="SOM (20x20)",
       color="#7FB3D5", alpha=0.85)
ax.bar(x, km["eff"], width, label="K-means single-run",
       color="#F1948A", alpha=0.85)
ax.bar(x + width, cn["eff"], width, label="K-means consensus",
       color="#A98ED2", alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(order, rotation=45, ha="right")
ax.set_ylabel("Effective coverage (capture x purity)")
ax.set_title("Effective coverage: combined capture rate weighted by dominant-cluster purity")
ax.legend(loc="upper right")
ax.set_ylim(0, 1.0)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
save_both(fig, "per_cancer_three_method")

# ============== 4. GLOBAL SOM VIEWS (Section 4.4) ==============
# We need BMUs from the operating-point SOM (20x20, seed 42)
print("\n=== Global SOM views ===")
GRID = 20
W = np.load(os.path.join(MOD_DIR, "som_weights_grid20.npy"))
som = MiniSom(x=GRID, y=GRID, input_len=D, sigma=GRID/2.0, learning_rate=0.5,
              neighborhood_function="gaussian", topology="rectangular",
              random_seed=42)
som._weights = W
print("  Computing BMUs ...")
bmus = np.array([som.winner(x) for x in X])

# Build per-node summary
nodes = {}
for (bx, by), lab in zip(bmus, y):
    key = (int(bx), int(by))
    if key not in nodes:
        nodes[key] = {"hits": 0, "labels": []}
    nodes[key]["hits"] += 1
    nodes[key]["labels"].append(lab)

# Hit map
hit = np.zeros((GRID, GRID))
for (bx, by), info in nodes.items():
    hit[bx, by] = info["hits"]
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(hit.T, cmap="viridis", origin="lower")
ax.set_title("SOM Hit Map (20x20, all 10,095 samples)")
ax.set_xlabel("SOM x"); ax.set_ylabel("SOM y")
plt.colorbar(im, ax=ax, label="samples per node")
save_both(fig, "global_hit_map")

# Dominant label map
unique_cancers = sorted(np.unique(y))
cancer_to_idx = {c: i for i, c in enumerate(unique_cancers)}
dom_grid = np.full((GRID, GRID), -1, dtype=int)
purity_grid = np.full((GRID, GRID), np.nan)
for (bx, by), info in nodes.items():
    labs = info["labels"]
    uniq, cts = np.unique(labs, return_counts=True)
    di = cts.argmax()
    dom_grid[bx, by] = cancer_to_idx[uniq[di]]
    purity_grid[bx, by] = cts[di] / len(labs)

fig, ax = plt.subplots(figsize=(8.5, 6))
cmap = matplotlib.colormaps.get_cmap("tab20").resampled(len(unique_cancers))
masked = np.ma.masked_where(dom_grid < 0, dom_grid)
im = ax.imshow(masked.T, cmap=cmap, origin="lower",
               vmin=0, vmax=len(unique_cancers)-1)
ax.set_title("Dominant cancer label per SOM node (20x20)")
ax.set_xlabel("SOM x"); ax.set_ylabel("SOM y")
cbar = plt.colorbar(im, ax=ax, ticks=range(len(unique_cancers)))
cbar.ax.set_yticklabels(unique_cancers, fontsize=8)
save_both(fig, "global_dominant_label")

# Purity map
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(purity_grid.T, cmap="RdYlGn", origin="lower", vmin=0, vmax=1)
ax.set_title("Per-node label purity (20x20)")
ax.set_xlabel("SOM x"); ax.set_ylabel("SOM y")
plt.colorbar(im, ax=ax, label="purity (max class / hits)")
save_both(fig, "global_purity_map")

# ============== 5. CASE STUDIES (Section 4.5) ==============
print("\n=== Case studies (4 figures) ===")
case_studies = ["brain", "kidney", "pancreas", "uterus"]

# Per-node purity table for dominant-label lookups
dom_per_node = {}
for (bx, by), info in nodes.items():
    labs = info["labels"]
    uniq, cts = np.unique(labs, return_counts=True)
    di = cts.argmax()
    dom_per_node[(bx, by)] = (uniq[di], cts[di] / len(labs))

for c in case_studies:
    cls_idx = np.where(y == c)[0]
    cls_bmus = bmus[cls_idx]
    density = np.zeros((GRID, GRID))
    for bx, by in cls_bmus:
        density[bx, by] += 1
    pur_grid = np.full((GRID, GRID), np.nan)
    for (bx, by), (dl, p) in dom_per_node.items():
        if dl == c:
            pur_grid[bx, by] = p

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
    im0 = axes[0].imshow(density.T, cmap="magma", origin="lower")
    axes[0].set_title(f"{c.capitalize()} density on SOM (n={len(cls_idx)})")
    axes[0].set_xlabel("SOM x"); axes[0].set_ylabel("SOM y")
    plt.colorbar(im0, ax=axes[0], label=f"# {c} samples")

    im1 = axes[1].imshow(pur_grid.T, cmap="RdYlGn", origin="lower",
                         vmin=0, vmax=1)
    axes[1].set_title(f"{c.capitalize()}-dominant nodes: purity")
    axes[1].set_xlabel("SOM x"); axes[1].set_ylabel("SOM y")
    plt.colorbar(im1, ax=axes[1], label="purity")

    plt.tight_layout()
    save_both(fig, f"case_{c}_density_and_purity")

print("\n=== Done ===")
print(f"\nAll high-quality figures saved to {FIG_DIR}/")
print("Use the .pdf versions for journal submission (vector quality).")
print("Use .png versions for previews or platforms requiring raster.")