"""
07_stability_plots.py
---------------------
Generate the headline stability comparison figure(s) for the paper:
  1. Pairwise NMI/ARI distributions (boxplot, SOM vs K-means)
  2. Per-cancer % in dominant nodes/clusters (paired bar chart)
  3. Per-cancer effective coverage (% captured x purity)

Inputs (already saved):
  outputs/metrics/pairwise_stability.csv
  outputs/metrics/vs_truth.csv
  outputs/metrics/per_cancer_aggregated.csv
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MET_DIR = os.path.expanduser("~/cancer-som-paper/outputs/metrics")
FIG_DIR = os.path.expanduser("~/cancer-som-paper/outputs/figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ---------- Figure 1: Pairwise stability boxplots ----------
print("Loading pairwise stability ...")
df = pd.read_csv(os.path.join(MET_DIR, "pairwise_stability.csv"))
print(df.groupby("method")[["nmi", "ari"]].agg(["mean", "std"]))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, metric, title in zip(axes, ["nmi", "ari"], ["Pairwise NMI", "Pairwise ARI"]):
    data = [df[df.method == "SOM"][metric].values,
            df[df.method == "KMeans"][metric].values]
    bp = ax.boxplot(data, labels=["SOM\n(20x20, 400 nodes)", "K-means\n(k=20)"],
                    patch_artist=True, widths=0.5, showmeans=True,
                    meanprops={"marker": "D", "markerfacecolor": "white",
                               "markeredgecolor": "black", "markersize": 6})
    colors = ["#7FB3D5", "#F1948A"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax.set_ylabel(metric.upper())
    ax.set_title(title + " (300 pairs per method)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
out1 = os.path.join(FIG_DIR, "stability_boxplot.png")
plt.savefig(out1, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved {out1}")

# ---------- Figure 2: Agreement with ground truth ----------
print("\nLoading vs_truth ...")
dft = pd.read_csv(os.path.join(MET_DIR, "vs_truth.csv"))
print(dft.groupby("method")[["nmi_vs_truth", "ari_vs_truth"]].agg(["mean", "std"]))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, metric, title in zip(axes, ["nmi_vs_truth", "ari_vs_truth"],
                              ["NMI vs ground-truth labels", "ARI vs ground-truth labels"]):
    data = [dft[dft.method == "SOM"][metric].values,
            dft[dft.method == "KMeans"][metric].values]
    bp = ax.boxplot(data, labels=["SOM", "K-means"],
                    patch_artist=True, widths=0.5, showmeans=True,
                    meanprops={"marker": "D", "markerfacecolor": "white",
                               "markeredgecolor": "black", "markersize": 6})
    for patch, color in zip(bp["boxes"], ["#7FB3D5", "#F1948A"]):
        patch.set_facecolor(color); patch.set_alpha(0.8)
    ax.set_ylabel(metric.upper().replace("_VS_TRUTH", ""))
    ax.set_title(title + " (25 runs per method)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
out2 = os.path.join(FIG_DIR, "vs_truth_boxplot.png")
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved {out2}")

# ---------- Figure 3: Per-cancer trade-off ----------
print("\nLoading per_cancer_aggregated ...")
dfc = pd.read_csv(os.path.join(MET_DIR, "per_cancer_aggregated.csv"))
som = dfc[dfc.method == "som"].set_index("cancer").sort_index()
km = dfc[dfc.method == "kmeans"].set_index("cancer").sort_index()

# Effective coverage = pct_in_dom * purity
som_eff = som.pct_in_dom_mean * som.mean_dom_purity_mean
km_eff = (km.pct_in_dom_mean.fillna(0) * km.mean_dom_purity_mean.fillna(0))

# Sort by class size for readability
class_sizes = {
    "squamous": 1507, "breast": 1153, "kidney": 974, "brain": 696,
    "colorectal": 659, "lung": 599, "thyroid": 553, "uterus": 530,
    "prostate": 525, "melanoma": 512, "liver": 455, "stomach": 433,
    "ovary": 357, "sarcoma": 320, "adrenal": 256, "leukemia": 199,
    "pancreas": 151, "testes": 110, "thymus": 106,
}
order = sorted(som.index, key=lambda c: -class_sizes[c])
som = som.loc[order]
km = km.loc[order]
som_eff = som_eff.loc[order]
km_eff = km_eff.loc[order]

x = np.arange(len(order))
width = 0.38

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# Top: % in dominant clusters/nodes
ax = axes[0]
ax.bar(x - width/2, som.pct_in_dom_mean, width, yerr=som.pct_in_dom_std,
       label="SOM (20x20)", color="#7FB3D5", capsize=2, alpha=0.85)
ax.bar(x + width/2, km.pct_in_dom_mean.fillna(0), width,
       yerr=km.pct_in_dom_std.fillna(0),
       label="K-means (k=20)", color="#F1948A", capsize=2, alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(order, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("% of class in dominant clusters/nodes")
ax.set_title("Class capture: SOM vs K-means (mean +/- std across 25 runs each)")
ax.legend(loc="upper right")
ax.set_ylim(0, 1.05)
ax.grid(axis="y", alpha=0.3)

# Bottom: Effective coverage = capture * purity
ax = axes[1]
ax.bar(x - width/2, som_eff, width, label="SOM (20x20)",
       color="#7FB3D5", alpha=0.85)
ax.bar(x + width/2, km_eff, width, label="K-means (k=20)",
       color="#F1948A", alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(order, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("Effective coverage\n(capture x purity)")
ax.set_title("Combined metric: capture rate weighted by dominant-cluster purity")
ax.legend(loc="upper right")
ax.set_ylim(0, 1.0)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
out3 = os.path.join(FIG_DIR, "per_cancer_tradeoff.png")
plt.savefig(out3, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved {out3}")

# ---------- Print headline numbers for the paper ----------
print("\n" + "=" * 60)
print("HEADLINE NUMBERS FOR PAPER (paste into draft):")
print("=" * 60)
for m in ["SOM", "KMeans"]:
    sub = df[df.method == m]
    print(f"  {m}: pairwise NMI = {sub.nmi.mean():.3f} +/- {sub.nmi.std():.3f}  "
          f"ARI = {sub.ari.mean():.3f} +/- {sub.ari.std():.3f}  "
          f"(n_pairs={len(sub)})")
print()
for m in ["SOM", "KMeans"]:
    sub = dft[dft.method == m]
    print(f"  {m}: NMI_truth = {sub.nmi_vs_truth.mean():.3f} +/- {sub.nmi_vs_truth.std():.3f}  "
          f"ARI_truth = {sub.ari_vs_truth.mean():.3f} +/- {sub.ari_vs_truth.std():.3f}")

# How many minority-class cancers does SOM uniquely surface?
print("\nMinority-class coverage analysis:")
print(f"{'cancer':<12} {'n':>6} {'SOM_eff':>9} {'KM_eff':>9} {'winner':>10}")
print("-" * 50)
for c in order:
    n = class_sizes[c]
    se = som_eff.loc[c]
    ke = km_eff.loc[c]
    winner = "SOM" if se > ke + 0.02 else ("KM" if ke > se + 0.02 else "tie")
    print(f"{c:<12} {n:>6} {se:>9.3f} {ke:>9.3f} {winner:>10}")