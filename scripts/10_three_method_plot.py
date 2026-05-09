"""
10_three_method_plot.py
-----------------------
Updated per-cancer trade-off figure including consensus K-means as a third
method. Replaces the earlier two-method version with a three-method
side-by-side comparison.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = os.path.expanduser("~/cancer-som-paper/data")
MET_DIR = os.path.expanduser("~/cancer-som-paper/outputs/metrics")
FIG_DIR = os.path.expanduser("~/cancer-som-paper/outputs/figures")

print("Loading aggregated per-cancer data ...")
agg = pd.read_csv(os.path.join(MET_DIR, "per_cancer_aggregated.csv"))
cons = pd.read_csv(os.path.join(MET_DIR, "consensus_per_cancer.csv"))

som = agg[agg.method == "som"].set_index("cancer")
km = agg[agg.method == "kmeans"].set_index("cancer")
cn = cons.set_index("cancer")

# Effective coverage per cancer
som["eff"] = som.pct_in_dom_mean * som.mean_dom_purity_mean
km["eff"] = (km.pct_in_dom_mean.fillna(0) * km.mean_dom_purity_mean.fillna(0))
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

# ---- Panel 1: capture rate (no error bars on consensus since it's deterministic)
ax = axes[0]
ax.bar(x - width, som.pct_in_dom_mean, width, yerr=som.pct_in_dom_std,
       label="SOM (20x20)", color="#7FB3D5", capsize=2, alpha=0.85)
ax.bar(x, km.pct_in_dom_mean.fillna(0), width,
       yerr=km.pct_in_dom_std.fillna(0),
       label="K-means single-run (k=20)", color="#F1948A", capsize=2, alpha=0.85)
ax.bar(x + width, cn.capture, width,
       label="K-means consensus (k=20)", color="#A98ED2", alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(order, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("% of class in dominant clusters/nodes")
ax.set_title("Class capture: SOM vs single-run K-means vs consensus K-means")
ax.legend(loc="upper right", fontsize=9)
ax.set_ylim(0, 1.05)
ax.grid(axis="y", alpha=0.3)

# ---- Panel 2: effective coverage
ax = axes[1]
ax.bar(x - width, som["eff"], width, label="SOM (20x20)",
       color="#7FB3D5", alpha=0.85)
ax.bar(x, km["eff"], width, label="K-means single-run",
       color="#F1948A", alpha=0.85)
ax.bar(x + width, cn["eff"], width, label="K-means consensus",
       color="#A98ED2", alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(order, rotation=45, ha="right", fontsize=9)
ax.set_ylabel("Effective coverage (capture x purity)")
ax.set_title("Effective coverage: combined capture rate weighted by dominant-cluster purity")
ax.legend(loc="upper right", fontsize=9)
ax.set_ylim(0, 1.0)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
out = os.path.join(FIG_DIR, "per_cancer_three_method.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved {out}")

# ---- Quick win/lose table
print("\n=== Effective coverage winner per cancer ===")
print(f"{'cancer':<12} {'n':>5} {'SOM':>7} {'KM_sr':>7} {'KM_cs':>7} {'winner':>10}")
for c in order:
    s = som.loc[c, "eff"]
    k_sr = km.loc[c, "eff"]
    k_cs = cn.loc[c, "eff"]
    vals = {"SOM": s, "KM_sr": k_sr, "KM_cs": k_cs}
    winner = max(vals, key=vals.get)
    print(f"{c:<12} {class_sizes[c]:>5} {s:>7.3f} {k_sr:>7.3f} {k_cs:>7.3f} {winner:>10}")

print("\nDone.")