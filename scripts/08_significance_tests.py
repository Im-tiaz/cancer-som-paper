"""
08_significance_tests.py
------------------------
Statistical tests on SOM vs. K-means stability differences.
Adds rigor to the paper's headline claims.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

MET_DIR = os.path.expanduser("~/cancer-som-paper/outputs/metrics")

# Load pairwise stability and vs-truth data
pw = pd.read_csv(os.path.join(MET_DIR, "pairwise_stability.csv"))
vt = pd.read_csv(os.path.join(MET_DIR, "vs_truth.csv"))

print("=" * 70)
print("PAIRWISE WITHIN-METHOD STABILITY: SOM vs K-means")
print("=" * 70)
for metric in ["nmi", "ari"]:
    som_vals = pw[pw.method == "SOM"][metric].values
    km_vals = pw[pw.method == "KMeans"][metric].values

    # Mann-Whitney U test (non-parametric, distributions differ in shape)
    u_stat, u_pval = stats.mannwhitneyu(som_vals, km_vals, alternative="two-sided")
    # Welch's t-test for completeness (effect size)
    t_stat, t_pval = stats.ttest_ind(som_vals, km_vals, equal_var=False)
    # Cohen's d effect size
    pooled_std = np.sqrt((som_vals.var(ddof=1) + km_vals.var(ddof=1)) / 2)
    cohens_d = (km_vals.mean() - som_vals.mean()) / pooled_std

    print(f"\n  {metric.upper()} (300 pairs each):")
    print(f"    SOM     mean={som_vals.mean():.4f}  std={som_vals.std():.4f}")
    print(f"    K-means mean={km_vals.mean():.4f}  std={km_vals.std():.4f}")
    print(f"    Mann-Whitney U: U={u_stat:.0f}, p={u_pval:.3e}")
    print(f"    Welch t-test:   t={t_stat:.2f}, p={t_pval:.3e}")
    print(f"    Cohen's d (favoring K-means): {cohens_d:.2f}")

print("\n" + "=" * 70)
print("AGREEMENT WITH GROUND-TRUTH LABELS (25 runs each)")
print("=" * 70)
for metric in ["nmi_vs_truth", "ari_vs_truth"]:
    som_vals = vt[vt.method == "SOM"][metric].values
    km_vals = vt[vt.method == "KMeans"][metric].values

    u_stat, u_pval = stats.mannwhitneyu(som_vals, km_vals, alternative="two-sided")
    t_stat, t_pval = stats.ttest_ind(som_vals, km_vals, equal_var=False)
    pooled_std = np.sqrt((som_vals.var(ddof=1) + km_vals.var(ddof=1)) / 2)
    cohens_d = (km_vals.mean() - som_vals.mean()) / pooled_std

    print(f"\n  {metric.upper().replace('_VS_TRUTH', '')} vs truth (25 each):")
    print(f"    SOM     mean={som_vals.mean():.4f}  std={som_vals.std():.4f}")
    print(f"    K-means mean={km_vals.mean():.4f}  std={km_vals.std():.4f}")
    print(f"    Mann-Whitney U: U={u_stat:.0f}, p={u_pval:.3e}")
    print(f"    Welch t-test:   t={t_stat:.2f}, p={t_pval:.3e}")
    print(f"    Cohen's d (favoring K-means): {cohens_d:.2f}")

print("\n" + "=" * 70)
print("INTERPRETATION GUIDE")
print("=" * 70)
print("Cohen's d effect size: 0.2=small, 0.5=medium, 0.8=large, >1.2=very large")
print("p < 0.001: very strong evidence of difference")
print("p < 0.05:  evidence of difference")

# Save for paper
with open(os.path.join(MET_DIR, "significance_tests.txt"), "w") as f:
    f.write("Significance test results - copy these into the paper.\n")
    f.write("See terminal output for full breakdown.\n")

print("\nDone.")