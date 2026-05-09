"""
06_aggregate_per_cancer.py
--------------------------
Compute per-cancer purity statistics aggregated across all 25 SOM runs
and 25 K-means runs. For each cancer type, reports:
  - mean +/- std of "% of class samples in dominant nodes/clusters"
  - mean +/- std of "average dominant-cluster purity"

This produces the table for Section 4.5 of the paper.
"""
import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.expanduser("~/cancer-som-paper/data")
ASS_DIR = os.path.expanduser("~/cancer-som-paper/outputs/metrics/assignments")
MET_DIR = os.path.expanduser("~/cancer-som-paper/outputs/metrics")

print("Loading labels ...")
y = np.load(os.path.join(DATA_DIR, "y_labels.npy"))
unique_cancers = sorted(np.unique(y))
print(f"  {len(y)} samples across {len(unique_cancers)} cancer types")

def per_cancer_stats(assign, y, cancers):
    """Return dict: cancer -> (pct_in_dom, mean_dom_purity)."""
    out = {}
    for c in cancers:
        cls_mask = (y == c)
        cls_assign = assign[cls_mask]
        if len(cls_assign) == 0:
            out[c] = (np.nan, np.nan)
            continue
        # For each cluster, count members and find dominant label
        cluster_dom = {}  # cluster_id -> (dom_label, dom_count, total)
        for cid in np.unique(assign):
            mask = assign == cid
            labs = y[mask]
            uniq, cts = np.unique(labs, return_counts=True)
            dom_idx = cts.argmax()
            cluster_dom[cid] = (uniq[dom_idx], int(cts[dom_idx]), int(mask.sum()))
        # Find clusters where this cancer is dominant
        dom_clusters = [cid for cid, (dl, _, _) in cluster_dom.items() if dl == c]
        # % of class in dominant clusters
        if not dom_clusters:
            out[c] = (0.0, np.nan)
            continue
        captured = 0
        for cid in dom_clusters:
            _, dom_cnt, _ = cluster_dom[cid]
            captured += dom_cnt
        pct_in_dom = captured / cls_mask.sum()
        # Mean dominant-cluster purity
        purities = [cluster_dom[cid][1] / cluster_dom[cid][2] for cid in dom_clusters]
        mean_purity = float(np.mean(purities))
        out[c] = (pct_in_dom, mean_purity)
    return out

def aggregate(method):
    seeds = sorted([int(f.split("seed")[1].split(".")[0])
                    for f in os.listdir(ASS_DIR) if f.startswith(method + "_seed")])
    print(f"\n{method}: {len(seeds)} runs")
    all_pct = {c: [] for c in unique_cancers}
    all_pur = {c: [] for c in unique_cancers}
    for s in seeds:
        a = np.load(os.path.join(ASS_DIR, f"{method}_seed{s}.npy"))
        stats = per_cancer_stats(a, y, unique_cancers)
        for c, (p, pur) in stats.items():
            if not np.isnan(p):
                all_pct[c].append(p)
            if not np.isnan(pur):
                all_pur[c].append(pur)
    rows = []
    for c in unique_cancers:
        p_arr = np.array(all_pct[c]) if all_pct[c] else np.array([np.nan])
        u_arr = np.array(all_pur[c]) if all_pur[c] else np.array([np.nan])
        rows.append({
            "cancer": c, "method": method,
            "n_runs": len(all_pct[c]),
            "pct_in_dom_mean": p_arr.mean(),
            "pct_in_dom_std": p_arr.std(),
            "mean_dom_purity_mean": u_arr.mean(),
            "mean_dom_purity_std": u_arr.std(),
        })
    return pd.DataFrame(rows)

df_som = aggregate("som")
df_km = aggregate("kmeans")
df = pd.concat([df_som, df_km], ignore_index=True)
out_csv = os.path.join(MET_DIR, "per_cancer_aggregated.csv")
df.to_csv(out_csv, index=False)
print(f"\nSaved {out_csv}")

# Pretty print side-by-side comparison
print("\n=== Per-cancer aggregated stats ===\n")
print(f"{'cancer':<12} {'SOM_pct':<14} {'SOM_pur':<14} {'KM_pct':<14} {'KM_pur':<14}")
print("-" * 70)
for c in unique_cancers:
    s = df_som[df_som.cancer == c].iloc[0]
    k = df_km[df_km.cancer == c].iloc[0]
    print(f"{c:<12} "
          f"{s.pct_in_dom_mean:.3f}±{s.pct_in_dom_std:.3f}   "
          f"{s.mean_dom_purity_mean:.3f}±{s.mean_dom_purity_std:.3f}   "
          f"{k.pct_in_dom_mean:.3f}±{k.pct_in_dom_std:.3f}   "
          f"{k.mean_dom_purity_mean:.3f}±{k.mean_dom_purity_std:.3f}")