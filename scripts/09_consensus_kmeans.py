"""
09_consensus_kmeans.py
----------------------
Consensus K-means: aggregate the 25 saved K-means assignments into a
co-assignment matrix, then hierarchically cluster it into 20 final
clusters. Compare this consensus partition against the per-run
K-means partitions and the SOM partitions, both for stability and
for per-cancer effective coverage.

Output:
  - outputs/metrics/consensus_kmeans_assignment.npy
  - outputs/metrics/consensus_summary.csv
  - prints headline numbers to terminal
"""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import normalized_mutual_info_score as nmi
from sklearn.metrics import adjusted_rand_score as ari

DATA_DIR = os.path.expanduser("~/cancer-som-paper/data")
ASS_DIR = os.path.expanduser("~/cancer-som-paper/outputs/metrics/assignments")
MET_DIR = os.path.expanduser("~/cancer-som-paper/outputs/metrics")

# -------- Load --------
print("Loading data and per-run K-means assignments ...")
y = np.load(os.path.join(DATA_DIR, "y_labels.npy"))
N = len(y)
K = 20
SEEDS = list(range(1000, 1025))

km_assigns = []
for s in SEEDS:
    p = os.path.join(ASS_DIR, f"kmeans_seed{s}.npy")
    km_assigns.append(np.load(p))
km_assigns = np.stack(km_assigns)  # shape (25, 10095)
print(f"  km_assigns: {km_assigns.shape}")

# -------- Co-assignment matrix --------
# co[i,j] = fraction of runs where samples i and j are in the same cluster
print("\nBuilding co-assignment matrix (memory-efficient: int16, in-place) ...")
print(f"  Allocating {N*N*2/1e9:.2f} GB ...")
co = np.zeros((N, N), dtype=np.int16)

for r, assign in enumerate(km_assigns):
    # For each cluster, mark all (i,j) where both belong to that cluster.
    # This is O(sum_c n_c^2) per run instead of O(N^2).
    for c in range(K):
        idx = np.where(assign == c)[0]
        if len(idx) == 0:
            continue
        # idx[:,None] vs idx[None,:] gives the (i,j) pairs to increment
        co[np.ix_(idx, idx)] += 1
    if (r+1) % 5 == 0:
        print(f"  processed {r+1}/{len(km_assigns)} runs")

print(f"  co matrix populated, max={co.max()}, dtype={co.dtype}")

# Convert to float distance: 1 - co_assignment_fraction
n_runs = len(km_assigns)
print("\nBuilding distance matrix (1 - co/n_runs) ...")
dist = 1.0 - (co.astype(np.float32) / n_runs)
del co  # free memory

# -------- Hierarchical clustering on distance matrix --------
print(f"\nHierarchical clustering (n_clusters={K}, linkage=average) ...")
agg = AgglomerativeClustering(
    n_clusters=K,
    metric="precomputed",
    linkage="average",
)
consensus_assign = agg.fit_predict(dist)
del dist
print(f"  consensus assignment: {consensus_assign.shape}, "
      f"unique={len(np.unique(consensus_assign))}")

np.save(os.path.join(MET_DIR, "consensus_kmeans_assignment.npy"), consensus_assign)

# -------- Compare consensus to per-run K-means and to SOM --------
print("\n=== STABILITY OF CONSENSUS K-MEANS ===")
print("(Note: consensus is a single deterministic partition built from 25 runs)")

# Agreement of consensus vs each individual run
nmi_vs_runs = [nmi(consensus_assign, a) for a in km_assigns]
ari_vs_runs = [ari(consensus_assign, a) for a in km_assigns]
print(f"  Consensus vs per-run K-means: "
      f"NMI={np.mean(nmi_vs_runs):.3f}+/-{np.std(nmi_vs_runs):.3f}  "
      f"ARI={np.mean(ari_vs_runs):.3f}+/-{np.std(ari_vs_runs):.3f}  (n=25)")

# Agreement vs ground-truth
y_uniq = np.unique(y)
y_to_i = {c: i for i, c in enumerate(y_uniq)}
y_int = np.array([y_to_i[c] for c in y])
nmi_truth = nmi(y_int, consensus_assign)
ari_truth = ari(y_int, consensus_assign)
print(f"  Consensus vs ground-truth: NMI={nmi_truth:.4f}, ARI={ari_truth:.4f}")

# -------- Per-cancer effective coverage on consensus --------
def per_cancer_effective(assign, y, cancers):
    rows = []
    for c in cancers:
        cls_mask = (y == c)
        n_c = cls_mask.sum()
        # Find clusters where c is dominant
        cluster_dom = {}
        for cid in np.unique(assign):
            mask = assign == cid
            labs = y[mask]
            uniq, cts = np.unique(labs, return_counts=True)
            di = cts.argmax()
            cluster_dom[cid] = (uniq[di], int(cts[di]), int(mask.sum()))
        dom_clusters = [cid for cid, (dl, _, _) in cluster_dom.items() if dl == c]
        if not dom_clusters or n_c == 0:
            rows.append({"cancer": c, "n": int(n_c),
                         "capture": 0.0, "purity": np.nan,
                         "effective_coverage": 0.0})
            continue
        captured = sum(cluster_dom[cid][1] for cid in dom_clusters)
        capture = captured / n_c
        purity = float(np.mean([cluster_dom[cid][1] / cluster_dom[cid][2]
                                for cid in dom_clusters]))
        rows.append({"cancer": c, "n": int(n_c),
                     "capture": capture, "purity": purity,
                     "effective_coverage": capture * purity})
    return pd.DataFrame(rows)

print("\n=== Per-cancer effective coverage: CONSENSUS K-MEANS ===")
cancers = sorted(np.unique(y))
df_cons = per_cancer_effective(consensus_assign, y, cancers)
df_cons.to_csv(os.path.join(MET_DIR, "consensus_per_cancer.csv"), index=False)

# Compare to SOM aggregated and per-run K-means aggregated
agg_csv = os.path.join(MET_DIR, "per_cancer_aggregated.csv")
agg = pd.read_csv(agg_csv)
agg_som = agg[agg.method == "som"].set_index("cancer")
agg_km = agg[agg.method == "kmeans"].set_index("cancer")

class_sizes = {c: int((y == c).sum()) for c in cancers}
order = sorted(cancers, key=lambda c: -class_sizes[c])

print(f"\n{'cancer':<12} {'n':>5} {'SOM_eff':>9} {'KM_eff':>9} {'Cons_eff':>10}")
print("-" * 55)
for c in order:
    n = class_sizes[c]
    som_eff = (agg_som.loc[c, "pct_in_dom_mean"] *
               agg_som.loc[c, "mean_dom_purity_mean"])
    km_eff = ((agg_km.loc[c, "pct_in_dom_mean"] or 0) *
              (agg_km.loc[c, "mean_dom_purity_mean"] if not pd.isna(
                  agg_km.loc[c, "mean_dom_purity_mean"]) else 0))
    cons_eff = df_cons.set_index("cancer").loc[c, "effective_coverage"]
    print(f"{c:<12} {n:>5} {som_eff:>9.3f} {km_eff:>9.3f} {cons_eff:>10.3f}")

print("\nDone.")