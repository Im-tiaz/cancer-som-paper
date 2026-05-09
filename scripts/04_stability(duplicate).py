"""
04_stability.py
---------------
Day 3: Stability analysis. Train N_SEEDS SOMs and N_SEEDS K-means runs
on the FULL data with different random seeds. Compute pairwise NMI/ARI
within each method. Save assignments, metrics, and summary statistics.

Runtime: ~7-9 hours total (mostly SOM training).
Designed to be RESUMABLE - if interrupted, rerunning skips completed seeds.
"""
import os, time, json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score as nmi
from sklearn.metrics import adjusted_rand_score as ari
from minisom import MiniSom

DATA_DIR = os.path.expanduser("~/cancer-som-paper/data")
MET_DIR = os.path.expanduser("~/cancer-som-paper/outputs/metrics")
LOG_DIR = os.path.expanduser("~/cancer-som-paper/outputs/logs")
ASS_DIR = os.path.expanduser("~/cancer-som-paper/outputs/metrics/assignments")
for d in (MET_DIR, LOG_DIR, ASS_DIR):
    os.makedirs(d, exist_ok=True)

# -------- CONFIG --------
N_SEEDS = 25
SEEDS = list(range(1000, 1000 + N_SEEDS))  # 1000..1024
GRID = 20
N_ITER = 20000
LR = 0.5
KMEANS_K = 20  # match Part 1
# ------------------------

print("Loading data ...")
X = np.load(os.path.join(DATA_DIR, "X.npy")).astype(np.float32)
y = np.load(os.path.join(DATA_DIR, "y_labels.npy"))
N, D = X.shape
print(f"  X: {X.shape}")

# Map labels to integers for NMI/ARI vs ground truth
y_uniq = np.unique(y)
y_to_i = {c: i for i, c in enumerate(y_uniq)}
y_int = np.array([y_to_i[c] for c in y])

# ---------- SOM runs ----------
print(f"\n=== SOM runs (N={N_SEEDS}, grid {GRID}x{GRID}) ===")
som_records = []
for seed in SEEDS:
    out_path = os.path.join(ASS_DIR, f"som_seed{seed}.npy")
    if os.path.exists(out_path):
        print(f"  seed={seed}: already done, skipping")
        continue

    print(f"  seed={seed}: training ...", end=" ", flush=True)
    t1 = time.time()
    som = MiniSom(
        x=GRID, y=GRID, input_len=D,
        sigma=GRID/2.0, learning_rate=LR,
        neighborhood_function="gaussian",
        topology="rectangular",
        random_seed=seed,
    )
    som.pca_weights_init(X)
    som.train_random(X, num_iteration=N_ITER, verbose=False)
    train_time = time.time() - t1

    # Assignments: each sample -> flat node index (0..GRID*GRID-1)
    bmus = np.array([som.winner(x) for x in X])
    assign = bmus[:, 0] * GRID + bmus[:, 1]
    np.save(out_path, assign)

    qe = som.quantization_error(X)
    te = som.topographic_error(X)
    print(f"done in {train_time:.0f}s  QE={qe:.2f}  TE={te:.4f}")

    som_records.append({
        "method": "SOM", "seed": seed,
        "qe": qe, "te": te, "train_time_s": train_time,
        "n_clusters_used": len(np.unique(assign)),
    })

if som_records:
    df_som = pd.DataFrame(som_records)
    out_csv = os.path.join(MET_DIR, "som_per_run.csv")
    if os.path.exists(out_csv):
        old = pd.read_csv(out_csv)
        df_som = pd.concat([old, df_som], ignore_index=True).drop_duplicates("seed", keep="last")
    df_som.to_csv(out_csv, index=False)

# ---------- K-means runs ----------
print(f"\n=== K-means runs (N={N_SEEDS}, k={KMEANS_K}) ===")
km_records = []
for seed in SEEDS:
    out_path = os.path.join(ASS_DIR, f"kmeans_seed{seed}.npy")
    if os.path.exists(out_path):
        continue

    t1 = time.time()
    km = KMeans(n_clusters=KMEANS_K, random_state=seed, n_init=1, max_iter=300)
    assign = km.fit_predict(X)
    train_time = time.time() - t1
    np.save(out_path, assign)

    inertia = km.inertia_
    print(f"  seed={seed}: inertia={inertia:.0f}  time={train_time:.1f}s")
    km_records.append({
        "method": "KMeans", "seed": seed,
        "inertia": inertia, "train_time_s": train_time,
    })

if km_records:
    df_km = pd.DataFrame(km_records)
    out_csv = os.path.join(MET_DIR, "kmeans_per_run.csv")
    if os.path.exists(out_csv):
        old = pd.read_csv(out_csv)
        df_km = pd.concat([old, df_km], ignore_index=True).drop_duplicates("seed", keep="last")
    df_km.to_csv(out_csv, index=False)

# ---------- Pairwise stability ----------
print("\n=== Pairwise stability (NMI/ARI) ===")

def load_all(method):
    out = {}
    for seed in SEEDS:
        p = os.path.join(ASS_DIR, f"{method}_seed{seed}.npy")
        if os.path.exists(p):
            out[seed] = np.load(p)
    return out

som_assigns = load_all("som")
km_assigns = load_all("kmeans")
print(f"  Loaded {len(som_assigns)} SOM runs, {len(km_assigns)} KMeans runs")

def pairwise(assigns):
    seeds = sorted(assigns.keys())
    rows = []
    for i, s1 in enumerate(seeds):
        for s2 in seeds[i+1:]:
            n = nmi(assigns[s1], assigns[s2])
            a = ari(assigns[s1], assigns[s2])
            rows.append({"seed_a": s1, "seed_b": s2, "nmi": n, "ari": a})
    return pd.DataFrame(rows)

# vs ground truth
def vs_truth(assigns, y_int):
    rows = []
    for s, a in assigns.items():
        rows.append({"seed": s, "nmi_vs_truth": nmi(y_int, a), "ari_vs_truth": ari(y_int, a)})
    return pd.DataFrame(rows)

df_som_pw = pairwise(som_assigns); df_som_pw["method"] = "SOM"
df_km_pw = pairwise(km_assigns);  df_km_pw["method"] = "KMeans"
df_pw = pd.concat([df_som_pw, df_km_pw], ignore_index=True)
df_pw.to_csv(os.path.join(MET_DIR, "pairwise_stability.csv"), index=False)

df_som_t = vs_truth(som_assigns, y_int); df_som_t["method"] = "SOM"
df_km_t = vs_truth(km_assigns, y_int);  df_km_t["method"] = "KMeans"
df_truth = pd.concat([df_som_t, df_km_t], ignore_index=True)
df_truth.to_csv(os.path.join(MET_DIR, "vs_truth.csv"), index=False)

# Summary stats
print("\n=== STABILITY SUMMARY (pairwise within method) ===")
for m in ["SOM", "KMeans"]:
    sub = df_pw[df_pw.method == m]
    print(f"  {m}:  NMI mean={sub.nmi.mean():.4f} std={sub.nmi.std():.4f}  "
          f"ARI mean={sub.ari.mean():.4f} std={sub.ari.std():.4f}  (n_pairs={len(sub)})")

print("\n=== AGREEMENT WITH GROUND-TRUTH LABELS ===")
for m in ["SOM", "KMeans"]:
    sub = df_truth[df_truth.method == m]
    print(f"  {m}:  NMI vs truth mean={sub.nmi_vs_truth.mean():.4f} std={sub.nmi_vs_truth.std():.4f}  "
          f"ARI vs truth mean={sub.ari_vs_truth.mean():.4f} std={sub.ari_vs_truth.std():.4f}")

print("\nDone. CSVs written to outputs/metrics/")