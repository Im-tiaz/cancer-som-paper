"""
04_stability.py (v2.1 - vectorized BMU, no thread caps)
"""
import os, time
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

N_SEEDS = 25
SEEDS = list(range(1000, 1000 + N_SEEDS))
GRID = 20
N_ITER = 20000
LR = 0.5
KMEANS_K = 20

print("Loading data ...", flush=True)
X = np.load(os.path.join(DATA_DIR, "X.npy")).astype(np.float32)
y = np.load(os.path.join(DATA_DIR, "y_labels.npy"))
N, D = X.shape
print(f"  X: {X.shape}", flush=True)

y_uniq = np.unique(y)
y_to_i = {c: i for i, c in enumerate(y_uniq)}
y_int = np.array([y_to_i[c] for c in y])

def vectorized_bmus(weights, X, batch=512):
    gx, gy, D = weights.shape
    W = weights.reshape(gx * gy, D)
    W_sq = (W * W).sum(axis=1)
    flat_idx = np.empty(X.shape[0], dtype=np.int32)
    for start in range(0, X.shape[0], batch):
        end = min(start + batch, X.shape[0])
        Xb = X[start:end]
        Xb_sq = (Xb * Xb).sum(axis=1, keepdims=True)
        dist2 = Xb_sq + W_sq[None, :] - 2.0 * Xb @ W.T
        flat_idx[start:end] = np.argmin(dist2, axis=1)
    return flat_idx

def quantization_error_vec(weights, X, batch=512):
    gx, gy, D = weights.shape
    W = weights.reshape(gx * gy, D)
    W_sq = (W * W).sum(axis=1)
    total = 0.0
    for start in range(0, X.shape[0], batch):
        end = min(start + batch, X.shape[0])
        Xb = X[start:end]
        Xb_sq = (Xb * Xb).sum(axis=1, keepdims=True)
        dist2 = Xb_sq + W_sq[None, :] - 2.0 * Xb @ W.T
        np.maximum(dist2, 0, out=dist2)
        total += np.sqrt(dist2.min(axis=1)).sum()
    return total / X.shape[0]

print(f"\n=== SOM runs (N={N_SEEDS}, grid {GRID}x{GRID}) ===", flush=True)
som_records = []
for seed in SEEDS:
    out_path = os.path.join(ASS_DIR, f"som_seed{seed}.npy")
    if os.path.exists(out_path):
        print(f"  seed={seed}: already done, skipping", flush=True)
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
    print(f"trained in {train_time:.0f}s,", end=" ", flush=True)

    t2 = time.time()
    weights = som.get_weights()
    assign = vectorized_bmus(weights, X)
    qe = quantization_error_vec(weights, X)
    sub = np.random.default_rng(seed).choice(N, size=min(5000, N), replace=False)
    te = som.topographic_error(X[sub])
    bmu_time = time.time() - t2
    np.save(out_path, assign)
    print(f"BMU+metrics in {bmu_time:.0f}s  QE={qe:.2f}  TE={te:.4f}", flush=True)

    som_records.append({
        "method": "SOM", "seed": seed,
        "qe": qe, "te": te,
        "train_time_s": train_time, "bmu_time_s": bmu_time,
        "n_clusters_used": len(np.unique(assign)),
    })

if som_records:
    df_som = pd.DataFrame(som_records)
    out_csv = os.path.join(MET_DIR, "som_per_run.csv")
    if os.path.exists(out_csv):
        old = pd.read_csv(out_csv)
        df_som = pd.concat([old, df_som], ignore_index=True).drop_duplicates("seed", keep="last")
    df_som.to_csv(out_csv, index=False)

print(f"\n=== K-means runs (N={N_SEEDS}, k={KMEANS_K}) ===", flush=True)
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
    print(f"  seed={seed}: inertia={km.inertia_:.0f}  time={train_time:.1f}s", flush=True)
    km_records.append({
        "method": "KMeans", "seed": seed,
        "inertia": km.inertia_, "train_time_s": train_time,
    })

if km_records:
    df_km = pd.DataFrame(km_records)
    out_csv = os.path.join(MET_DIR, "kmeans_per_run.csv")
    if os.path.exists(out_csv):
        old = pd.read_csv(out_csv)
        df_km = pd.concat([old, df_km], ignore_index=True).drop_duplicates("seed", keep="last")
    df_km.to_csv(out_csv, index=False)

print("\n=== Pairwise stability (NMI/ARI) ===", flush=True)

def load_all(method):
    out = {}
    for seed in SEEDS:
        p = os.path.join(ASS_DIR, f"{method}_seed{seed}.npy")
        if os.path.exists(p):
            out[seed] = np.load(p)
    return out

som_assigns = load_all("som")
km_assigns = load_all("kmeans")
print(f"  SOM runs loaded: {len(som_assigns)}, KMeans: {len(km_assigns)}", flush=True)

def pairwise(assigns):
    seeds = sorted(assigns.keys())
    rows = []
    for i, s1 in enumerate(seeds):
        for s2 in seeds[i+1:]:
            rows.append({"seed_a": s1, "seed_b": s2,
                         "nmi": nmi(assigns[s1], assigns[s2]),
                         "ari": ari(assigns[s1], assigns[s2])})
    return pd.DataFrame(rows)

def vs_truth(assigns, y_int):
    rows = []
    for s, a in assigns.items():
        rows.append({"seed": s,
                     "nmi_vs_truth": nmi(y_int, a),
                     "ari_vs_truth": ari(y_int, a)})
    return pd.DataFrame(rows)

df_som_pw = pairwise(som_assigns); df_som_pw["method"] = "SOM"
df_km_pw = pairwise(km_assigns);  df_km_pw["method"] = "KMeans"
df_pw = pd.concat([df_som_pw, df_km_pw], ignore_index=True)
df_pw.to_csv(os.path.join(MET_DIR, "pairwise_stability.csv"), index=False)

df_som_t = vs_truth(som_assigns, y_int); df_som_t["method"] = "SOM"
df_km_t = vs_truth(km_assigns, y_int);  df_km_t["method"] = "KMeans"
df_truth = pd.concat([df_som_t, df_km_t], ignore_index=True)
df_truth.to_csv(os.path.join(MET_DIR, "vs_truth.csv"), index=False)

print("\n=== STABILITY SUMMARY ===", flush=True)
for m in ["SOM", "KMeans"]:
    sub = df_pw[df_pw.method == m]
    print(f"  {m}:  NMI={sub.nmi.mean():.4f}+/-{sub.nmi.std():.4f}  "
          f"ARI={sub.ari.mean():.4f}+/-{sub.ari.std():.4f}  (n_pairs={len(sub)})", flush=True)

print("\n=== AGREEMENT WITH GROUND-TRUTH ===", flush=True)
for m in ["SOM", "KMeans"]:
    sub = df_truth[df_truth.method == m]
    print(f"  {m}:  NMI_truth={sub.nmi_vs_truth.mean():.4f}+/-{sub.nmi_vs_truth.std():.4f}  "
          f"ARI_truth={sub.ari_vs_truth.mean():.4f}+/-{sub.ari_vs_truth.std():.4f}", flush=True)

print("\nDone.", flush=True)