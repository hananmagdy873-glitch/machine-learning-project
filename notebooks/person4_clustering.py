"""
Person 4: K-Means, GMM, Bisecting K-Means (core logic, no GUI)

Input:
    X: Prepared features from Person 3 (after Scaling/PCA)
    y: Optional activity labels (used ONLY for evaluation, never as a feature)

Algorithms:
    1. K-Means
    2. Gaussian Mixture Model (GMM)
    3. Bisecting K-Means   (newer version of K-Means, bonus B1)

Evaluation:
    Silhouette (on a sample), Davies-Bouldin, Calinski-Harabasz
    ARI, NMI, Purity (when an activity label column is chosen)

The desktop app (Person 6) imports this file: person6_gui.py
"""

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, BisectingKMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

# ==========================================================
# CORE LOGIC (no GUI code, easy to test)
# ==========================================================

SEED = 42

METRIC_COLUMNS = ("Algorithm", "Clusters", "Silhouette", "Davies-Bouldin",
                  "Calinski-Harabasz", "ARI", "NMI", "Purity")
METRIC_KEYS = ("n_clusters", "silhouette", "davies_bouldin",
               "calinski_harabasz", "ARI", "NMI", "purity")


# ---------- algorithms ----------

def run_kmeans(X, k, seed=SEED):
    model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    return model.labels_, model


def run_gmm(X, k, covariance_type="full", seed=SEED):
    model = GaussianMixture(n_components=k, covariance_type=covariance_type,
                            n_init=3, random_state=seed).fit(X)
    return model.predict(X), model


def run_bisecting(X, k, strategy="biggest_inertia", seed=SEED):
    model = BisectingKMeans(n_clusters=k, bisecting_strategy=strategy,
                            random_state=seed, n_init=10).fit(X)
    return model.labels_, model


ALGOS = {
    "K-Means": run_kmeans,
    "GMM": run_gmm,
    "Bisecting K-Means": run_bisecting,
}


# ---------- metrics ----------

def purity(y_true, y_pred):
    table = pd.crosstab(y_pred, y_true)
    return table.max(axis=1).sum() / table.values.sum()


def evaluate(X, labels, y=None, sample=10000, seed=SEED):
    res = {"n_clusters": len(np.unique(labels))}
    found = res["n_clusters"]

    if 1 < found < len(X):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), min(sample, len(X)), replace=False)
        sampled = labels[idx]
        # Silhouette needs >= 2 clusters inside the sample
        if 1 < len(np.unique(sampled)) < len(idx):
            res["silhouette"] = silhouette_score(X[idx], sampled)
        else:
            res["silhouette"] = np.nan
        res["davies_bouldin"] = davies_bouldin_score(X, labels)
        res["calinski_harabasz"] = calinski_harabasz_score(X, labels)
    else:
        res["silhouette"] = res["davies_bouldin"] = res["calinski_harabasz"] = np.nan

    if y is not None:
        res["ARI"] = adjusted_rand_score(y, labels)
        res["NMI"] = normalized_mutual_info_score(y, labels)
        res["purity"] = purity(np.asarray(y), labels)
    return res


# ---------- data preparation ----------

def prepare_data(df, columns, label_col=None):
    """Return X, y, valid_mask. Rows with a missing label are dropped from X and y together."""
    if not columns:
        raise ValueError("Please select the prepared features.")
    if label_col and label_col in columns:
        raise ValueError("Activity label cannot be used as a feature.")

    feats = df[columns].replace([np.inf, -np.inf], np.nan)
    if feats.isna().any().any():
        raise ValueError("Selected features contain missing values. "
                         "Use the prepared dataset from Person 3.")
    X = feats.to_numpy(dtype=float)

    valid = np.ones(len(df), dtype=bool)
    y = None
    if label_col:
        s = df[label_col]
        valid = s.notna().to_numpy()
        X = X[valid]
        y = s[valid].to_numpy()

    if len(X) < 3:
        raise ValueError("Not enough samples.")
    return X, y, valid


# ---------- run / scan ----------

def cluster_all(X, y, k, algo_names, use_pca):
    """Run the chosen algorithms. Returns (results, 2D plot coordinates)."""
    results = {}
    for name in algo_names:
        labels, model = ALGOS[name](X, k)
        results[name] = {
            "labels": labels,
            "scores": evaluate(X, labels, y),
            "sizes": pd.Series(labels).value_counts().sort_index(),
        }
    if use_pca and X.shape[1] > 2:
        Z = PCA(2, random_state=SEED).fit_transform(X)
    elif X.shape[1] >= 2:
        Z = X[:, :2]
    else:
        Z = np.column_stack([X[:, 0], np.zeros(len(X))])
    return results, Z


def scan_k(X, ks=range(2, 16), y=None, algo_names=None):
    algo_names = algo_names or list(ALGOS)
    rows = []
    for k in ks:
        for name in algo_names:
            labels, model = ALGOS[name](X, k)
            r = {"algo": name, "k": k, **evaluate(X, labels, y)}
            if hasattr(model, "inertia_"):
                r["inertia"] = model.inertia_
            if name == "GMM":
                r["bic"], r["aic"] = model.bic(X), model.aic(X)
            rows.append(r)
    return pd.DataFrame(rows)


def metrics_dataframe(results):
    """One row per algorithm, fixed columns (missing ones become NaN)."""
    table = pd.DataFrame({n: r["scores"] for n, r in results.items()}).T
    return table.reindex(columns=list(METRIC_KEYS))
