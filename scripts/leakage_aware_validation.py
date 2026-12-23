"""Leakage-aware PAMAP2 clustering experiment.

Uses raw window features and subject-grouped nested cross-validation. All learned
preprocessing (quantile clipping, correlation filtering, scaling, PCA) is fitted
inside each training fold. Activity labels are never used to sample or fit clusters.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Learn per-feature clipping bounds from the training fold only."""
    def __init__(self, lower_quantile=0.01, upper_quantile=0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(X, self.lower_quantile, axis=0)
        self.upper_ = np.nanquantile(X, self.upper_quantile, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop highly correlated columns using training-fold correlations only."""
    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        corr = np.abs(np.corrcoef(X, rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        upper = np.triu(corr, k=1)
        self.keep_indices_ = np.flatnonzero(~(upper > self.threshold).any(axis=0))
        if len(self.keep_indices_) == 0:
            raise ValueError("Correlation filtering removed every feature.")
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_indices_]


def make_pipeline(random_state=42):
    return Pipeline([
        ("clip", QuantileClipper()),
        ("correlation", CorrelationFilter(threshold=0.95)),
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=0.95, svd_solver="full")),
        ("cluster", KMeans(n_init=10, random_state=random_state)),
    ])


def silhouette_scorer(estimator, X, y=None):
    """Score held-out rows in the fold-specific transformed feature space."""
    transformed = estimator[:-1].transform(X)
    labels = estimator.named_steps["cluster"].predict(transformed)
    if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= len(labels):
        return -1.0
    # Bound the quadratic silhouette calculation without using activity labels.
    return float(silhouette_score(
        transformed, labels, sample_size=min(3000, len(labels)), random_state=42
    ))


def purity_score(y_true, y_pred):
    table = pd.crosstab(pd.Series(y_pred), pd.Series(y_true))
    return float(table.max(axis=1).sum() / table.to_numpy().sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("../outputs"))
    parser.add_argument("--output-dir", type=Path, default=Path("../outputs/results/leakage_aware"))
    parser.add_argument("--outer-splits", type=int, default=3)
    parser.add_argument("--inner-splits", type=int, default=3)
    args = parser.parse_args()

    raw_path = args.input_dir / "X_windows_raw.csv"
    labels_path = args.input_dir / "labels_windows.csv"
    if not raw_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError(
            f"Expected {raw_path} and {labels_path}. Run notebook 03 first."
        )

    X_df = pd.read_csv(raw_path)
    metadata = pd.read_csv(labels_path)
    required_meta = {"activity_id", "subject_id"}
    if not required_meta.issubset(metadata.columns):
        raise ValueError(f"labels_windows.csv must contain {sorted(required_meta)}")
    if len(X_df) != len(metadata):
        raise ValueError("Raw features and metadata have different row counts.")
    if X_df.empty or X_df.isna().any().any():
        raise ValueError("Raw window features must be non-empty and contain no missing values.")

    X = X_df.to_numpy(dtype=float)
    y = metadata["activity_id"].to_numpy()
    groups = metadata["subject_id"].to_numpy()
    n_subjects = len(np.unique(groups))
    if n_subjects < args.outer_splits:
        raise ValueError("There are fewer unique subjects than outer CV splits.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    param_grid = {"cluster__n_clusters": [8, 10, 12, 14]}
    outer_cv = GroupKFold(n_splits=args.outer_splits)
    fold_rows = []

    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y, groups), start=1):
        train_groups = groups[train_idx]
        n_train_subjects = len(np.unique(train_groups))
        inner_n = min(args.inner_splits, n_train_subjects)
        if inner_n < 2:
            raise ValueError("Not enough training subjects for inner GroupKFold.")

        inner_cv = GroupKFold(n_splits=inner_n)
        search = GridSearchCV(
            estimator=make_pipeline(),
            param_grid=param_grid,
            scoring=silhouette_scorer,
            cv=inner_cv,
            refit=True,
            n_jobs=1,
            error_score="raise",
            return_train_score=False,
        )
        search.fit(X[train_idx], groups=train_groups)

        best = search.best_estimator_
        X_test_transformed = best[:-1].transform(X[test_idx])
        predicted = best.named_steps["cluster"].predict(X_test_transformed)
        n_predicted = len(np.unique(predicted))
        row = {
            "fold": fold,
            "train_subjects": ",".join(map(str, sorted(np.unique(groups[train_idx])))),
            "test_subjects": ",".join(map(str, sorted(np.unique(groups[test_idx])))),
            "best_params": str(search.best_params_),
            "inner_group_cv_silhouette": float(search.best_score_),
            "silhouette": float(silhouette_score(
                X_test_transformed, predicted,
                sample_size=min(3000, len(test_idx)), random_state=42
            )) if 1 < n_predicted < len(test_idx) else np.nan,
            "davies_bouldin": float(davies_bouldin_score(X_test_transformed, predicted))
                if 1 < n_predicted < len(test_idx) else np.nan,
            "calinski_harabasz": float(calinski_harabasz_score(X_test_transformed, predicted))
                if 1 < n_predicted < len(test_idx) else np.nan,
            "ARI": float(adjusted_rand_score(y[test_idx], predicted)),
            "NMI": float(normalized_mutual_info_score(y[test_idx], predicted)),
            "Purity": purity_score(y[test_idx], predicted),
            "test_windows": int(len(test_idx)),
        }
        fold_rows.append(row)
        print(
            f"Outer fold {fold}/{args.outer_splits}: "
            f"held-out subjects={row['test_subjects']} | "
            f"ARI={row['ARI']:.3f} | NMI={row['NMI']:.3f}"
        )

    fold_results = pd.DataFrame(fold_rows)
    fold_results.to_csv(args.output_dir / "outer_group_cv_results.csv", index=False)
    numeric = fold_results.select_dtypes(include="number").drop(columns=["fold", "test_windows"])
    numeric.agg(["mean", "std"]).to_csv(args.output_dir / "outer_group_cv_summary.csv")

    # Select hyperparameters with grouped CV on all subjects, then refit a full
    # raw-feature -> preprocessing -> KMeans pipeline for deployment.
    final_cv = GroupKFold(n_splits=min(args.inner_splits, n_subjects))
    final_search = GridSearchCV(
        estimator=make_pipeline(),
        param_grid=param_grid,
        scoring=silhouette_scorer,
        cv=final_cv,
        refit=True,
        n_jobs=1,
        error_score="raise",
    )
    final_search.fit(X, groups=groups)

    fitted = final_search.best_estimator_
    cluster_ids = fitted.named_steps["cluster"].labels_
    mapping_table = pd.crosstab(pd.Series(cluster_ids), pd.Series(y))
    cluster_to_activity = {
        int(cluster): int(activity)
        for cluster, activity in mapping_table.idxmax(axis=1).items()
    }
    activity_names = {
        1: "lying", 2: "sitting", 3: "standing", 4: "walking",
        5: "running", 6: "cycling", 7: "Nordic walking",
        9: "watching TV", 10: "computer work", 11: "car driving",
        12: "ascending stairs", 13: "descending stairs",
        16: "vacuum cleaning", 17: "ironing", 18: "folding laundry",
        19: "house cleaning", 20: "playing soccer", 24: "rope jumping",
    }
    bundle = {
        "model": fitted,
        "model_name": "Leakage-aware GroupKFold K-Means pipeline",
        "params": final_search.best_params_,
        "cluster_to_activity": cluster_to_activity,
        "activity_names": activity_names,
        "feature_columns": X_df.columns.tolist(),
        "input_type": "raw_window_features",
        "validation": "Nested GroupKFold grouped by subject_id; preprocessing fitted inside folds",
    }
    joblib.dump(bundle, args.output_dir / "final_model_grouped.joblib")
    print("\nSaved fold metrics and deployable raw-window pipeline to:", args.output_dir)
    print("Best full-data parameters:", final_search.best_params_)
    print("IMPORTANT: the mapping is for interpretation; outer-fold metrics above are the held-out evaluation.")


if __name__ == "__main__":
    main()
