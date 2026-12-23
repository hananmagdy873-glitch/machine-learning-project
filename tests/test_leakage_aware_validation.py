import numpy as np

from scripts.leakage_aware_validation import make_pipeline, silhouette_scorer


def test_fold_local_pipeline_fits_and_scores_synthetic_windows():
    rng = np.random.RandomState(42)
    # Nine synthetic subjects, three separated activity-like groups.
    rows = []
    for subject in range(101, 110):
        for cluster_center in (-4.0, 0.0, 4.0):
            rows.append(rng.normal(loc=cluster_center, scale=0.25, size=(12, 8)))
    X = np.vstack(rows)

    pipeline = make_pipeline()
    pipeline.set_params(cluster__n_clusters=3)
    pipeline.fit(X)

    transformed = pipeline[:-1].transform(X)
    predictions = pipeline.named_steps["cluster"].predict(transformed)

    assert transformed.shape[0] == X.shape[0]
    assert transformed.shape[1] >= 1
    assert len(predictions) == X.shape[0]
    assert np.isfinite(silhouette_scorer(pipeline, X))
    assert hasattr(pipeline.named_steps["clip"], "lower_")
    assert hasattr(pipeline.named_steps["correlation"], "keep_indices_")
