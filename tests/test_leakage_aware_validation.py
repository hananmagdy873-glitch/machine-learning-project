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


def test_full_grouped_validation_writes_held_out_results_and_model(tmp_path, monkeypatch):
    import joblib
    import pandas as pd

    from scripts import leakage_aware_validation as experiment

    rng = np.random.RandomState(7)
    feature_rows = []
    metadata_rows = []
    for subject_id in range(101, 110):
        for activity_id, center in ((1, -3.0), (4, 0.0), (17, 3.0)):
            values = rng.normal(loc=center, scale=0.35, size=(15, 8))
            feature_rows.extend(values)
            metadata_rows.extend(
                {"activity_id": activity_id, "subject_id": subject_id}
                for _ in range(len(values))
            )

    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "results"
    input_dir.mkdir()
    pd.DataFrame(feature_rows, columns=[f"feature_{i}" for i in range(8)]).to_csv(
        input_dir / "X_windows_raw.csv", index=False
    )
    pd.DataFrame(metadata_rows).to_csv(input_dir / "labels_windows.csv", index=False)

    monkeypatch.setattr(
        "sys.argv",
        [
            "leakage_aware_validation.py",
            "--input-dir", str(input_dir),
            "--output-dir", str(output_dir),
            "--outer-splits", "3",
            "--inner-splits", "3",
        ],
    )
    experiment.main()

    fold_results = pd.read_csv(output_dir / "outer_group_cv_results.csv")
    assert len(fold_results) == 3
    for row in fold_results.itertuples():
        train_subjects = set(map(int, row.train_subjects.split(",")))
        test_subjects = set(map(int, row.test_subjects.split(",")))
        assert train_subjects.isdisjoint(test_subjects)

    summary_path = output_dir / "outer_group_cv_summary.csv"
    model_path = output_dir / "final_model_grouped.joblib"
    assert summary_path.is_file()
    assert model_path.is_file()

    bundle = joblib.load(model_path)
    assert bundle["input_type"] == "raw_window_features"
    assert bundle["feature_columns"] == [f"feature_{i}" for i in range(8)]
