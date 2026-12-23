# PAMAP2 Human Activity Pattern Clustering

This repository contains the team's PAMAP2 data exploration, cleaning, time-window feature engineering, clustering comparisons, and Streamlit demo.

## Main files

- `notebooks/01_data_loading_eda.ipynb`: loads the 200,000-row sample and explores missing values, duplicates, activity balance, outliers, and correlations.
- `notebooks/02_cleaning.ipynb`: removes duplicates, separates labels from features, removes unsuitable columns, clips outliers, scales features, and creates a balanced sample. It saves cleaned outputs to Google Drive.
- `notebooks/03_windows_features_pca.ipynb`: loads the original PAMAP2 Protocol `.dat` recordings, handles missing sensor readings, creates time windows, extracts statistical features, clips outliers, removes highly correlated features, scales, applies PCA, and saves model inputs.
- `notebooks/05_hierarchical_dbscan_hdbscan.ipynb`: compares Agglomerative, DBSCAN, and HDBSCAN using a parameter grid and clustering metrics.
- `notebooks/07_final_comparison.ipynb`: compares six clustering models. K-Means, Bisecting K-Means, and GMM use 5-fold GridSearchCV; Agglomerative, DBSCAN, and HDBSCAN use a separately documented in-sample ParameterGrid search.
- `notebooks/04_kmeans_gmm_bisecting_kmeans.py`: reusable Python implementation of K-Means, GMM, and Bisecting K-Means (not a notebook and not part of the main notebook run order).
- `scripts/leakage_aware_validation.py`: leakage-aware experiment using nested subject-grouped cross-validation; preprocessing is fitted inside each training fold and labels are not used for sampling.
- `app.py`: Streamlit demo that accepts either raw window features (for the new leakage-aware pipeline) or prepared PCA-window features (for the original model).
- `docs/RESULTS_SUMMARY.md`: readable summary of the metrics currently saved in notebook 07.
- `docs/METHODOLOGY_LIMITATIONS.md`: known evaluation limitations and a recommended leakage-resistant validation design.

## Google Drive structure

The Colab workflow expects the project folder at `MyDrive/ML_project/`:

```
ML_project/
    pamap2_sample_200k.csv
    PAMAP2_Dataset/
        Protocol/
            subject101.dat
            ...
    outputs/
        X_clean.csv
        X_balanced.csv
        labels_clean.csv
        labels_balanced.csv
        X_windows_raw.csv
        X_windows_scaled.csv
        X_windows_pca.csv
        labels_windows.csv
        results/
            final_model.joblib
```

Notebook 03 searches for the original `subject*.dat` files under `ML_project/`. If absent, it downloads the official PAMAP2 archive from UCI and extracts the Protocol recordings into `ML_project/PAMAP2_Dataset/Protocol/`. The first run needs an internet connection and enough Google Drive storage.

Generated CSVs, raw `.dat` files, and the trained model are intentionally not committed; keep them in Google Drive or another controlled artifact location. A tracked results summary is included so reviewers can inspect the reported comparison without downloading the full dataset.

## Recommended run order

1. Run notebook 01 for data exploration.
2. Run notebook 02 for row-level cleaning and balancing.
3. Run notebook 03 to generate time-window, scaled, and PCA feature files. This requires original Protocol `.dat` recordings; the 200,000-row sample is not a substitute because it does not preserve the full time sequence.
4. Run notebook 05 for the hierarchical and density-based model comparison.
5. Run notebook 07 for the original six-model comparison, metrics, and original PCA-input model.
6. For a subject-held-out validation and a raw-window deployment pipeline, run `python scripts/leakage_aware_validation.py --input-dir outputs --output-dir outputs/results/leakage_aware` after notebook 03. This experiment can take longer because it performs nested grouped cross-validation.

Notebook 05 uses a direct `ParameterGrid` search for hierarchical and density-based algorithms. In notebook 07, K-Means, Bisecting K-Means, and GMM use genuine 5-fold `GridSearchCV`. Agglomerative, DBSCAN, and HDBSCAN do not provide a standard `predict()` method for unseen rows, so they use a separate `ParameterGrid` search scored on the balanced search sample. This is an in-sample internal search, not cross-validation.

**Sampling detail:** notebook 07 uses `activity_id` to construct a class-balanced search sample. The label is not included in the feature matrix or passed to the clustering estimator or silhouette scorer, but the sampling procedure is label-informed.

## Run the GUI

1. Install dependencies with `pip install -r requirements.txt`.
2. Run notebook 07 and ensure `final_model.joblib` is saved under `outputs/results/`.
3. Alternatively, copy that model to `artifacts/final_model.joblib`.
4. Start the app with `streamlit run app.py`.
5. Upload `X_windows_pca.csv` or a CSV containing the same PCA feature columns used to fit the saved model.

The app automatically prefers `outputs/results/leakage_aware/final_model_grouped.joblib` when it exists. That model accepts `X_windows_raw.csv` and applies its fitted preprocessing pipeline. If it is absent, the app falls back to the original model, which expects `X_windows_pca.csv`. Neither model accepts raw sensor readings; window creation is still performed by notebook 03. See [GUI_TESTING.md](GUI_TESTING.md) for a local/Colab test procedure.

## Evaluation and interpretation

The notebooks report internal metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz) and external comparison metrics (ARI, NMI, Purity). Ground-truth `activity_id` and `subject_id` are kept outside the feature matrix and used for sampling, evaluation, and interpretation, not as clustering input features.

The current notebook 07 output ranks HDBSCAN first by mean rank across the three internal metrics. It does not win every metric: DBSCAN has the highest Silhouette, while HDBSCAN has higher NMI and Calinski-Harabasz. The GUI model is selected separately from models that support `predict()`. See [docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md).

The original notebook 07 scores have limitations: preprocessing/PCA are fitted before CV, and 75%-overlapping windows are randomly split across folds. The new script provides a separate nested GroupKFold experiment grouped by subject, with clipping, correlation filtering, scaling and PCA fitted inside each fold. Treat the two result sets as separate experiments; do not replace the old reported metrics until the new script has completed successfully. Details: [docs/METHODOLOGY_LIMITATIONS.md](docs/METHODOLOGY_LIMITATIONS.md).

## GUI tests

GitHub Actions runs a smoke test using a temporary synthetic model and sample CSV. It checks the Streamlit upload/prediction/download path, but is not an end-to-end test of the trained PAMAP2 model. Follow [GUI_TESTING.md](GUI_TESTING.md) to test the actual grouped pipeline with the real `X_windows_raw.csv`.


**Scope of the new validation:** the subject-grouped nested validation currently re-evaluates K-Means, the model family used for the deployable GUI pipeline. It does not retroactively make the original six-algorithm comparison leakage-free. The original six-model table remains a separate exploratory comparison; density/hierarchical models that do not implement `predict` need a clearly defined transductive evaluation or a different deployment strategy before claiming subject-held-out prediction performance.
