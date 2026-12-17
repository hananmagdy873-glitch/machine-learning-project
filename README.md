# PAMAP2 Human Activity Pattern Clustering

This repository contains the team's PAMAP2 data exploration, cleaning, time-window feature engineering, clustering comparisons, and Streamlit demo.

## Main files

- `notebooks/01_data_loading_eda.ipynb`: loads the 200,000-row sample and explores missing values, duplicates, activity balance, outliers, and correlations.
- `notebooks/02_cleaning.ipynb`: removes duplicates, separates labels from features, removes unsuitable columns, clips outliers, scales features, and creates a balanced sample. It saves cleaned outputs to Google Drive.
- `notebooks/03_windows_features_pca.ipynb`: loads the original PAMAP2 Protocol `.dat` recordings, handles missing sensor readings, creates time windows, extracts statistical features, clips outliers, removes highly correlated features, scales, applies PCA, and saves the model inputs.
- `notebooks/05_hierarchical_dbscan_hdbscan.ipynb`: compares Agglomerative, DBSCAN, and HDBSCAN using a parameter grid and clustering metrics.
- `notebooks/07_final_comparison.ipynb`: uses 5-fold GridSearchCV for K-Means, Bisecting K-Means, and GMM; uses a clearly labelled internal ParameterGrid search for Agglomerative, DBSCAN, and HDBSCAN; evaluates all six models and exports a GUI-ready model.
- `app.py`: Streamlit demo that accepts prepared PCA-window features and displays predicted clusters / activity names.

There is no separate notebook 04 in the current main branch; the K-Means, Bisecting K-Means, and GMM comparison is included in notebook 07.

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

Notebook 03 searches for the original `subject*.dat` files under `ML_project/`. If they are not present, its first setup cell downloads the official PAMAP2 archive from UCI and extracts the Protocol recordings into `ML_project/PAMAP2_Dataset/Protocol/`. It creates the `outputs` folder automatically. The first run therefore needs an internet connection and enough free Google Drive storage for the original recordings.

## Recommended run order

1. Run notebook 01 for data exploration.
2. Run notebook 02 for row-level cleaning and balancing.
3. Run notebook 03 to generate the time-window, scaled, and PCA feature files. This step requires the original Protocol `.dat` files; the 200,000-row sample is not a substitute because it does not preserve the full time sequence.
4. Run notebook 05 for the hierarchical and density-based model comparison.
5. Run notebook 07 for the final six-model comparison, metrics, and deployable model.

Notebook 05 uses a direct `ParameterGrid` search for the hierarchical and density-based algorithms. In notebook 07, K-Means, Bisecting K-Means, and GMM use genuine 5-fold `GridSearchCV`: each fold is fitted on training rows and scored on held-out rows using predicted cluster labels. Agglomerative, DBSCAN, and HDBSCAN do not provide a standard `predict()` method for unseen rows, so they use a separate `ParameterGrid` search scored on the balanced search sample. This is an in-sample internal search, not cross-validation; the notebook labels this distinction explicitly. The activity labels are not used for hyperparameter tuning.

## Run the GUI

1. Install dependencies with `pip install -r requirements.txt`.
2. Run notebook 07 and ensure `final_model.joblib` is saved under `outputs/results/`.
3. Alternatively, copy that model to `artifacts/final_model.joblib`.
4. Start the app with `streamlit run app.py`.
5. Upload `X_windows_pca.csv` or a CSV containing the same PCA feature columns used to fit the saved model.

The app checks both supported model locations. It expects prepared PCA-window features; it does not transform raw sensor readings into windows or apply the original scaler/PCA pipeline itself.

## Evaluation

The clustering notebooks report internal metrics such as Silhouette, Davies-Bouldin, and Calinski-Harabasz, and external comparison metrics such as ARI and NMI. Ground-truth `activity_id` and `subject_id` are kept outside the feature matrix and are used for evaluation and interpretation, not as clustering inputs.
