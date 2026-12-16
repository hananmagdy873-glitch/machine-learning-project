# PAMAP2 Human Activity Pattern Clustering

This repository contains the PAMAP2 data preparation and clustering workflow.

## Project files

- `notebooks/01_data_loading_eda.ipynb`: initial data loading and exploration.
- `notebooks/02_cleaning.ipynb`: cleaning, scaling, and balanced sample preparation.
- `notebooks/03_windows_features_pca.ipynb`: window generation, feature extraction, scaling, and PCA from the original PAMAP2 Protocol `.dat` files.
- `notebooks/04_ K-Means, GMM, Bisecting K-Means`: core implementations for K-Means, GMM, and Bisecting K-Means.
- `notebooks/05_hierarchical_dbscan_hdbscan.ipynb`: hierarchical and density-based clustering comparison.
- `notebooks/07_final_comparison.ipynb`: GridSearchCV-based comparison of six clustering algorithms and export of the final model.
- `app.py`: Streamlit interface for applying the saved model to new PCA-feature CSV files.

## Google Drive layout

The Colab notebooks expect the project folder at:

```
MyDrive/ML_project/
    pamap2_sample_200k.csv
    outputs/
        X_windows_raw.csv
        X_windows_scaled.csv
        X_windows_pca.csv
        labels_windows.csv
```

The point-5 notebook saves its results under `MyDrive/ML_project/point5_results/`. The final comparison notebook saves its model under `MyDrive/ML_project/outputs/results/final_model.joblib`.

The generated CSV files and the original PAMAP2 dataset are kept in Google Drive and are not committed to this repository.

## Run the notebooks

Open the required notebook in Google Colab and run its cells in order. Since the prepared window/PCA files already exist in Drive, you can start the clustering stage with notebook 05 and then run notebook 07. Notebook 03 is only needed again if you want to regenerate the windows from the original Protocol `.dat` files.

## Run the GUI

1. Run all cells in `notebooks/07_final_comparison.ipynb`.
2. Download `final_model.joblib` from `MyDrive/ML_project/outputs/results/`.
3. Put it in this repository under `artifacts/final_model.joblib` (create the `artifacts` folder).
4. Install dependencies: `pip install -r requirements.txt`.
5. Start the interface: `streamlit run app.py`.
6. Upload `X_windows_pca.csv` or another CSV containing exactly the same PCA feature columns.

**Important limitation:** the GUI accepts prepared PCA-window features. It does not convert raw wearable-sensor time series into windows/features/PCA. Raw sensor input needs the full preprocessing pipeline and the fitted scaler/PCA objects.

## Evaluation notes

Clustering is unsupervised: activity labels are kept outside the feature matrix and used only for external evaluation and for assigning human-readable activity names to discovered clusters after fitting.
