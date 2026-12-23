# PAMAP2 Real-Data Leakage-Aware Evaluation

This report records the run performed on the project's supplied PAMAP2 window files.

## Input validation

- `X_windows_raw.csv`: 38,478 rows × 136 raw window features.
- `labels_windows.csv`: 38,478 rows with `activity_id` and `subject_id`; row counts and order align with the feature file.
- Nine subjects: 101–109.
- Twelve activities: 1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24.
- No missing or infinite values in raw features; no missing metadata.

## Validation method

- Outer evaluation: 3-fold `GroupKFold` grouped by `subject_id`; each fold holds out three complete subjects.
- Inner model selection: 2-fold `GroupKFold`, also grouped by subject.
- Candidate KMeans cluster counts: 8, 10, 12, 14.
- Inner silhouette search uses a fixed random sample of up to 800 rows.
- KMeans uses 5 initializations.
- Clipping (1st/99th percentiles), correlation filtering (threshold 0.95), standardization, and PCA (95% variance) are fitted inside each training fold.
- `activity_id` is not used to fit clusters, select samples, or tune the model. It is used only for external evaluation metrics and, after evaluation, for the GUI's cluster-to-activity interpretation map.

## Outer held-out results

| Fold | Held-out subjects | Best K | Silhouette* | Davies–Bouldin | Calinski–Harabasz | ARI | NMI | Purity |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 104, 105, 107 | 8 | 0.2027 | 1.6667 | 2186.36 | 0.4516 | 0.6255 | 0.8641 |
| 2 | 101, 102, 109 | 10 | 0.2045 | 1.9815 | 1814.53 | 0.4424 | 0.6204 | 0.8068 |
| 3 | 103, 106, 108 | 12 | 0.1448 | 2.0374 | 2368.75 | 0.5475 | 0.6761 | 0.7963 |
| **Mean** | — | **10.0** | **0.1840** | **1.8952** | **2123.21** | **0.4805** | **0.6406** | **0.8224** |
| **Std** | — | **2.0** | **0.0339** | **0.1999** | **282.46** | **0.0582** | **0.0308** | **0.0365** |

*Silhouette is estimated on a fixed random sample of up to 1,000 held-out rows per fold.

## Deployment and limitations

- KMeans was evaluated because it can assign clusters to unseen windows and is compatible with the current GUI. This run does not re-evaluate all six original clustering algorithms.
- The deployable bundle is `outputs/results/leakage_aware/final_model_grouped.joblib`; it expects raw window features (`X_windows_raw.csv`) and applies preprocessing internally.
- The cluster-to-activity mapping is an interpretation aid built from all labels after outer evaluation. It is not a separately validated supervised classifier.
- The Streamlit UI itself was not launched as part of this real-data run because Streamlit was unavailable in the execution runtime. The saved model loaded successfully and generated predictions for all 38,478 real windows; the repository's existing automated GUI tests cover the app flow with synthetic fixtures.
- These subject-held-out results are not directly comparable to the earlier random-window benchmark because the split and preprocessing protocol differ.
