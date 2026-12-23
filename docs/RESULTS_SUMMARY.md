# Final clustering results (notebook 07)

This table transcribes the saved output displayed by `notebooks/07_final_comparison.ipynb`. It reports the committed notebook output; this documentation update did not rerun the experiment.

| Model | Clusters | Coverage | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | ARI | NMI | Purity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K-Means | 12 | 1.000 | 0.178 | 1.829 | 780.397 | 0.462 | 0.634 | 0.635 |
| Bisecting K-Means | 10 | 1.000 | 0.163 | 2.203 | 814.545 | 0.533 | 0.668 | 0.686 |
| GMM | 10 | 1.000 | 0.165 | 2.053 | 774.690 | 0.480 | 0.676 | 0.638 |
| Agglomerative | 10 | 1.000 | 0.194 | 1.315 | 493.990 | 0.180 | 0.442 | 0.258 |
| DBSCAN | 10 | 0.912 | 0.329 | 1.046 | 351.884 | 0.038 | 0.300 | 0.242 |
| HDBSCAN | 14 | 0.550 | 0.320 | 1.156 | 860.292 | 0.462 | 0.734 | 0.679 |

## Interpretation

- **HDBSCAN ranks first overall** under the notebook's rule: lowest mean rank (1.667) across Silhouette, Davies-Bouldin, and Calinski-Harabasz among valid models.
- **DBSCAN has the highest Silhouette (0.329)** and lowest Davies-Bouldin (1.046), but low ARI/NMI/Purity and 8.794% noise.
- **HDBSCAN has the highest NMI (0.734) and Calinski-Harabasz (860.292)**, but only 55.0% coverage (44.992% noise).
- **Bisecting K-Means has the highest ARI (0.533) and Purity (0.686)** in this table.
- The GUI selects the best-ranked model that supports `predict()`; that is a separate deployment decision from the overall six-model ranking. Agglomerative, DBSCAN, and HDBSCAN do not expose the standard unseen-row prediction interface used by the app.

## Search details

- K-Means, Bisecting K-Means, and GMM use 5-fold `GridSearchCV`.
- Agglomerative, DBSCAN, and HDBSCAN use `ParameterGrid` on the fixed balanced search sample. This is an in-sample internal search, not cross-validation.
- `activity_id` is used to construct the class-balanced search sample and for external evaluation; it is not included in the feature matrix or clustering scorer.
- Scores are subject to the limitations in [METHODOLOGY_LIMITATIONS.md](METHODOLOGY_LIMITATIONS.md).

To reproduce the table, run notebooks 03 and 07 using the same prepared files. Notebook 07 writes `comparison.csv`, `results_table.md`, plots, and `final_model.joblib` to Google Drive under `outputs/results/`. These generated artifacts are not committed here.
