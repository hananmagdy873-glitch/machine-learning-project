# Methodology and validation limitations

This document records limitations visible in the current notebook workflow. It does not change the experiment or present unrerun results as corrected results.

## 1. Preprocessing is fitted before cross-validation

Notebook 03 fits outlier clipping thresholds, feature selection, `StandardScaler`, and PCA using the complete window dataset before notebook 07 runs 5-fold `GridSearchCV`. Held-out folds have therefore influenced the feature representation and scaling parameters. The current CV scores are not a fully independent estimate of the complete preprocessing-and-clustering pipeline.

**Recommended correction:** put learned preprocessing inside each fold: fit clipping, feature selection, scaling, and PCA on the training fold only, then transform its validation fold. Re-run model selection and regenerate the comparison table and GUI artifact.

## 2. Overlapping windows can cross random folds

Notebook 03 creates 200-sample windows with a 50-sample step (75% overlap). Notebook 07 currently uses shuffled random `KFold` splits. Neighboring windows can be very similar and can land in different folds, making validation easier than testing on genuinely unseen recordings.

**Recommended correction:** retain subject and recording/segment identifiers for every window and use group-aware validation (for example, `GroupKFold` or `GroupShuffleSplit`). Group by subject when the goal is generalization to unseen people, or by session/recording when the goal is generalization to unseen sessions.

## 3. Class-balanced sampling uses ground-truth labels

Notebook 07 constructs its tuning sample by drawing the same number of windows from each `activity_id`. Labels are not clustering features and are not passed to the estimator or silhouette scorer, but sample construction is label-informed. Disclose this when describing the experiment. A complementary label-independent sample would help assess sensitivity to this choice.

## 4. Different tuning procedures are used

K-Means, Bisecting K-Means, and GMM use 5-fold `GridSearchCV`. Agglomerative, DBSCAN, and HDBSCAN use direct `ParameterGrid` search on the fixed sample because they do not expose the same standard `predict()` interface for held-out rows. This is an in-sample internal search and must not be described as cross-validation.

## 5. GUI smoke test versus real-model test

The automated test creates a temporary synthetic K-Means bundle and uploads a tiny synthetic CSV. It checks the Streamlit upload/prediction/download path, but does not prove that the real trained PAMAP2 artifact is loadable or that its predictions are correct. Follow [GUI_TESTING.md](../GUI_TESTING.md) with the grouped pipeline artifact and `X_windows_raw.csv` before the demonstration.

## Recommended next experiment

1. Preserve subject and recording IDs when generating windows.
2. Split by the intended generalization unit (subject or recording).
3. Fit all learned preprocessing only on each training fold.
4. Use comparable validation groups and document the special handling required for transductive algorithms.
5. Evaluate the final model on a held-out group not used for tuning.
6. Regenerate metrics, plots, the GUI model, and this results summary.

Until this is run, the current metrics are useful exploratory comparisons, but should be presented with these limitations rather than as leakage-free generalization estimates.


## 6. Leakage-aware implementation added

The branch now includes `scripts/leakage_aware_validation.py`. It reads `X_windows_raw.csv` and `labels_windows.csv`, uses nested `GroupKFold` with `subject_id` as the grouping variable, and performs the following learned transformations inside each training fold:

1. 1st/99th percentile clipping.
2. Correlation-based feature filtering.
3. Standard scaling.
4. PCA retaining 95% of training-fold variance.
5. K-Means fitting and hyperparameter selection.

The inner search uses only training subjects. Each outer test fold contains held-out subjects and is used once for reporting internal and external metrics. The sample is not balanced using `activity_id`; labels are used only for external metrics and for the final cluster-to-activity interpretation mapping. The saved `final_model_grouped.joblib` is a complete raw-window-feature pipeline.

Run it after notebook 03:

```bash
python scripts/leakage_aware_validation.py --input-dir outputs --output-dir outputs/results/leakage_aware
```

It writes outer-fold metrics, a mean/std summary, and the full-data deployment bundle under `outputs/results/leakage_aware/`. The Streamlit app prefers this bundle when present and expects `X_windows_raw.csv`; otherwise it falls back to the original notebook 07 model and its PCA CSV input.

**Important:** this implementation has been added to the repository, but its full PAMAP2 training run and resulting metrics still need to be executed in the project's Colab/runtime environment. No new performance numbers are claimed here.


## 7. Scope of the corrected validation

The added nested GroupKFold script validates K-Means only, because K-Means supports prediction for previously unseen windows and is the selected GUI deployment model. The original six-algorithm comparison is retained as an exploratory in-sample/random-fold comparison and must not be described as having been corrected by this script. DBSCAN, HDBSCAN, and Agglomerative clustering do not provide the same straightforward inductive `predict` interface; their evaluation requires a separately specified transductive protocol or an explicit out-of-sample assignment method.
