from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="PAMAP2 Activity Clustering", page_icon="🏃", layout="wide")
st.title("PAMAP2 Human Activity Clustering")
st.write(
    "Upload a CSV containing the window-feature columns expected by the loaded clustering pipeline. "
    "The app predicts a cluster and maps it to the most common activity in that cluster."
)

MODEL_CANDIDATES = [
    Path("outputs/results/leakage_aware/final_model_grouped.joblib"),
    Path("artifacts/final_model.joblib"),
    Path("outputs/results/final_model.joblib"),
]
MODEL_PATH = next((path for path in MODEL_CANDIDATES if path.is_file()), None)

if MODEL_PATH is None:
    st.error("Model file not found. Run notebook 07 or the leakage-aware validation script first.")
    st.info("Expected one of: " + ", ".join(str(path) for path in MODEL_CANDIDATES))
    st.stop()

try:
    bundle = joblib.load(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load the model file: {exc}")
    st.stop()

if not isinstance(bundle, dict):
    st.error("The model file has an unexpected format. Re-run the model-training step to export the model bundle.")
    st.stop()

model = bundle.get("model")
required = bundle.get("feature_columns")
cluster_to_activity = bundle.get("cluster_to_activity", {})
activity_names = bundle.get("activity_names", {})
model_name = bundle.get("model_name", "Clustering model")

if model is None or not isinstance(required, (list, tuple)) or not required:
    st.error(
        "The saved model is missing its estimator or PCA feature-column metadata. "
        "Re-run notebook 07 after updating it."
    )
    st.stop()

if not callable(getattr(model, "predict", None)):
    st.error("The saved clustering model cannot predict new rows, so it cannot be used by this GUI.")
    st.stop()

if not isinstance(cluster_to_activity, dict) or not isinstance(activity_names, dict):
    st.error("The activity-mapping information in the saved model is invalid. Re-run the model-training step.")
    st.stop()

st.success(f"Model loaded: {model_name}")
st.caption(f"Model file: {MODEL_PATH} · Expected input features: {len(required)}")
input_type = bundle.get("input_type", "pca_window_features")
if input_type == "raw_window_features":
    input_filename = "X_windows_raw.csv"
    input_description = (
        "Upload X_windows_raw.csv from the project's outputs folder. "
        "The saved pipeline performs clipping, feature filtering, scaling and PCA itself."
    )
    uploader_label = "Choose raw window-features CSV"
else:
    input_filename = "X_windows_pca.csv"
    input_description = (
        "Upload X_windows_pca.csv from the project's outputs folder, "
        "or another CSV with exactly the same PCA feature columns. Raw sensor readings are not accepted."
    )
    uploader_label = "Choose PCA features CSV"

st.info("Input requirement: " + input_description)
uploaded = st.file_uploader(uploader_label, type=["csv"])

if uploaded is not None:
    try:
        data = pd.read_csv(uploaded)
        missing = [column for column in required if column not in data.columns]
        extra = [column for column in data.columns if column not in required]

        if missing:
            st.error(
                f"Missing {len(missing)} required feature column(s): "
                f"{', '.join(map(str, missing[:10]))}"
            )
            st.stop()

        if data.empty:
            st.warning("The uploaded CSV has no rows.")
            st.stop()

        X = data.loc[:, required].apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)

        if X.isna().any().any():
            bad_columns = X.columns[X.isna().any()].tolist()
            st.error(
                "The PCA feature data contains missing, infinite, or non-numeric values. "
                f"Check these columns: {', '.join(map(str, bad_columns[:10]))}"
            )
            st.stop()

        predictions = np.asarray(model.predict(X.to_numpy(dtype=float))).reshape(-1)
        if len(predictions) != len(data):
            st.error("The model returned a different number of predictions than uploaded rows.")
            st.stop()

        result = data.copy()
        result["cluster_id"] = predictions
        result["predicted_activity_id"] = [
            cluster_to_activity.get(int(cluster)) for cluster in predictions
        ]
        result["predicted_activity"] = [
            activity_names.get(int(activity), f"Activity {activity}")
            if pd.notna(activity)
            else "Unmapped cluster"
            for activity in result["predicted_activity_id"]
        ]

        st.success(f"Predicted {len(result):,} windows successfully.")
        if extra:
            st.caption(
                f"Ignored {len(extra)} non-feature column(s), such as labels or subject metadata."
            )

        st.subheader("Prediction preview")
        st.dataframe(
            result[["cluster_id", "predicted_activity_id", "predicted_activity"]].head(30),
            use_container_width=True,
        )

        left, right = st.columns(2)
        with left:
            st.subheader("Predicted activity distribution")
            activity_counts = (
                result["predicted_activity"].value_counts()
                .rename_axis("Activity")
                .reset_index(name="Windows")
            )
            st.bar_chart(activity_counts.set_index("Activity"))
        with right:
            st.subheader("Cluster distribution")
            st.bar_chart(result["cluster_id"].value_counts().sort_index())

        st.download_button(
            "Download predictions CSV",
            data=result.to_csv(index=False).encode("utf-8"),
            file_name="pamap2_predictions.csv",
            mime="text/csv",
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
else:
    st.caption(f"No file uploaded yet. Start with {input_filename} for the first test.")
