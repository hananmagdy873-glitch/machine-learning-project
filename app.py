from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="PAMAP2 Activity Clustering", page_icon="🏃", layout="wide")
st.title("PAMAP2 Human Activity Clustering")
st.write("Upload a CSV containing the same PCA feature columns used to train the final clustering model.")

MODEL_CANDIDATES = [Path("artifacts/final_model.joblib"), Path("outputs/results/final_model.joblib")]
MODEL_PATH = next((path for path in MODEL_CANDIDATES if path.is_file()), None)
if MODEL_PATH is None:
    st.error("Model file not found. Run notebook 07, then place final_model.joblib in artifacts/ or outputs/results/.")
    st.info("Checked: " + ", ".join(str(path) for path in MODEL_CANDIDATES))
    st.stop()

try:
    bundle = joblib.load(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

required = bundle.get("feature_columns")
model = bundle.get("model")
cluster_to_activity = bundle.get("cluster_to_activity", {})
activity_names = bundle.get("activity_names", {})
model_name = bundle.get("model_name", "Clustering model")

if model is None or not required:
    st.error("The saved model is missing its estimator or PCA feature-column metadata. Re-run notebook 07 after updating it.")
    st.stop()

st.caption(f"Loaded model: {model_name} · Expected PCA features: {len(required)}")

uploaded = st.file_uploader("Choose a PCA features CSV", type=["csv"])
if uploaded is not None:
    try:
        data = pd.read_csv(uploaded)
        missing = [c for c in required if c not in data.columns]
        extra = [c for c in data.columns if c not in required]
        if missing:
            st.error(f"Missing {len(missing)} required feature columns: {', '.join(missing[:10])}")
            st.stop()
        X = data.loc[:, required].replace([np.inf, -np.inf], np.nan)
        if X.isna().any().any():
            st.error("The uploaded file contains missing or infinite feature values. Clean the file before prediction.")
            st.stop()
        if len(X) == 0:
            st.warning("The uploaded CSV has no rows.")
            st.stop()

        predictions = model.predict(X.to_numpy(dtype=float))
        result = data.copy()
        result["cluster_id"] = predictions
        result["predicted_activity_id"] = [
            cluster_to_activity.get(int(cluster), None) for cluster in predictions
        ]
        result["predicted_activity"] = [
            activity_names.get(int(activity), f"Activity {activity}") if pd.notna(activity) else "Unmapped cluster"
            for activity in result["predicted_activity_id"]
        ]

        st.success(f"Predicted {len(result):,} windows successfully.")
        if extra:
            st.info(f"Ignored {len(extra)} non-feature column(s), such as labels or subject metadata.")
        st.dataframe(result[["cluster_id", "predicted_activity_id", "predicted_activity"]].head(30), use_container_width=True)

        counts = result["predicted_activity"].value_counts().rename_axis("Activity").reset_index(name="Windows")
        left, right = st.columns(2)
        with left:
            st.subheader("Predicted activity distribution")
            st.bar_chart(counts.set_index("Activity"))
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
    st.info("For a first test, upload X_windows_pca.csv from your Drive outputs folder. This GUI expects PCA features, not the original 54-column sensor data.")
