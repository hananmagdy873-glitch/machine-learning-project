from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from streamlit.testing.v1 import AppTest


def test_gui_loads_model_and_predicts_uploaded_csv(tmp_path, monkeypatch):
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.chdir(tmp_path)

    model = KMeans(n_clusters=2, random_state=42, n_init=10)
    model.fit(np.array([[0.0, 0.0], [0.0, 1.0], [5.0, 5.0], [5.0, 6.0]]))

    bundle = {
        "model": model,
        "model_name": "GUI test model",
        "feature_columns": ["PC1", "PC2"],
        "cluster_to_activity": {0: 1, 1: 4},
        "activity_names": {1: "lying", 4: "walking"},
    }
    model_dir = tmp_path / "outputs" / "results"
    model_dir.mkdir(parents=True)
    joblib.dump(bundle, model_dir / "final_model.joblib")

    app = AppTest.from_file(str(app_path)).run()
    assert not app.exception
    assert any("GUI test model" in item.value for item in app.success)

    csv_bytes = pd.DataFrame(
        {"PC1": [0.1, 0.2, 5.1], "PC2": [0.1, 0.9, 5.2], "subject_id": [101, 101, 102]}
    ).to_csv(index=False).encode("utf-8")

    app.file_uploader[0].upload("sample_pca.csv", csv_bytes, "text/csv").run()

    assert not app.exception
    assert any("Predicted 3 windows successfully." in item.value for item in app.success)
    assert len(app.dataframe) >= 1
    assert len(app.download_button) == 1
