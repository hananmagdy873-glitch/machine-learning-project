# GUI Testing Guide (Google Colab)

This guide runs the latest Streamlit GUI from GitHub while reusing the trained model and PCA data stored in Google Drive.

## 1. Mount Google Drive

In a new Google Colab notebook:

```python
from google.colab import drive
drive.mount('/content/drive')
```

## 2. Get the latest GUI code

```python
!git clone https://github.com/hananmagdy873-glitch/machine-learning-project.git /content/ML_project_repo
%cd /content/ML_project_repo
```

If the folder already exists from a previous attempt, remove it first or use `git -C /content/ML_project_repo pull`.

## 3. Install requirements and copy the trained model

Run notebook 03 first to generate raw window features. Then run the new subject-grouped experiment from the repository root:

`/content/drive/MyDrive/ML_project/outputs/results/final_model.joblib`

Then run:

```python
!pip install -r requirements.txt
!python scripts/leakage_aware_validation.py --input-dir /content/drive/MyDrive/ML_project/outputs --output-dir /content/drive/MyDrive/ML_project/outputs/results/leakage_aware
!mkdir -p outputs/results/leakage_aware
!cp /content/drive/MyDrive/ML_project/outputs/results/leakage_aware/final_model_grouped.joblib outputs/results/leakage_aware/
```

Verify the files:

```python
from pathlib import Path

print("app.py:", Path("app.py").is_file())
print("grouped model:", Path("outputs/results/leakage_aware/final_model_grouped.joblib").is_file())
print("Raw window CSV:", Path("/content/drive/MyDrive/ML_project/outputs/X_windows_raw.csv").is_file())
```

All three should print `True`.

## 4. Start Streamlit

```python
!streamlit run app.py --server.port 8501 --server.address 0.0.0.0 > /content/streamlit.log 2>&1 &
```

Expose the local server:

```python
!npx localtunnel --port 8501
```

Open the HTTPS URL printed by LocalTunnel. Keep the Colab runtime running while testing.

If the page does not open, inspect the server log:

```python
!cat /content/streamlit.log
```

## 5. Test the real project data

Download `X_windows_raw.csv` from Google Drive to your computer, then upload it using the app's file uploader.

Expected behavior:
- The app displays the loaded model name and expected number of input features.
- Uploading the correct raw-window CSV displays a success message and prediction preview.
- Activity and cluster distribution charts appear.
- The Download predictions CSV button downloads the results.

The new grouped-validation model expects the raw window-feature columns from `X_windows_raw.csv`; it applies clipping, feature filtering, scaling and PCA internally. It still does not accept individual raw sensor readings. If the new model bundle is absent, the app falls back to the original PCA-input model.

## 6. Run the automated GUI test

The repository includes a small isolated test using a temporary sample model. It checks that Streamlit loads the model, accepts a CSV, returns predictions, and exposes the download button.

```python
!pip install pytest
!pytest -q
```

This automated test checks the GUI code path with a test model. It does not replace the real-data test in section 5.
