# GUI Testing Guide

The Streamlit interface is in `gui/app.py`; its demo and sample CSV files are in `data/`, and the trained model files are in `models/`.

## Install dependencies

Run from the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
```

## Start the GUI

Run from the repository root:

```bash
streamlit run gui/app.py
```

## Run GUI tests

```bash
python -m pytest -q gui/tests/
```

The GUI reads `data/demo_windows.csv` and `data/sample_upload.csv`. The shared pipeline loads `models/final_model.joblib` and `models/model_info.json`. Keep these project assets at those paths.
