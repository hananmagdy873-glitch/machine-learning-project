# PAMAP2 Activity Clustering Project

This repository contains the complete PAMAP2 activity-recognition and clustering project.

## Run the GUI

Install the dependencies from the repository root, then launch Streamlit:

```bash
python -m pip install -r requirements.txt
streamlit run gui/app.py
```

## Repository structure

- `data/`: demo and sample input datasets.
- `models/`: trained model bundle and model metadata.
- `gui/`: Streamlit application, Streamlit configuration, and GUI-specific tests.
- `notebooks/`: data exploration, preprocessing, clustering, and model comparison notebooks.
- `scripts/`: supporting experiment and validation scripts.
- `tests/`: project-level automated tests.
- `docs/`: methodology, evaluation, results, and GUI testing documentation.
- `pipeline.py`: shared preprocessing and prediction functions.
- `requirements.txt`: Python dependencies.

See [GUI testing](docs/GUI_TESTING.md) for instructions.
