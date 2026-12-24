# PAMAP2 Activity Clustering Project

This repository contains the data-processing notebooks, clustering experiments, model pipeline, documentation, and Streamlit interface for the PAMAP2 activity-recognition project.

## GUI

The Streamlit application is organized in the `gui/` folder. From the repository root:

```bash
python -m pip install -r requirements.txt
streamlit run gui/app.py
```

See [gui/README.md](gui/README.md) and [gui/GUI_TESTING.md](gui/GUI_TESTING.md) for GUI setup and testing details.

## Project contents

- `notebooks/`: data exploration, preprocessing, clustering, and model comparison.
- `pipeline.py`: preprocessing and prediction functions used by the interface.
- `scripts/`: supporting experiment scripts.
- `tests/`: tests for project-level scripts and processing.
- `gui/`: Streamlit app and GUI-specific tests/documentation.
