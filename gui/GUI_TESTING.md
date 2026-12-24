# GUI Testing Guide

The Streamlit interface is kept in the `gui/` folder.

## 1. Install dependencies

Run from the repository root:

```bash
python -m pip install -r requirements.txt
```

## 2. Start the GUI

```bash
cd gui
streamlit run app.py
```

## 3. Run the GUI tests

Run from the repository root:

```bash
python -m pip install pytest
python -m pytest -q gui/tests/
```

## 4. Test with project data

The GUI uses the model and project assets produced by the notebooks. Keep the expected model files and demo data in the locations used by `pipeline.py`. Use the **Upload a recording** tab to upload a PAMAP2 `.dat` recording or a CSV containing the window features expected by the pipeline.

The automated tests use small temporary test models. They verify the Streamlit app's loading and prediction path; they do not replace a test with the full project model and real data.

## 5. Troubleshooting

If the app does not start, check the terminal output and confirm that the dependencies in `requirements.txt` are installed. If a model or demo-data file is missing, run the relevant preprocessing/model notebook and place its generated files in the paths expected by `pipeline.py`.
