"""Same preprocessing as notebook 03, followed by the final K-Means model from notebook 07."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
BUNDLE = joblib.load(MODEL_DIR / "final_model.joblib")
INFO = json.loads((MODEL_DIR / "model_info.json").read_text())
PREP = BUNDLE["preprocess"]
MODEL = BUNDLE["model"]
PCA_COLS = BUNDLE["feature_columns"]
FEATS = PREP["selected_columns"]
NAMES = BUNDLE["activity_names"]
WINDOW, STEP = 200, 50          # 2 s at 100 Hz, 75% overlap
SENSORS = ["hand", "chest", "ankle"]

RAW_COLUMNS = ["timestamp", "activity_id", "heart_rate"]
for _s in SENSORS:
    RAW_COLUMNS += [f"{_s}_temp"] + [f"{_s}_{k}_{a}" for k in ("acc16", "acc6", "gyro", "mag") for a in "xyz"]
    RAW_COLUMNS += [f"{_s}_ori_{i}" for i in range(1, 5)]


def to_pca(windows: pd.DataFrame) -> np.ndarray:
    """136 window features -> 43 PCA components."""
    missing = [c for c in PREP["raw_columns"] if c not in windows.columns]
    if missing:
        raise ValueError(f"{len(missing)} feature columns are missing, for example: {', '.join(missing[:4])}")
    x = windows[PREP["raw_columns"]].apply(pd.to_numeric, errors="coerce")
    if x.isna().any().any() or not np.isfinite(x.to_numpy()).all():
        raise ValueError("The file has empty or non-numeric feature values.")
    x = x.clip(lower=PREP["lower"], upper=PREP["upper"], axis=1)[FEATS]
    scaled = pd.DataFrame(PREP["scaler"].transform(x), columns=FEATS)
    return PREP["pca"].transform(scaled)


def rebuild_features(z: np.ndarray) -> pd.Series:
    """Approximate sensor features of a stored PCA window (PCA keeps 95% of the variance)."""
    scaled = z @ PREP["pca"].components_ + PREP["pca"].mean_
    return pd.Series(scaled * PREP["scaler"].scale_ + PREP["scaler"].mean_, index=FEATS)


def apply_edits(z: np.ndarray, base: pd.Series, new: pd.Series) -> np.ndarray:
    """Move a PCA point by the change the user made. Unchanged features leave it exactly in place."""
    changed = ~np.isclose(new, base)
    clipped = new.clip(PREP["lower"][FEATS], PREP["upper"][FEATS])
    delta = np.where(changed, clipped - base, 0.0) / PREP["scaler"].scale_
    return z + delta @ PREP["pca"].components_.T


def predict(z: np.ndarray):
    """Return cluster ids, activity ids and distance to the nearest centroid."""
    frame = pd.DataFrame(np.atleast_2d(z), columns=PCA_COLS)
    x = frame.to_numpy(dtype=np.float64)
    clusters = MODEL.predict(x)
    acts = np.array([BUNDLE["cluster_to_activity"][int(c)] for c in clusters])
    return clusters, acts, MODEL.transform(x).min(axis=1)


def windows_from_dat(file) -> pd.DataFrame:
    """Raw PAMAP2 .dat recording of one person -> one row of 136 features per window."""
    raw = pd.read_csv(file, sep=r"\s+", header=None)
    if raw.shape[1] != len(RAW_COLUMNS):
        raise ValueError(f"A PAMAP2 .dat file has {len(RAW_COLUMNS)} columns; this one has {raw.shape[1]}.")
    raw.columns = RAW_COLUMNS
    raw = raw.apply(pd.to_numeric, errors="coerce").astype("float32")
    raw = raw.drop(columns=[c for c in raw.columns if "_ori_" in c or "_acc6_" in c])
    sensor_cols = [c for c in raw.columns if c not in ("timestamp", "activity_id")]
    raw[sensor_cols] = raw[sensor_cols].interpolate(limit=100, limit_direction="both")

    labelled = (raw["activity_id"].fillna(0) != 0).any()
    gap = raw["timestamp"].diff().abs() > 1
    raw["segment"] = ((raw["activity_id"] != raw["activity_id"].shift()) | gap).cumsum()
    if labelled:                                    # activity 0 = transitions, removed as in training
        raw = raw[raw["activity_id"] != 0]
    raw = raw.dropna().reset_index(drop=True)
    for s in SENSORS:
        raw[f"{s}_acc_mag"] = np.sqrt(sum(raw[f"{s}_acc16_{a}"] ** 2 for a in "xyz"))

    signals = [c for c in raw.columns if c not in ("timestamp", "activity_id", "segment")]
    names = [f"{c}_{st}" for st in ("mean", "std", "min", "max") for c in signals]
    out, start, truth = [], [], []
    for _, g in raw.groupby("segment"):
        if len(g) < WINDOW:
            continue
        w = sliding_window_view(g[signals].to_numpy(np.float32), WINDOW, axis=0)[::STEP]
        out.append(np.concatenate([w.mean(2), w.std(2), w.min(2), w.max(2)], axis=1))
        start += list(g["timestamp"].to_numpy()[::STEP][:len(w)])
        truth += [int(g["activity_id"].iloc[0])] * len(w)
    if not out:
        raise ValueError("No 2-second window could be built. The recording needs at least 200 clean rows in a row.")
    res = pd.DataFrame(np.vstack(out), columns=names)
    res.insert(0, "start_time", start)
    if labelled:
        res.insert(1, "activity_id", truth)
    return res
