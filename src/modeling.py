"""Loading feature tables, preprocessing for sklearn models, and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data import PROCESSED_DIR, PROJECT_ROOT, TARGET

RESULTS_DIR = PROJECT_ROOT / "reports" / "results"
MODELS_DIR = PROJECT_ROOT / "models"

# feature set name -> tables joined together
FEATURE_SETS = {
    "transaction": ["transaction"],
    "transaction+time": ["transaction", "time"],
    "transaction+time+graph": ["transaction", "time", "graph"],
}


def load_dataset(feature_set: str = "transaction+time+graph") -> dict:
    """Return X/y for train, val and test, using the split saved by build_features.py."""
    meta = pd.read_parquet(PROCESSED_DIR / "meta.parquet")
    X = pd.concat(
        [pd.read_parquet(PROCESSED_DIR / f"features_{t}.parquet") for t in FEATURE_SETS[feature_set]],
        axis=1,
    )
    y = meta[TARGET]
    data = {}
    for part in ["train", "val", "test"]:
        mask = (meta["split"] == part).to_numpy()
        data[f"X_{part}"] = X[mask]
        data[f"y_{part}"] = y[mask].to_numpy()
    return data


def categorical_columns(X: pd.DataFrame) -> list[str]:
    return list(X.select_dtypes("category").columns)


def _signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def make_preprocessor() -> ColumnTransformer:
    """Impute, log-transform and scale numeric columns; one-hot encode categoricals.

    Needed for linear models and for SMOTE-style resampling (which uses distances).
    Tree models get the raw columns instead.
    """
    numeric = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(_signed_log1p, feature_names_out="one-to-one"),
        StandardScaler(),
    )
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        [
            ("num", numeric, make_column_selector(dtype_include="number")),
            ("cat", categorical, make_column_selector(dtype_include="category")),
        ],
        verbose_feature_names_out=False,
    )


def predict_scores(model, X: pd.DataFrame) -> np.ndarray:
    """Probability of laundering from any of the saved models."""
    if type(model).__name__ == "CatBoostClassifier":
        X = X.astype({c: str for c in categorical_columns(X)})
    return model.predict_proba(X)[:, 1]


def best_f1_threshold(y_true, scores) -> float:
    """Threshold that gives the highest F1. Pick it on validation, apply it to test."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y_true, scores, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    return {
        "pr_auc": average_precision_score(y_true, scores),
        "roc_auc": roc_auc_score(y_true, scores),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "alerts": int(pred.sum()),
    }


def score_report(name: str, y_val, s_val, y_test, s_test, **extra) -> list[dict]:
    """Evaluate on val and test with the threshold chosen on val. Returns two rows."""
    thr = best_f1_threshold(y_val, s_val)
    rows = []
    for part, y, s in [("val", y_val, s_val), ("test", y_test, s_test)]:
        rows.append({"model": name, **extra, "split": part, "threshold": thr, **evaluate(y, s, thr)})
    return rows


def save_results(rows: list[dict], filename: str) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / filename, index=False)
    with pd.option_context("display.width", 160, "display.float_format", "{:.4f}".format):
        print(df[df["split"] == "test"].drop(columns="split").to_string(index=False))
    return df
