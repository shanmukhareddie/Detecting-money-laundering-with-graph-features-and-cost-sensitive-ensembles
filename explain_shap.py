"""SHAP explanations for a trained gradient boosting model.

SHAP values come from each library's built-in TreeSHAP (exact, and fast enough for the
whole test set). They are in log-odds: positive values push towards "laundering".

Global:
    - mean |SHAP| per feature (bar chart + CSV)
    - share of importance by feature group: transaction / time / graph
    - beeswarm plot on a sample of test transactions
    - dependence plots for the top features
Local (test set, threshold picked on validation):
    - waterfall plots for a caught launderer, a false alert and a missed launderer

Results: reports/results/shap_importance.csv, reports/results/shap_groups.csv,
reports/figures/shap_*.png

Usage:
    python explain_shap.py
    python explain_shap.py --model xgboost --features transaction+time+graph
"""

import argparse

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import Pool
from matplotlib.patches import Patch

from src.data import PROCESSED_DIR, PROJECT_ROOT
from src.modeling import (FEATURE_SETS, MODELS_DIR, RESULTS_DIR, best_f1_threshold,
                          categorical_columns, load_dataset, predict_scores)

FIG_DIR = PROJECT_ROOT / "reports" / "figures"
SEED = 42


def shap_values(model, X):
    """Return (values, base_value) with values of shape (n_rows, n_features)."""
    kind = type(model).__name__
    if kind == "LGBMClassifier":
        contrib = model.predict(X, pred_contrib=True)
    elif kind == "XGBClassifier":
        dm = xgb.DMatrix(X, enable_categorical=True)
        contrib = model.get_booster().predict(dm, pred_contribs=True)
    elif kind == "CatBoostClassifier":
        cats = categorical_columns(X)
        pool = Pool(X.astype({c: str for c in cats}), cat_features=cats)
        contrib = model.get_feature_importance(pool, type="ShapValues")
    else:
        raise ValueError(f"no TreeSHAP support for {kind}")
    contrib = np.asarray(contrib)
    return contrib[:, :-1], contrib[:, -1]


def feature_groups(columns):
    groups = {}
    for table in ["transaction", "time", "graph"]:
        cols = pd.read_parquet(PROCESSED_DIR / f"features_{table}.parquet").columns
        groups.update({c: table for c in cols})
    return pd.Series([groups.get(c, "other") for c in columns], index=columns)


def numeric_view(X):
    """Categoricals as integer codes, so SHAP plots can colour them."""
    X = X.copy()
    for c in categorical_columns(X):
        X[c] = X[c].cat.codes
    return X


def explanation(values, base, X, i=None):
    if i is None:
        return shap.Explanation(values, base_values=base, data=numeric_view(X).to_numpy(),
                                feature_names=list(X.columns))
    # display_data keeps category names (e.g. "ACH") in waterfall plots
    return shap.Explanation(values[i], base_values=base[i], data=numeric_view(X).iloc[i].to_numpy(),
                            display_data=X.iloc[i].astype(object).to_numpy(),
                            feature_names=list(X.columns))


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close("all")


def main(args):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    d = load_dataset(args.features)
    model = joblib.load(MODELS_DIR / f"{args.model}__{args.features}.joblib")
    X_test, y_test = d["X_test"], d["y_test"]
    print(f"Model: {args.model} on {args.features}, {len(X_test):,} test rows")

    values, base = shap_values(model, X_test)
    scores = predict_scores(model, X_test)

    # ----- global importance -----
    imp = pd.DataFrame({
        "feature": X_test.columns,
        "group": feature_groups(X_test.columns).values,
        "mean_abs_shap": np.abs(values).mean(0),
        # importance on laundering transactions only
        "mean_abs_shap_laundering": np.abs(values[y_test == 1]).mean(0),
    }).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(RESULTS_DIR / "shap_importance.csv", index=False)
    print("\nTop 15 features (mean |SHAP|, log-odds)")
    print(imp.head(15).to_string(index=False, float_format="{:.4f}".format))

    groups = imp.groupby("group")[["mean_abs_shap", "mean_abs_shap_laundering"]].sum()
    groups = (groups / groups.sum()).rename(columns=lambda c: c.replace("mean_abs_shap", "share"))
    groups.to_csv(RESULTS_DIR / "shap_groups.csv")
    print("\nShare of importance by feature group")
    print(groups.to_string(float_format="{:.1%}".format))

    top = imp.head(20).iloc[::-1]
    colors = top["group"].map({"transaction": "tab:grey", "time": "tab:blue", "graph": "tab:orange"})
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top["feature"], top["mean_abs_shap"], color=colors)
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.set_title(f"Top 20 features: {args.model}")
    ax.legend(handles=[Patch(color=c, label=g) for g, c in
                       [("transaction", "tab:grey"), ("time", "tab:blue"), ("graph", "tab:orange")]],
              title="Feature group", loc="lower right")
    savefig("shap_importance.png")

    # beeswarm on a sample: all laundering cases plus random normal ones
    rng = np.random.default_rng(SEED)
    pos = np.flatnonzero(y_test == 1)
    neg = rng.choice(np.flatnonzero(y_test == 0), size=min(args.sample, (y_test == 0).sum()), replace=False)
    idx = np.concatenate([pos, neg])
    shap.plots.beeswarm(explanation(values[idx], base[idx], X_test.iloc[idx]), max_display=20, show=False)
    plt.title(f"SHAP values on {len(pos):,} laundering + {len(neg):,} normal test transactions")
    savefig("shap_beeswarm.png")

    # dependence plots for the top 3 features
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, feat in zip(axes, imp["feature"].head(3)):
        j = X_test.columns.get_loc(feat)
        x = numeric_view(X_test.iloc[idx])[feat].to_numpy(dtype=float)
        if feat in categorical_columns(X_test):
            # jitter categories so the points don't all sit on one line
            cats = X_test[feat].cat.categories
            ax.set_xticks(range(len(cats)), cats, rotation=45, ha="right")
            x = x + rng.uniform(-0.2, 0.2, len(x))
        elif np.nanmax(x) > 1000:
            ax.set_xscale("symlog", linthresh=1)
        ax.scatter(x, values[idx, j], c=y_test[idx], cmap="coolwarm", s=4, alpha=0.5)
        ax.axhline(0, color="k", lw=0.5)
        ax.set(xlabel=feat, ylabel="SHAP value", title=feat)
    fig.suptitle("Dependence plots (red = laundering)")
    savefig("shap_dependence.png")

    # ----- local explanations -----
    thr = best_f1_threshold(d["y_val"], predict_scores(model, d["X_val"]))
    pred = scores >= thr
    cases = {
        "caught launderer (highest score)": np.flatnonzero(pred & (y_test == 1)),
        "false alert (highest-scoring normal)": np.flatnonzero(pred & (y_test == 0)),
        "missed launderer (closest to threshold)": np.flatnonzero(~pred & (y_test == 1)),
    }
    print(f"\nThreshold from validation: {thr:.4f}")
    for k, (name, rows) in enumerate(cases.items(), 1):
        if len(rows) == 0:
            print(f"  no example for: {name}")
            continue
        i = rows[np.argmax(scores[rows])]
        print(f"  {name}: test row {X_test.index[i]}, score {scores[i]:.4f}")
        shap.plots.waterfall(explanation(values, base, X_test, i), max_display=12, show=False)
        plt.title(f"{name}\nscore {scores[i]:.4f}, threshold {thr:.4f}")
        savefig(f"shap_waterfall_{k}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="lightgbm",
                        help="saved model name in models/, e.g. lightgbm, xgboost, catboost, lightgbm_tuned")
    parser.add_argument("--features", default="transaction+time+graph", choices=list(FEATURE_SETS))
    parser.add_argument("--sample", type=int, default=5000, help="normal transactions in the beeswarm")
    main(parser.parse_args())
