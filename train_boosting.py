"""XGBoost, LightGBM and CatBoost on each feature set.

Each model uses early stopping on the validation set (PR-AUC). Results go to
reports/results/boosting.csv and a precision-recall plot to reports/figures/.

Usage:
    python train_boosting.py
    python train_boosting.py --models lightgbm xgboost
    python train_boosting.py --gpu
"""

import argparse
import time
import warnings

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from xgboost import XGBClassifier

from src.data import PROJECT_ROOT
from src.modeling import (FEATURE_SETS, MODELS_DIR, categorical_columns, load_dataset,
                          save_results, score_report)

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")

FIG_DIR = PROJECT_ROOT / "reports" / "figures"
SEED = 42
USE_GPU = False  # set by --gpu (XGBoost and CatBoost only)


def fit_xgboost(d):
    model = XGBClassifier(
        n_estimators=2000, learning_rate=0.05, max_depth=7, subsample=0.8,
        colsample_bytree=0.8, tree_method="hist", enable_categorical=True,
        eval_metric="aucpr", early_stopping_rounds=100, n_jobs=-1, random_state=SEED,
        device="cuda" if USE_GPU else "cpu",
    )
    model.fit(d["X_train"], d["y_train"], eval_set=[(d["X_val"], d["y_val"])], verbose=False)
    predict = lambda X: model.predict_proba(X)[:, 1]
    return model, predict, model.best_iteration


def fit_lightgbm(d):
    model = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.05, num_leaves=63, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, min_child_weight=1, min_child_samples=50,
        reg_lambda=1.0, n_jobs=-1, random_state=SEED, verbose=-1,
    )
    model.fit(d["X_train"], d["y_train"], eval_set=[(d["X_val"], d["y_val"])],
              eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
    predict = lambda X: model.predict_proba(X)[:, 1]
    return model, predict, model.best_iteration_


def fit_catboost(d):
    cats = categorical_columns(d["X_train"])
    # catboost wants strings, not pandas categories
    to_str = lambda X: X.astype({c: str for c in cats})
    model = CatBoostClassifier(
        iterations=2000, learning_rate=0.08, depth=6, eval_metric="PRAUC",
        early_stopping_rounds=100, random_seed=SEED, thread_count=-1, verbose=False,
        task_type="GPU" if USE_GPU else "CPU",
    )
    model.fit(to_str(d["X_train"]), d["y_train"], cat_features=cats,
              eval_set=(to_str(d["X_val"]), d["y_val"]))
    predict = lambda X: model.predict_proba(to_str(X))[:, 1]
    return model, predict, model.get_best_iteration()


FITTERS = {"xgboost": fit_xgboost, "lightgbm": fit_lightgbm, "catboost": fit_catboost}


def main(model_names, gpu=False):
    global USE_GPU
    USE_GPU = gpu
    rows, curves = [], {}
    MODELS_DIR.mkdir(exist_ok=True)

    for feature_set in FEATURE_SETS:
        d = load_dataset(feature_set)
        print(f"\n== {feature_set}: {d['X_train'].shape[1]} features ==")
        for name in model_names:
            t0 = time.time()
            model, predict, best_iter = FITTERS[name](d)
            s_val, s_test = predict(d["X_val"]), predict(d["X_test"])
            rows += score_report(name, d["y_val"], s_val, d["y_test"], s_test,
                                 features=feature_set, best_iteration=best_iter,
                                 train_seconds=round(time.time() - t0, 1))
            curves[(name, feature_set)] = (d["y_test"], s_test)
            print(f"  {name}: {time.time() - t0:.0f}s, best iteration {best_iter}")
            joblib.dump(model, MODELS_DIR / f"{name}__{feature_set}.joblib")

    print()
    save_results(rows, "boosting.csv")
    plot_pr_curves(curves, model_names)


def plot_pr_curves(curves, model_names):
    fig, axes = plt.subplots(1, len(model_names), figsize=(5 * len(model_names), 4.5),
                             squeeze=False)
    for ax, name in zip(axes[0], model_names):
        for feature_set in FEATURE_SETS:
            y, s = curves[(name, feature_set)]
            p, r, _ = precision_recall_curve(y, s)
            ax.plot(r, p, label=f"{feature_set} (AP={average_precision_score(y, s):.3f})")
        ax.set_title(name)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(fontsize=8)
    fig.suptitle("Precision-recall on test set")
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / "pr_curves_boosting.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(FITTERS), choices=list(FITTERS))
    parser.add_argument("--gpu", action="store_true", help="train XGBoost and CatBoost on GPU")
    args = parser.parse_args()
    main(args.models, args.gpu)
