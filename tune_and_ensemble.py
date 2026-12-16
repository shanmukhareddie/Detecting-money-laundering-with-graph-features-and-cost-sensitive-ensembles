"""Hyperparameter tuning (grid search vs Optuna) and ensembles.

1. LightGBM: a small grid search, then Optuna (TPE) with more trials. Both maximise
   validation PR-AUC. The best-so-far curves are plotted against each other.
2. XGBoost: Optuna only (each fit is slower).
3. Ensembles of tuned LightGBM, tuned XGBoost and CatBoost (from train_boosting.py):
   - soft voting: plain average of the probabilities
   - stacking: logistic regression on the base models' validation scores, using
     cross-validated predictions so the threshold isn't picked on fitted data

Results: reports/results/tuning.csv, reports/results/ensembles.csv,
reports/results/best_params.json, reports/figures/tuning_progress.png

Usage:
    python tune_and_ensemble.py
    python tune_and_ensemble.py --lgb-trials 40 --xgb-trials 20
"""

import argparse
import itertools
import json
import time
import warnings

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from src.data import PROJECT_ROOT
from src.modeling import (FEATURE_SETS, MODELS_DIR, RESULTS_DIR, load_dataset,
                          predict_scores, save_results, score_report)

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
optuna.logging.set_verbosity(optuna.logging.WARNING)

FIG_DIR = PROJECT_ROOT / "reports" / "figures"
SEED = 42
USE_GPU = False  # set by --gpu (XGBoost only)


def fit_lgb(d, params):
    model = lgb.LGBMClassifier(
        n_estimators=3000, subsample_freq=1, n_jobs=-1, random_state=SEED, verbose=-1, **params)
    model.fit(d["X_train"], d["y_train"], eval_set=[(d["X_val"], d["y_val"])],
              eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
    return model, model.best_score_["valid_0"]["average_precision"]


def fit_xgb(d, params):
    model = XGBClassifier(
        n_estimators=3000, tree_method="hist", enable_categorical=True, eval_metric="aucpr",
        early_stopping_rounds=100, n_jobs=-1, random_state=SEED,
        device="cuda" if USE_GPU else "cpu", **params)
    model.fit(d["X_train"], d["y_train"], eval_set=[(d["X_val"], d["y_val"])], verbose=False)
    return model, average_precision_score(d["y_val"], model.predict_proba(d["X_val"])[:, 1])


LGB_DEFAULTS = dict(min_child_weight=1, reg_lambda=1.0, subsample=0.8, colsample_bytree=0.8)


def lgb_grid_search(d, log):
    grid = {"num_leaves": [31, 63, 127], "learning_rate": [0.03, 0.1], "min_child_samples": [20, 100]}
    best = (-1, None, None)
    for i, values in enumerate(itertools.product(*grid.values())):
        params = {**LGB_DEFAULTS, **dict(zip(grid, values))}
        t0 = time.time()
        model, ap = fit_lgb(d, params)
        log.append({"model": "lightgbm", "method": "grid", "trial": i,
                    "val_pr_auc": ap, "seconds": time.time() - t0, "params": json.dumps(params)})
        print(f"  grid {params}: val AP {ap:.4f}")
        if ap > best[0]:
            best = (ap, params, model)
    return best


def lgb_optuna(d, n_trials, log):
    best = {"ap": -1}

    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 500, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.1, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        }
        t0 = time.time()
        model, ap = fit_lgb(d, params)
        log.append({"model": "lightgbm", "method": "optuna", "trial": trial.number,
                    "val_pr_auc": ap, "seconds": time.time() - t0, "params": json.dumps(params)})
        print(f"  optuna trial {trial.number}: val AP {ap:.4f}")
        if ap > best["ap"]:
            best.update(ap=ap, params=params, model=model)
        return ap

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    return best["ap"], best["params"], best["model"]


def xgb_optuna(d, n_trials, log):
    best = {"ap": -1}

    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 20, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        }
        t0 = time.time()
        model, ap = fit_xgb(d, params)
        log.append({"model": "xgboost", "method": "optuna", "trial": trial.number,
                    "val_pr_auc": ap, "seconds": time.time() - t0, "params": json.dumps(params)})
        print(f"  optuna trial {trial.number}: val AP {ap:.4f}")
        if ap > best["ap"]:
            best.update(ap=ap, params=params, model=model)
        return ap

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    return best["ap"], best["params"], best["model"]


def plot_progress(log):
    fig, ax = plt.subplots(figsize=(7, 4))
    for (model, method), color in zip([("lightgbm", "grid"), ("lightgbm", "optuna"), ("xgboost", "optuna")],
                                      ["grey", "tab:blue", "tab:orange"]):
        aps = [r["val_pr_auc"] for r in log if r["model"] == model and r["method"] == method]
        if aps:
            ax.plot(range(1, len(aps) + 1), np.maximum.accumulate(aps), marker="o", ms=3,
                    color=color, label=f"{model} {method}")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Best validation PR-AUC so far")
    ax.set_title("Grid search vs Bayesian optimisation")
    ax.legend()
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / "tuning_progress.png", dpi=150)
    plt.close()


def main(args):
    global USE_GPU
    USE_GPU = args.gpu
    d = load_dataset(args.features)
    print(f"Features: {args.features} ({d['X_train'].shape[1]})\n")
    log, rows, best_params = [], [], {}
    MODELS_DIR.mkdir(exist_ok=True)

    print("LightGBM grid search")
    grid_ap, grid_params, _ = lgb_grid_search(d, log)

    print(f"\nLightGBM Optuna ({args.lgb_trials} trials)")
    lgb_ap, lgb_params, lgb_model = lgb_optuna(d, args.lgb_trials, log)
    best_params["lightgbm_grid"] = {"val_pr_auc": grid_ap, **grid_params}
    best_params["lightgbm_optuna"] = {"val_pr_auc": lgb_ap, **lgb_params}

    print(f"\nXGBoost Optuna ({args.xgb_trials} trials)")
    xgb_ap, xgb_params, xgb_model = xgb_optuna(d, args.xgb_trials, log)
    best_params["xgboost_optuna"] = {"val_pr_auc": xgb_ap, **xgb_params}

    joblib.dump(lgb_model, MODELS_DIR / f"lightgbm_tuned__{args.features}.joblib")
    joblib.dump(xgb_model, MODELS_DIR / f"xgboost_tuned__{args.features}.joblib")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(RESULTS_DIR / "tuning.csv", index=False)
    (RESULTS_DIR / "best_params.json").write_text(json.dumps(best_params, indent=2))
    plot_progress(log)

    # ----- ensembles -----
    base = {"lightgbm_tuned": lgb_model, "xgboost_tuned": xgb_model}
    cat_path = MODELS_DIR / f"catboost__{args.features}.joblib"
    if cat_path.exists():
        base["catboost"] = joblib.load(cat_path)
    else:
        print(f"\n{cat_path.name} not found, ensembles use LightGBM + XGBoost only")

    s_val = {n: predict_scores(m, d["X_val"]) for n, m in base.items()}
    s_test = {n: predict_scores(m, d["X_test"]) for n, m in base.items()}
    for n in base:
        rows += score_report(n, d["y_val"], s_val[n], d["y_test"], s_test[n])

    V = np.column_stack([s_val[n] for n in base])
    T = np.column_stack([s_test[n] for n in base])
    rows += score_report("soft_voting", d["y_val"], V.mean(1), d["y_test"], T.mean(1),
                         members="+".join(base))

    # stacking on logits; out-of-fold scores on val are used to pick the threshold
    to_logit = lambda S: logit(np.clip(S, 1e-7, 1 - 1e-7))
    stacker = LogisticRegression(max_iter=1000)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(stacker, to_logit(V), d["y_val"], cv=cv, method="predict_proba")[:, 1]
    stacker.fit(to_logit(V), d["y_val"])
    rows += score_report("stacking", d["y_val"], oof, d["y_test"],
                         stacker.predict_proba(to_logit(T))[:, 1], members="+".join(base))
    print("\nStacking weights:", {n: round(float(w), 3) for n, w in zip(base, stacker.coef_[0])})
    joblib.dump({"members": list(base), "stacker": stacker},
                MODELS_DIR / f"stacking__{args.features}.joblib")

    print()
    save_results(rows, "ensembles.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="transaction+time+graph", choices=list(FEATURE_SETS))
    parser.add_argument("--lgb-trials", type=int, default=30)
    parser.add_argument("--xgb-trials", type=int, default=15)
    parser.add_argument("--gpu", action="store_true", help="train XGBoost on GPU")
    main(parser.parse_args())
