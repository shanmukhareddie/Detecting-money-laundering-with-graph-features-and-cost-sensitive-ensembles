"""Extra checks on the tuned LightGBM model.

1. split:    time-based split (the one used everywhere else) vs a shuffled,
             stratified 60/20/20 split of the same rows. Shows how much a random
             split flatters the scores.
2. seeds:    the same model trained with five random seeds on the time split, to see
             how much the test PR-AUC moves on its own.
3. ablation: drop one feature group at a time (graph, time, transaction).

Uses the Optuna parameters saved by tune_and_ensemble.py.
Results: reports/results/split_experiments.csv

Usage:
    python split_experiments.py
    python split_experiments.py --seeds 0 1 2
"""

import argparse
import json
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data import PROCESSED_DIR, TARGET
from src.modeling import RESULTS_DIR, save_results, score_report

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")

GROUPS = ["transaction", "time", "graph"]


def load_all():
    meta = pd.read_parquet(PROCESSED_DIR / "meta.parquet")
    tables = {g: pd.read_parquet(PROCESSED_DIR / f"features_{g}.parquet") for g in GROUPS}
    return meta, tables


def split_by_mask(X, y, parts):
    return {f"{k}_{p}": (X[m] if k == "X" else y[m])
            for p, m in parts.items() for k in ("X", "y")}


def time_split(meta, X):
    y = meta[TARGET].to_numpy()
    parts = {p: (meta["split"] == p).to_numpy() for p in ["train", "val", "test"]}
    return split_by_mask(X, y, parts)


def shuffled_split(meta, X, seed):
    y = meta[TARGET].to_numpy()
    idx = np.arange(len(y))
    train, rest = train_test_split(idx, train_size=0.6, stratify=y, random_state=seed)
    val, test = train_test_split(rest, train_size=0.5, stratify=y[rest], random_state=seed)
    parts = {}
    for name, ids in [("train", train), ("val", val), ("test", test)]:
        m = np.zeros(len(y), bool)
        m[ids] = True
        parts[name] = m
    return split_by_mask(X, y, parts)


def fit_and_score(d, params, seed, **extra):
    t0 = time.time()
    model = lgb.LGBMClassifier(n_estimators=3000, subsample_freq=1, n_jobs=-1,
                               random_state=seed, verbose=-1, **params)
    model.fit(d["X_train"], d["y_train"], eval_set=[(d["X_val"], d["y_val"])],
              eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
    s_val = model.predict_proba(d["X_val"])[:, 1]
    s_test = model.predict_proba(d["X_test"])[:, 1]
    rows = score_report("lightgbm_tuned", d["y_val"], s_val, d["y_test"], s_test, seed=seed,
                        best_iteration=model.best_iteration_,
                        train_seconds=round(time.time() - t0, 1), **extra)
    print(f"  {extra} seed {seed}: test PR-AUC {rows[1]['pr_auc']:.4f} "
          f"({time.time() - t0:.0f}s)")
    return rows


def main(args):
    params = json.loads((RESULTS_DIR / "best_params.json").read_text())["lightgbm_optuna"]
    params.pop("val_pr_auc")
    meta, tables = load_all()
    X_all = pd.concat([tables[g] for g in GROUPS], axis=1)
    rows = []

    print("== time split vs shuffled split ==")
    rows += fit_and_score(time_split(meta, X_all), params, 42,
                          experiment="split", variant="time")
    for seed in args.seeds[:3]:
        rows += fit_and_score(shuffled_split(meta, X_all, seed), params, seed,
                              experiment="split", variant="shuffled")

    print("== seed stability (time split) ==")
    d = time_split(meta, X_all)
    for seed in args.seeds:
        rows += fit_and_score(d, params, seed, experiment="seeds", variant="time")

    print("== feature group ablation (time split) ==")
    for drop in GROUPS:
        X = pd.concat([tables[g] for g in GROUPS if g != drop], axis=1)
        rows += fit_and_score(time_split(meta, X), params, 42,
                              experiment="ablation", variant=f"without {drop}")

    print()
    df = save_results(rows, "split_experiments.csv")
    test = df[df["split"] == "test"]
    print("\nmean and std of test PR-AUC:")
    print(test.groupby(["experiment", "variant"])["pr_auc"].agg(["mean", "std", "count"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    main(parser.parse_args())
