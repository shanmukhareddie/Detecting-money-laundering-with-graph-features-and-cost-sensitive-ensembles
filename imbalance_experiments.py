"""Compare ways of handling the class imbalance, all with the same LightGBM model.

Only the training set is resampled; validation and test stay untouched. Features are
imputed, scaled and one-hot encoded first, because SMOTE-style methods use distances.

Results go to reports/results/imbalance.csv.

Usage:
    python imbalance_experiments.py
    python imbalance_experiments.py --features transaction+time
"""

import argparse
import time
import warnings

import lightgbm as lgb
import numpy as np
from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE
from imblearn.pipeline import make_pipeline as make_imb_pipeline
from imblearn.under_sampling import RandomUnderSampler

from src.modeling import FEATURE_SETS, load_dataset, make_preprocessor, save_results, score_report

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")

SEED = 42


def strategies(n_neg, n_pos):
    # sampling_strategy = minority / majority ratio after resampling
    return {
        "none": (None, {}),
        "class_weight": (None, {"scale_pos_weight": n_neg / n_pos}),
        # the full ratio (~1300) is very aggressive; sqrt is a common softer choice
        "class_weight_sqrt": (None, {"scale_pos_weight": (n_neg / n_pos) ** 0.5}),
        "random_undersample": (RandomUnderSampler(sampling_strategy=0.1, random_state=SEED), {}),
        "smote": (SMOTE(sampling_strategy=0.1, random_state=SEED), {}),
        "borderline_smote": (BorderlineSMOTE(sampling_strategy=0.1, random_state=SEED), {}),
        "adasyn": (ADASYN(sampling_strategy=0.1, random_state=SEED), {}),
        "undersample+smote": (make_imb_pipeline(
            RandomUnderSampler(sampling_strategy=0.05, random_state=SEED),
            SMOTE(sampling_strategy=0.2, random_state=SEED)), {}),
    }


def main(feature_set):
    d = load_dataset(feature_set)
    prep = make_preprocessor()
    X_train = prep.fit_transform(d["X_train"]).astype(np.float32)
    X_val = prep.transform(d["X_val"]).astype(np.float32)
    X_test = prep.transform(d["X_test"]).astype(np.float32)
    y_train = d["y_train"]

    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    print(f"Features: {feature_set} ({X_train.shape[1]} after encoding)")
    print(f"Train: {n_neg:,} normal, {n_pos:,} laundering\n")

    rows = []
    for name, (sampler, extra_params) in strategies(n_neg, n_pos).items():
        t0 = time.time()
        try:
            if sampler is None:
                X_res, y_res = X_train, y_train
            else:
                X_res, y_res = sampler.fit_resample(X_train, y_train)
        except (ValueError, RuntimeError) as e:
            print(f"  {name}: skipped ({e})")
            continue

        model = lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=0.05, num_leaves=63, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, min_child_weight=1, min_child_samples=50,
            reg_lambda=1.0, n_jobs=-1, random_state=SEED, verbose=-1, **extra_params,
        )
        model.fit(X_res, y_res, eval_set=[(X_val, d["y_val"])],
                  eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])

        s_val = model.predict_proba(X_val)[:, 1]
        s_test = model.predict_proba(X_test)[:, 1]
        rows += score_report("lightgbm", d["y_val"], s_val, d["y_test"], s_test,
                             strategy=name, train_rows=len(y_res),
                             train_positive_share=round(float(y_res.mean()), 4),
                             train_seconds=round(time.time() - t0, 1))
        print(f"  {name}: {len(y_res):,} rows after resampling, {time.time() - t0:.0f}s")

    print()
    save_results(rows, "imbalance.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="transaction+time+graph", choices=list(FEATURE_SETS))
    main(parser.parse_args().features)
