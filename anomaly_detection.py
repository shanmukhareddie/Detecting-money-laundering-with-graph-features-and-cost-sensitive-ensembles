"""Unsupervised anomaly detection: can we find laundering without using labels?

Isolation Forest, Local Outlier Factor and One-Class SVM are fitted on training features
only, with no labels. LOF and One-Class SVM don't scale to millions of rows, so they are
fitted on a random sample of the training set.

Labels are only used afterwards, to evaluate and to pick the alert threshold on
validation (same as for the supervised models).

Also tests a hybrid: the Isolation Forest score added as an extra feature to LightGBM.

Results: reports/results/anomaly.csv

Usage:
    python anomaly_detection.py
    python anomaly_detection.py --sample 20000
"""

import argparse
import time
import warnings

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from src.modeling import FEATURE_SETS, load_dataset, make_preprocessor, save_results, score_report

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
SEED = 42


def main(args):
    d = load_dataset(args.features)
    prep = make_preprocessor()
    X_train = prep.fit_transform(d["X_train"]).astype(np.float32)
    X_val = prep.transform(d["X_val"]).astype(np.float32)
    X_test = prep.transform(d["X_test"]).astype(np.float32)
    print(f"Features: {args.features} ({X_train.shape[1]} after encoding)")

    rng = np.random.default_rng(SEED)
    sample = X_train[rng.choice(len(X_train), size=min(args.sample, len(X_train)), replace=False)]

    detectors = {
        "isolation_forest": (IsolationForest(n_estimators=300, max_samples=1024, n_jobs=-1,
                                             random_state=SEED), X_train),
        "local_outlier_factor": (LocalOutlierFactor(n_neighbors=50, novelty=True, n_jobs=-1), sample),
        "one_class_svm": (OneClassSVM(kernel="rbf", gamma="scale", nu=0.01), sample),
    }

    rows, iso = [], None
    for name, (det, X_fit) in detectors.items():
        t0 = time.time()
        det.fit(X_fit)
        # score_samples: higher = more normal, so flip the sign
        s_val, s_test = -det.score_samples(X_val), -det.score_samples(X_test)
        rows += score_report(name, d["y_val"], s_val, d["y_test"], s_test,
                             fit_rows=len(X_fit), seconds=round(time.time() - t0, 1))
        print(f"  {name}: fitted on {len(X_fit):,} rows, {time.time() - t0:.0f}s")
        if name == "isolation_forest":
            iso = det

    # hybrid: supervised LightGBM with and without the isolation forest score
    for with_score in [False, True]:
        t0 = time.time()
        extra = (lambda X: np.column_stack([X, -iso.score_samples(X)])) if with_score else (lambda X: X)
        model = lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, min_child_weight=1, min_child_samples=50, reg_lambda=1.0,
            n_jobs=-1, random_state=SEED, verbose=-1)
        model.fit(extra(X_train), d["y_train"], eval_set=[(extra(X_val), d["y_val"])],
                  eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
        name = "lightgbm+iforest_score" if with_score else "lightgbm"
        rows += score_report(name, d["y_val"], model.predict_proba(extra(X_val))[:, 1],
                             d["y_test"], model.predict_proba(extra(X_test))[:, 1],
                             fit_rows=len(X_train), seconds=round(time.time() - t0, 1))
        print(f"  {name}: {time.time() - t0:.0f}s")

    print()
    save_results(rows, "anomaly.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="transaction+time+graph", choices=list(FEATURE_SETS))
    parser.add_argument("--sample", type=int, default=20000,
                        help="training rows used to fit LOF and One-Class SVM")
    main(parser.parse_args())
