"""Logistic regression and decision tree baselines on each feature set.

Results go to reports/results/baselines.csv. The threshold is picked on validation
(best F1) and then applied to test.
"""

import time

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from src.modeling import (FEATURE_SETS, MODELS_DIR, load_dataset, make_preprocessor,
                          save_results, score_report)


def models():
    return {
        "logistic_regression": make_pipeline(
            make_preprocessor(), LogisticRegression(max_iter=2000, C=1.0)),
        "decision_tree": make_pipeline(
            make_preprocessor(), DecisionTreeClassifier(max_depth=8, min_samples_leaf=50,
                                                        random_state=42)),
    }


def main():
    rows = []
    MODELS_DIR.mkdir(exist_ok=True)
    for feature_set in FEATURE_SETS:
        d = load_dataset(feature_set)
        print(f"\n== {feature_set}: {d['X_train'].shape[1]} features ==")
        for name, model in models().items():
            t0 = time.time()
            model.fit(d["X_train"], d["y_train"])
            s_val = model.predict_proba(d["X_val"])[:, 1]
            s_test = model.predict_proba(d["X_test"])[:, 1]
            rows += score_report(name, d["y_val"], s_val, d["y_test"], s_test,
                                 features=feature_set, train_seconds=round(time.time() - t0, 1))
            print(f"  {name}: {time.time() - t0:.0f}s")
            joblib.dump(model, MODELS_DIR / f"{name}__{feature_set}.joblib")

    print()
    save_results(rows, "baselines.csv")


if __name__ == "__main__":
    main()
