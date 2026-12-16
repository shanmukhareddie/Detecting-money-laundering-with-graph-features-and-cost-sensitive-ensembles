"""Probability calibration and cost-based alert thresholds.

Calibration: Platt scaling and isotonic regression, fitted on validation scores and
checked on test (Brier score, log loss, expected calibration error, reliability plot).

Cost: missing a launderer (false negative) costs much more than investigating an
innocent transaction (false positive). With cost ratio r = cost_FN / cost_FP, the test
cost of each way of choosing the threshold is compared:
    default_0.5       predict laundering if p >= 0.5
    best_f1_val       threshold with the best F1 on validation
    min_cost_val      threshold with the lowest cost on validation
    bayes_raw         theoretical optimum 1 / (1 + r), applied to raw probabilities
    bayes_platt       same, on Platt-calibrated probabilities
    bayes_isotonic    same, on isotonic-calibrated probabilities

The Bayes threshold is only optimal if the probabilities are calibrated, which is what
this comparison checks.

Results: reports/results/calibration.csv, reports/results/cost_thresholds.csv,
reports/figures/reliability.png, reports/figures/cost_vs_threshold.png

Usage:
    python cost_and_calibration.py
    python cost_and_calibration.py --model xgboost_tuned --ratios 10 100 1000
"""

import argparse

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from src.data import PROJECT_ROOT
from src.modeling import (FEATURE_SETS, MODELS_DIR, RESULTS_DIR, best_f1_threshold,
                          load_dataset, predict_scores)

FIG_DIR = PROJECT_ROOT / "reports" / "figures"
EPS = 1e-7


def expected_calibration_error(y, p, n_bins=10):
    """ECE with equal-count bins (equal-width bins are almost all empty here)."""
    bins = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return ece


def fit_calibrators(y_val, s_val):
    platt = LogisticRegression(C=1e6, max_iter=1000)
    platt.fit(logit(np.clip(s_val, EPS, 1 - EPS)).reshape(-1, 1), y_val)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s_val, y_val)
    return {
        "raw": lambda s: s,
        "platt": lambda s: platt.predict_proba(logit(np.clip(s, EPS, 1 - EPS)).reshape(-1, 1))[:, 1],
        "isotonic": lambda s: iso.predict(s),
    }


def total_cost(y, p, thr, ratio):
    pred = p >= thr
    fn = int(((~pred) & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    return fn * ratio + fp, fn, fp


def min_cost_threshold(y, p, ratio):
    # candidate thresholds: unique scores of positives plus a grid, enough to find the minimum
    cands = np.unique(np.concatenate([np.quantile(p, np.linspace(0.9, 1, 400)), p[y == 1]]))
    costs = [total_cost(y, p, t, ratio)[0] for t in cands]
    return float(cands[int(np.argmin(costs))])


def main(args):
    d = load_dataset(args.features)
    model = joblib.load(MODELS_DIR / f"{args.model}__{args.features}.joblib")
    s_val, s_test = predict_scores(model, d["X_val"]), predict_scores(model, d["X_test"])
    y_val, y_test = d["y_val"], d["y_test"]
    print(f"Model: {args.model} on {args.features}\n")

    cal = fit_calibrators(y_val, s_val)
    p_test = {k: f(s_test) for k, f in cal.items()}

    # ----- calibration -----
    cal_rows = []
    for k, p in p_test.items():
        cal_rows.append({"method": k, "brier": brier_score_loss(y_test, p),
                         "log_loss": log_loss(y_test, np.clip(p, EPS, 1 - EPS)),
                         "ece": expected_calibration_error(y_test, p),
                         "mean_predicted": p.mean(), "actual_rate": y_test.mean()})
    cal_df = pd.DataFrame(cal_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cal_df.to_csv(RESULTS_DIR / "calibration.csv", index=False)
    print("Calibration on test")
    print(cal_df.to_string(index=False, float_format="{:.5f}".format), "\n")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k, p in p_test.items():
        frac, mean_p = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
        ax.plot(mean_p, frac, marker="o", label=k)
    lims = [1e-5, 1]
    ax.plot(lims, lims, "k--", lw=1, label="perfect")
    ax.set(xscale="log", yscale="log", xlim=lims, ylim=lims,
           xlabel="Mean predicted probability", ylabel="Observed laundering rate",
           title="Reliability on test (equal-count bins)")
    ax.legend()
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / "reliability.png", dpi=150)
    plt.close()

    # ----- cost-based thresholds -----
    p_val = {k: f(s_val) for k, f in cal.items()}
    rows = []
    for r in args.ratios:
        bayes = 1 / (1 + r)
        choices = {
            "default_0.5": ("raw", 0.5),
            "best_f1_val": ("raw", best_f1_threshold(y_val, s_val)),
            "min_cost_val": ("raw", min_cost_threshold(y_val, s_val, r)),
            "bayes_raw": ("raw", bayes),
            "bayes_platt": ("platt", bayes),
            "bayes_isotonic": ("isotonic", bayes),
        }
        for name, (k, thr) in choices.items():
            cost, fn, fp = total_cost(y_test, p_test[k], thr, r)
            tp = int(y_test.sum()) - fn
            rows.append({"cost_ratio": r, "rule": name, "probabilities": k, "threshold": thr,
                         "test_cost": cost, "missed": fn, "false_alerts": fp,
                         "recall": tp / y_test.sum(), "precision": tp / max(tp + fp, 1)})
    cost_df = pd.DataFrame(rows)
    cost_df.to_csv(RESULTS_DIR / "cost_thresholds.csv", index=False)
    print("Test cost by threshold rule (cost of a false alert = 1)")
    print(cost_df.to_string(index=False, float_format="{:.4f}".format))

    # cost curve for the middle ratio
    r = args.ratios[len(args.ratios) // 2]
    thrs = np.logspace(-5, 0, 300)
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in ["raw", "platt", "isotonic"]:
        ax.plot(thrs, [total_cost(y_test, p_test[k], t, r)[0] for t in thrs], label=k)
    ax.axvline(1 / (1 + r), color="k", ls="--", lw=1, label="Bayes threshold 1/(1+r)")
    ax.set(xscale="log", xlabel="Threshold", ylabel="Test cost",
           title=f"Test cost vs threshold (missed launderer = {r} false alerts)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "cost_vs_threshold.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="lightgbm_tuned",
                        help="saved model name in models/, e.g. lightgbm_tuned, xgboost, catboost")
    parser.add_argument("--features", default="transaction+time+graph", choices=list(FEATURE_SETS))
    parser.add_argument("--ratios", type=float, nargs="+", default=[10, 100, 1000])
    main(parser.parse_args())
