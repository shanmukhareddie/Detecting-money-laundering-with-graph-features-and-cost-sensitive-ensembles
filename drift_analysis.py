"""Does the model get worse over time, and does retraining help?

Uses the transaction + time-window features. Graph features are left out because they
are built from a fixed training graph and would have to be rebuilt for every window;
the time-window features only look backwards, so they are valid on any day.

1. Performance over time, testing on one day at a time (from 4 September):
   - static:    trained once on the original training period (1-6 Sep), never updated
   - expanding: retrained every day on all earlier days
   - sliding:   retrained every day on the previous 3 days only
   Days inside the static model's training period are skipped for that model.
2. Feature drift: population stability index (PSI) of each feature on each day,
   compared with the training period. Rule of thumb: < 0.1 stable, 0.1-0.25 moderate,
   > 0.25 large shift.

Results: reports/results/drift_daily.csv, reports/results/drift_psi.csv,
reports/figures/drift_performance.png, reports/figures/drift_psi.png

Usage:
    python drift_analysis.py
    python drift_analysis.py --window-days 2
"""

import argparse
import time
import warnings

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data import PROCESSED_DIR, PROJECT_ROOT, SIMULATION_END, TARGET
from src.modeling import RESULTS_DIR, categorical_columns

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
SEED = 42

# fixed settings (no validation set inside the rolling windows); the number of trees
# is close to where early stopping ended on this feature set
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=63, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, min_child_weight=1,
                  min_child_samples=50, reg_lambda=1.0, n_jobs=-1, random_state=SEED, verbose=-1)


def load():
    meta = pd.read_parquet(PROCESSED_DIR / "meta.parquet")
    X = pd.concat([pd.read_parquet(PROCESSED_DIR / f"features_{t}.parquet")
                   for t in ["transaction", "time"]], axis=1)
    keep = (meta["timestamp"] < SIMULATION_END).to_numpy()
    meta, X = meta[keep], X[keep]
    return meta, X, meta[TARGET].to_numpy(), meta["timestamp"].dt.normalize().to_numpy()


def fit(X, y):
    return lgb.LGBMClassifier(**LGB_PARAMS).fit(X, y)


def psi(expected, actual, bins=10):
    """Population stability index between two samples of one numeric feature."""
    edges = np.unique(np.nanquantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected[~np.isnan(expected)], edges)[0] / max((~np.isnan(expected)).sum(), 1)
    a = np.histogram(actual[~np.isnan(actual)], edges)[0] / max((~np.isnan(actual)).sum(), 1)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_categorical(expected, actual):
    cats = expected.cat.categories
    e = expected.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    a = actual.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def main(args):
    meta, X, y, day = load()
    days = np.unique(day)
    train_mask = (meta["split"] == "train").to_numpy()
    train_end = meta.loc[train_mask, "timestamp"].max()
    print(f"{len(X):,} transactions, {len(days)} days, static model trained up to {train_end}")

    t0 = time.time()
    static = fit(X[train_mask], y[train_mask])
    print(f"  static model: {time.time() - t0:.0f}s")

    rows = []
    for d in days[args.first_test_day:]:
        test = day == d
        if y[test].sum() == 0:
            continue
        row = {"day": pd.Timestamp(d).date(), "transactions": int(test.sum()),
               "laundering": int(y[test].sum()), "laundering_rate": y[test].mean()}

        models = {}
        if pd.Timestamp(d) > train_end.normalize():  # day fully after the training period
            models["static"] = static
        t0 = time.time()
        models["expanding"] = fit(X[day < d], y[day < d])
        window = (day < d) & (day >= d - np.timedelta64(args.window_days, "D"))
        models["sliding"] = fit(X[window], y[window])

        for name, m in models.items():
            s = m.predict_proba(X[test])[:, 1]
            row[f"{name}_pr_auc"] = average_precision_score(y[test], s)
            row[f"{name}_roc_auc"] = roc_auc_score(y[test], s)
        rows.append(row)
        print(f"  {row['day']}: " + ", ".join(f"{k.replace('_pr_auc', '')} {v:.3f}"
                                             for k, v in row.items() if k.endswith("pr_auc"))
              + f"  ({time.time() - t0:.0f}s)")

    daily = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(RESULTS_DIR / "drift_daily.csv", index=False)
    print("\nPR-AUC by test day")
    print(daily.to_string(index=False, float_format="{:.4f}".format))

    # ----- feature drift (PSI against the training period) -----
    psi_rows = []
    cats = set(categorical_columns(X))
    for d in days:
        sel = day == d
        # day_of_week is constant within a day, so its PSI is meaningless here
        for c in X.columns.drop("day_of_week"):
            if c in cats:
                v = psi_categorical(X.loc[train_mask, c], X.loc[sel, c])
            else:
                v = psi(X.loc[train_mask, c].to_numpy(float), X.loc[sel, c].to_numpy(float))
            psi_rows.append({"day": pd.Timestamp(d).date(), "feature": c, "psi": v})
    psi_df = pd.DataFrame(psi_rows).pivot(index="feature", columns="day", values="psi")
    psi_df["max_after_train"] = psi_df[[c for c in psi_df.columns
                                        if pd.Timestamp(c) > train_end.normalize()]].max(axis=1)
    psi_df = psi_df.sort_values("max_after_train", ascending=False)
    psi_df.to_csv(RESULTS_DIR / "drift_psi.csv")
    print("\nFeatures with the largest drift after training (PSI)")
    print(psi_df["max_after_train"].head(10).to_string(float_format="{:.3f}".format))

    plot(daily, psi_df, train_end)


def plot(daily, psi_df, train_end):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = pd.to_datetime(daily["day"])
    for name, style in [("static", "o-"), ("expanding", "s-"), ("sliding", "^-")]:
        col = f"{name}_pr_auc"
        if col in daily:
            ax.plot(x, daily[col], style, label=name)
    ax.axvline(train_end, color="k", ls="--", lw=1)
    ax.text(train_end, ax.get_ylim()[1], " end of training\n period", fontsize=8, va="top")
    ax2 = ax.twinx()
    ax2.bar(x, daily["laundering_rate"] * 100, color="lightgrey", alpha=0.5, width=0.6, zorder=0)
    ax2.set_ylabel("Laundering rate (%)", color="grey")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_ylabel("PR-AUC on that day")
    ax.set_title("Performance over time: static vs retrained models")
    ax.legend(loc="lower left")
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "drift_performance.png", dpi=150)
    plt.close()

    top = psi_df.drop(columns="max_after_train").head(15)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(top.to_numpy(), aspect="auto", cmap="Reds", vmin=0, vmax=max(0.3, top.to_numpy().max()))
    ax.set_xticks(range(top.shape[1]), [pd.Timestamp(c).strftime("%b %d") for c in top.columns],
                  rotation=45, ha="right")
    ax.set_yticks(range(len(top)), top.index)
    for i in range(top.shape[0]):
        for j in range(top.shape[1]):
            ax.text(j, i, f"{top.iat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    plt.colorbar(im, ax=ax, label="PSI vs training period")
    ax.set_title("Feature drift (top 15 features, PSI > 0.25 = large shift)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "drift_psi.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-days", type=int, default=3, help="sliding window length")
    parser.add_argument("--first-test-day", type=int, default=3,
                        help="index of the first test day (needs earlier days to train on)")
    main(parser.parse_args())
