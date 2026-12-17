"""Collect the key results from reports/results/ into one Markdown file of tables.

Sections whose CSV doesn't exist yet are skipped. All model scores are on the test set
unless stated otherwise.

Usage:
    python summarize_results.py
    python summarize_results.py --compare dce_results/with_tail/reports/results

Writes reports/summary.md
"""

import argparse
from pathlib import Path

import pandas as pd

from src.data import PROJECT_ROOT
from src.modeling import RESULTS_DIR

OUT = PROJECT_ROOT / "reports" / "summary.md"
FEATURE_ORDER = ["transaction", "transaction+time", "transaction+time+graph"]


def md_table(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    """Small Markdown table writer (avoids needing the tabulate package)."""
    df = df.reset_index() if df.index.name or isinstance(df.index, pd.MultiIndex) else df
    fmt = lambda v: "" if pd.isna(v) else (floatfmt.format(v) if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(map(str, df.columns)) + " |",
             "|" + "|".join("---" for _ in df.columns) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def read(name, results_dir=None):
    path = Path(results_dir or RESULTS_DIR) / name
    return pd.read_csv(path) if path.exists() else None


def test_rows(df):
    return df[df["split"] == "test"] if "split" in df else df


def main(args):
    out = ["# Results summary", "",
           "Scores are on the test set unless stated otherwise. Thresholds are chosen on "
           "validation (best F1). PR-AUC of a random model equals the laundering rate (~0.001).", ""]

    # 1. feature sets
    frames = [d for d in (read("baselines.csv"), read("boosting.csv")) if d is not None]
    if frames:
        df = test_rows(pd.concat(frames, ignore_index=True))
        pivot = df.pivot_table(index="model", columns="features", values="pr_auc")
        pivot = pivot[[c for c in FEATURE_ORDER if c in pivot.columns]]
        out += ["## 1. Feature sets (PR-AUC)", "", md_table(pivot), ""]
        best = df.loc[df["pr_auc"].idxmax()]
        out += [f"Best: **{best['model']}** on **{best['features']}**, PR-AUC {best['pr_auc']:.3f}, "
                f"precision {best['precision']:.3f}, recall {best['recall']:.3f}.", ""]
        cols = ["model", "features", "pr_auc", "roc_auc", "precision", "recall", "f1", "alerts"]
        out += ["Full table:", "", md_table(df[cols].sort_values(["model", "features"])), ""]

    # 2. imbalance
    df = read("imbalance.csv")
    if df is not None:
        cols = ["strategy", "train_rows", "pr_auc", "precision", "recall", "f1", "alerts"]
        out += ["## 2. Class imbalance (LightGBM, all features)", "",
                md_table(test_rows(df)[cols].sort_values("pr_auc", ascending=False)), ""]

    # 3. tuning and ensembles
    tuning, params = read("tuning.csv"), RESULTS_DIR / "best_params.json"
    if tuning is not None:
        t = tuning.groupby(["model", "method"]).agg(trials=("trial", "size"),
                                                    best_val_pr_auc=("val_pr_auc", "max"),
                                                    mean_seconds=("seconds", "mean"))
        out += ["## 3. Hyperparameter tuning (validation PR-AUC)", "", md_table(t), ""]
        if params.exists():
            out += ["Best parameters:", "", "```json", params.read_text().strip(), "```", ""]
    df = read("ensembles.csv")
    if df is not None:
        cols = ["model", "pr_auc", "roc_auc", "precision", "recall", "f1", "alerts"]
        out += ["## 4. Tuned models and ensembles", "",
                md_table(test_rows(df)[cols].sort_values("pr_auc", ascending=False)), ""]

    # 5. anomaly detection
    df = read("anomaly.csv")
    if df is not None:
        cols = ["model", "fit_rows", "pr_auc", "roc_auc", "precision", "recall", "f1"]
        out += ["## 5. Unsupervised anomaly detection", "", md_table(test_rows(df)[cols]), ""]

    # 6. calibration and cost
    df = read("calibration.csv")
    if df is not None:
        out += ["## 6. Calibration (test)", "", md_table(df, "{:.5f}"), ""]
    df = read("cost_thresholds.csv")
    if df is not None:
        cols = ["cost_ratio", "rule", "threshold", "test_cost", "missed", "false_alerts", "recall", "precision"]
        out += ["## 7. Cost-based thresholds (cost of a false alert = 1)", "",
                md_table(df[cols], "{:.4f}"), ""]

    # 8. SHAP
    groups, imp = read("shap_groups.csv"), read("shap_importance.csv")
    if groups is not None:
        out += ["## 8. SHAP: share of importance by feature group", "", md_table(groups, "{:.1%}"), ""]
    if imp is not None:
        out += ["Top 10 features (mean |SHAP|, log-odds):", "",
                md_table(imp.head(10), "{:.3f}"), ""]

    # 9. drift
    df = read("drift_daily.csv")
    if df is not None:
        cols = ["day", "laundering", "laundering_rate"] + [c for c in
                ["static_pr_auc", "expanding_pr_auc", "sliding_pr_auc"] if c in df]
        out += ["## 9. Performance over time (PR-AUC per test day)", "", md_table(df[cols], "{:.4f}"), ""]
    psi_path = RESULTS_DIR / "drift_psi.csv"
    if psi_path.exists():
        psi = pd.read_csv(psi_path, index_col=0)["max_after_train"].head(10)
        out += ["Largest feature drift after the training period (PSI; > 0.25 = large):", "",
                md_table(psi.rename("max_psi").to_frame()), ""]

    # 10. robustness checks
    df = read("split_experiments.csv")
    if df is not None:
        t = test_rows(df).groupby(["experiment", "variant"]).agg(
            runs=("pr_auc", "size"), pr_auc=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
            f1=("f1", "mean"))
        out += ["## 10. Shuffled vs time split, seed spread, feature-group ablation "
                "(tuned LightGBM)", "", md_table(t), ""]

    # 11. effect of the post-simulation tail
    if args.compare:
        old = read("boosting.csv", args.compare)
        new = read("boosting.csv")
        if old is not None and new is not None:
            key = ["model", "features"]
            m = test_rows(old)[key + ["pr_auc"]].merge(test_rows(new)[key + ["pr_auc"]], on=key,
                                                       suffixes=("_with_tail", "_without_tail"))
            out += ["## 11. Effect of the days after 10 September (boosting, test PR-AUC)", "",
                    md_table(m), ""]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(out))
    print(f"Wrote {OUT} ({len(out)} lines)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", help="another results folder, e.g. the run with the tail")
    main(parser.parse_args())
