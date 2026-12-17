# Money Laundering Detection

Detecting laundering transactions in the IBM AML dataset using graph-based account
features and time-window features.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```


## Data

IBM Transactions for Anti-Money Laundering, from Kaggle
(`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`). I'm using
`HI-Small_Trans.csv`. Put it in `data/raw/`.

## Running

```bash
python explore_data.py --nrows 500000
python build_features.py --nrows 500000
```

Drop `--nrows` to use the whole file. `explore_data.py` saves plots to
`reports/figures/`, and `build_features.py` saves the feature tables to `data/processed/`.

The data is split by time (60% train / 20% validation / 20% test), and the graph
features are built from the training period only.

Models (run after `build_features.py`, in this order):

```bash
python train_baselines.py         # logistic regression, decision tree
python train_boosting.py          # XGBoost, LightGBM, CatBoost
python imbalance_experiments.py   # class weights, undersampling, SMOTE variants
python tune_and_ensemble.py       # grid search vs Optuna, soft voting, stacking
python anomaly_detection.py       # Isolation Forest, LOF, One-Class SVM
python cost_and_calibration.py    # Platt / isotonic calibration, cost-based thresholds
python explain_shap.py            # SHAP: global importance, beeswarm, single transactions
python drift_analysis.py          # static vs retrained models over time, feature drift (PSI)
python split_experiments.py       # time vs shuffled split, seed spread, feature-group ablation
python summarize_results.py       # all results as tables in reports/summary.md
```

Each script writes a CSV to `reports/results/` and, where relevant, plots to
`reports/figures/`. Alert thresholds are always chosen on validation and applied to test.
