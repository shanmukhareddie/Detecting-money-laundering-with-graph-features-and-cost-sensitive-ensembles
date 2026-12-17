# Detecting Money Laundering with Graph Features and Cost-Sensitive Ensembles

This is my Advanced Machine Learning project. The goal is to flag laundering
transactions in the IBM synthetic AML dataset using classical machine learning only
(no deep learning). Each transfer gets three kinds of features:

- fields of the transfer itself
- the sender's and receiver's recent activity
- the accounts' position in the transaction graph

Gradient-boosted trees are trained on these features. Alert thresholds are then set
from the cost of a missed case compared with a false alert, instead of the usual
0.5 cut-off.

## Main results

Time-based split, test set (1,015,448 transfers, 1,143 laundering). PR-AUC of a random
model is about 0.001.

| Model | Test PR-AUC | Precision | Recall |
|---|---|---|---|
| Logistic regression (all features) | 0.051 | 0.098 | 0.137 |
| Decision tree (all features) | 0.215 | 0.387 | 0.335 |
| XGBoost (all features, default) | 0.395 | 0.597 | 0.334 |
| LightGBM (tuned with Optuna) | 0.453 | 0.821 | 0.340 |
| Stacking (LightGBM + XGBoost + CatBoost) | **0.459** | 0.833 | 0.339 |

Other findings:

- **Feature groups.** Time-window features gave the largest gain, from about 0.07 to
  0.37 PR-AUC. Removing the graph features from the tuned model lowers its PR-AUC by
  about 0.04.
- **Shuffled split.** A random (shuffled) split gives 0.548, which overestimates
  performance on future data. That is why everything here uses a time-based split.
- **Cost-based threshold.** If a missed launderer costs as much as 100 false alerts,
  the threshold 1/(1+r) lowers the test cost by 43% compared with the F1-optimal
  threshold.
- **Anomaly detection.** Isolation Forest, LOF and One-Class SVM all stay below 0.01
  PR-AUC.
- **Explainability.** SHAP ranks the payment format, the time since the sender's
  previous transfer, and the sender's number of outgoing transfers as the most
  important features.

All result tables are in `reports/results/`, and `reports/summary.md` collects them.
Plots are in `reports/figures/`.

## Data

IBM Transactions for Anti-Money Laundering, from Kaggle
(`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`). I use
`HI-Small_Trans.csv` (5.08 million transfers). Put it in `data/raw/`.

Normal activity in the file stops on 10 September 2022. The rows after that date
(1,108 transfers, 59% of them laundering) are dropped, because a model could otherwise
learn the date instead of the behaviour. Use `--keep-tail` in `build_features.py` to
keep them.

The data is split by time: the first 60% of transfers for training, the next 20% for
validation and the last 20% for testing. Graph features are built from the training
period only, and time-window features only look backwards, so nothing from the future
leaks into training.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Package versions are pinned in `requirements.txt`.

## Running

```bash
python explore_data.py            # plots of the raw data
python build_features.py          # feature tables -> data/processed/
```

`--nrows 500000` makes both scripts run quickly for testing, but that only covers the
first six days of data.

Models (run after `build_features.py`, in this order):

```bash
python train_baselines.py         # logistic regression, decision tree
python train_boosting.py          # XGBoost, LightGBM, CatBoost on each feature set
python imbalance_experiments.py   # class weights, undersampling, SMOTE variants
python tune_and_ensemble.py       # grid search vs Optuna, soft voting, stacking
python anomaly_detection.py       # Isolation Forest, LOF, One-Class SVM
python cost_and_calibration.py    # Platt / isotonic calibration, cost-based thresholds
python explain_shap.py --model lightgbm_tuned   # SHAP importance and single transactions
python drift_analysis.py          # static vs retrained models over time, feature drift (PSI)
python split_experiments.py       # time vs shuffled split, seed spread, feature-group ablation
python summarize_results.py       # all results as tables in reports/summary.md
```

Each script writes a CSV to `reports/results/` and, where relevant, plots to
`reports/figures/`. Alert thresholds are always chosen on validation and applied to test.
`train_boosting.py` and `tune_and_ensemble.py` accept `--gpu` to train XGBoost and
CatBoost on a GPU.

### On the DCE cluster

The full pipeline takes a few hours on a laptop, so I ran it on the CentraleSupélec
DCE cluster. The scripts in `dce/` do this:

```bash
bash dce/upload.sh <user>@dce.metz.centralesupelec.fr           # copy code and data
ssh <user>@dce.metz.centralesupelec.fr
cd ~/aml_project && bash dce/setup_env.sh                       # once: create the venv
bash dce/submit_all.sh                                          # submit the main steps as SLURM jobs
bash dce/download_results.sh <user>@dce.metz.centralesupelec.fr # from your machine, afterwards
```

`submit_all.sh` runs the CPU steps on `cpu_prod` and the boosting, tuning, cost and SHAP
steps on `gpu_prod_long`, as a chain of dependent jobs.

## Project structure

```
src/
  data.py               loading, cleaning, time split, transaction features
  time_features.py      rolling 1/7/30-day counts and sums per account
  graph_features.py     degree, PageRank, betweenness, clustering, communities, ...
  modeling.py           feature sets, preprocessing, evaluation helpers
*.py                    one script per experiment (see Running)
dce/                    SLURM job scripts for the DCE cluster
reports/results/        result tables (CSV)
reports/figures/        plots
data/                   raw and processed data (not in git)
models/                 trained models from the final run (joblib)
report/                 project report
```

## License

MIT
