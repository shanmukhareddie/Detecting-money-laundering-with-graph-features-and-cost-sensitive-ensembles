# Money Laundering Detection

Detecting laundering transactions in the IBM AML dataset using graph-based account
features and time-window features.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost also needs OpenMP: `brew install libomp`.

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
