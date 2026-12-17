"""Load, clean and split the IBM AML transactions data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# The raw CSV has two columns both called "Account"; pandas renames the second to "Account.1".
RENAME = {
    "Timestamp": "timestamp",
    "From Bank": "from_bank",
    "Account": "from_account",
    "To Bank": "to_bank",
    "Account.1": "to_account",
    "Amount Received": "amount_received",
    "Receiving Currency": "receiving_currency",
    "Amount Paid": "amount_paid",
    "Payment Currency": "payment_currency",
    "Payment Format": "payment_format",
    "Is Laundering": "is_laundering",
}

TARGET = "is_laundering"

# Normal activity in HI-Small stops after 10 September. The days after that only hold
# the tail ends of laundering schemes (~60% of those rows are laundering), which makes
# them trivially easy and inflates test scores, so they are dropped by default.
SIMULATION_END = pd.Timestamp("2022-09-11")


def load_transactions(path: str | Path, nrows: int | None = None,
                      end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Read the raw CSV and return a clean DataFrame sorted by time.

    Adds:
      - ``src`` and ``dst``: unique account IDs (account numbers only repeat across
        banks, so the bank is part of the ID)
      - ``tx_id``: a row number that keeps its meaning after sorting and splitting

    If ``end`` is given, transactions at or after it are dropped.
    """
    df = pd.read_csv(path, nrows=nrows)
    df = df.rename(columns=RENAME)

    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y/%m/%d %H:%M")
    if end is not None:
        df = df[df["timestamp"] < end]
    df["src"] = df["from_bank"].astype(str) + "_" + df["from_account"].astype(str)
    df["dst"] = df["to_bank"].astype(str) + "_" + df["to_account"].astype(str)

    for col in ["receiving_currency", "payment_currency", "payment_format"]:
        df[col] = df[col].astype("category")

    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    df["tx_id"] = df.index
    return df


def time_split(
    df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by time: the earliest transactions train, the latest test.

    Splits on row position after sorting by time, so each part gets the stated share
    of transactions. Never shuffle: a random split lets the model learn from the future.
    """
    df = df.sort_values("timestamp", kind="stable")
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]


def basic_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features that only look at the transaction itself (the 'no graph' baseline)."""
    out = pd.DataFrame(index=df.index)
    out["amount_paid"] = df["amount_paid"]
    out["log_amount_paid"] = (df["amount_paid"].clip(lower=0) + 1).transform("log")
    out["hour"] = df["timestamp"].dt.hour
    out["day_of_week"] = df["timestamp"].dt.dayofweek
    out["same_bank"] = (df["from_bank"] == df["to_bank"]).astype(int)
    out["self_transfer"] = (df["src"] == df["dst"]).astype(int)
    out["currency_change"] = (
        df["payment_currency"].astype(str) != df["receiving_currency"].astype(str)
    ).astype(int)
    # Launderers often use round amounts.
    out["is_round_amount"] = (df["amount_paid"] % 100 == 0).astype(int)
    out["payment_format"] = df["payment_format"]
    out["payment_currency"] = df["payment_currency"]
    return out
