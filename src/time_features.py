"""Rolling time-window features per account.

Each feature only looks BACKWARDS in time from the transaction (the window ends at the
transaction itself), and no labels are used. So it is safe to compute them on the whole
dataset at once, before splitting.
"""

from __future__ import annotations

import pandas as pd

WINDOWS = ["1D", "7D", "30D"]


def _rolling(tx: pd.DataFrame, key: str, value: str, window: str) -> pd.DataFrame:
    """Rolling count and sum of ``value`` per ``key`` account, aligned to ``tx``'s index."""
    ordered = tx[[key, "timestamp", value]].sort_values([key, "timestamp"], kind="stable")
    rolled = (
        ordered.set_index("timestamp")
        .groupby(key, sort=True, observed=True)[value]
        .rolling(window)
        .agg(["count", "sum"])
    )
    # groupby(sort=True) returns the groups in the same order as ``ordered``.
    rolled.index = ordered.index
    return rolled.reindex(tx.index)


def add_time_features(tx: pd.DataFrame, windows: list[str] = WINDOWS) -> pd.DataFrame:
    """Return a DataFrame of time-window features, one row per transaction."""
    out = pd.DataFrame(index=tx.index)

    for w in windows:
        sent = _rolling(tx, "src", "amount_paid", w)
        out[f"src_sent_count_{w}"] = sent["count"]
        out[f"src_sent_sum_{w}"] = sent["sum"]

        received = _rolling(tx, "dst", "amount_received", w)
        out[f"dst_received_count_{w}"] = received["count"]
        out[f"dst_received_sum_{w}"] = received["sum"]

    # How unusual this amount is for the payer, compared with its last 30 days.
    out["amount_vs_src_30d_mean"] = tx["amount_paid"] / (
        out["src_sent_sum_30D"] / out["src_sent_count_30D"] + 1
    )

    # Hours since the payer's previous transaction (fast bursts are suspicious).
    ordered = tx[["src", "timestamp"]].sort_values(["src", "timestamp"], kind="stable")
    gap = ordered.groupby("src", observed=True)["timestamp"].diff().dt.total_seconds() / 3600
    out["src_hours_since_prev"] = gap.reindex(tx.index)

    return out
