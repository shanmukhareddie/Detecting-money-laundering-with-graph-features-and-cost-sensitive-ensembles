"""Quick look at the transactions: class imbalance, payment formats, amounts, time.

Usage:
    python explore_data.py
    python explore_data.py --nrows 500000
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data import PROJECT_ROOT, RAW_DIR, SIMULATION_END, TARGET, load_transactions

FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def main(nrows):
    tx = load_transactions(RAW_DIR / "HI-Small_Trans.csv", nrows=nrows)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    print(f"{len(tx):,} transactions, {tx['src'].nunique():,} paying accounts, "
          f"{tx['dst'].nunique():,} receiving accounts")
    print(f"From {tx['timestamp'].min()} to {tx['timestamp'].max()}")

    rate = tx[TARGET].mean()
    print(f"Laundering: {tx[TARGET].sum():,} transactions ({rate:.3%})")
    tail = tx[tx["timestamp"] >= SIMULATION_END]
    print(f"After {SIMULATION_END:%Y-%m-%d}: {len(tail):,} transactions, "
          f"{tail[TARGET].mean():.1%} laundering (dropped in build_features.py)")
    print(f"Always predicting 'not laundering' would give {1 - rate:.2%} accuracy\n")

    # laundering rate per payment format
    by_format = (tx.groupby("payment_format", observed=True)[TARGET]
                 .agg(transactions="size", laundering_rate="mean")
                 .sort_values("laundering_rate", ascending=False))
    print(by_format.to_string(), "\n")

    ax = by_format["laundering_rate"].plot.barh(figsize=(7, 4))
    ax.set_xlabel("Share of transactions that are laundering")
    ax.set_title("Laundering rate by payment format")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "laundering_by_payment_format.png", dpi=150)
    plt.close()

    # amounts, normal vs laundering
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, name in [(0, "Normal"), (1, "Laundering")]:
        amounts = tx.loc[tx[TARGET] == label, "amount_paid"].clip(lower=1)
        sns.kdeplot(amounts, log_scale=True, ax=ax, label=name)
    ax.set_xlabel("Amount paid (log scale)")
    ax.set_title("Transaction amounts")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "amount_distribution.png", dpi=150)
    plt.close()

    # volume over time
    daily = tx.set_index("timestamp")[TARGET].resample("D").agg(["size", "sum"])
    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax1.bar(daily.index, daily["size"], color="lightgrey")
    ax1.set_ylabel("Transactions per day")
    ax2 = ax1.twinx()
    ax2.plot(daily.index, daily["sum"], color="crimson", marker="o")
    ax2.set_ylabel("Laundering per day", color="crimson")
    ax1.axvline(SIMULATION_END - pd.Timedelta("12h"), color="k", ls="--", lw=1)
    ax1.text(SIMULATION_END, ax1.get_ylim()[1] * 0.9, " normal activity ends,\n rest is dropped",
             fontsize=8, va="top")
    ax1.set_title("Transactions over time")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "transactions_over_time.png", dpi=150)
    plt.close()

    print(f"Plots saved to {FIG_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nrows", type=int, default=None, help="read only the first N rows")
    main(parser.parse_args().nrows)
