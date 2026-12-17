"""Split the transactions by time and build the feature tables.

Writes to data/processed/:
    meta.parquet                  ids, timestamp, label, split
    features_transaction.parquet  features of the transaction alone
    features_time.parquet         rolling 1/7/30 day features per account
    features_graph.parquet        graph features (graph built from train only)

Usage:
    python build_features.py --nrows 500000
    python build_features.py                      # full file
    python build_features.py --no-communities     # skip Louvain (faster)
    python build_features.py --keep-tail          # keep days after 10 September
"""

import argparse
import time

import pandas as pd

from src.data import (PROCESSED_DIR, RAW_DIR, SIMULATION_END, TARGET,
                      basic_transaction_features, load_transactions, time_split)
from src.graph_features import account_features, add_graph_features, build_graph
from src.time_features import add_time_features


def main(args):
    t0 = time.time()
    end = None if args.keep_tail else SIMULATION_END
    tx = load_transactions(RAW_DIR / "HI-Small_Trans.csv", nrows=args.nrows, end=end)
    print(f"Loaded {len(tx):,} transactions"
          + ("" if end is None else f" (before {end:%Y-%m-%d})"))

    train, val, test = time_split(tx, train_frac=0.6, val_frac=0.2)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(f"  {name:5s} {len(part):>10,} rows  {part['timestamp'].min()} -> "
              f"{part['timestamp'].max()}  laundering {part[TARGET].mean():.3%}")

    basic = basic_transaction_features(tx)

    # rolling features only look backwards, so computing on everything is fine
    time_feats = add_time_features(tx)
    print(f"Time features done ({time.time() - t0:.0f}s)")

    # graph from training period only, otherwise test info leaks into train
    g = build_graph(train)
    print(f"Train graph: {g.number_of_nodes():,} accounts, {g.number_of_edges():,} edges")
    acct = account_features(train, g, betweenness_samples=args.betweenness_samples,
                            communities=not args.no_communities)
    graph_feats = add_graph_features(tx, acct)
    print(f"Graph features done ({time.time() - t0:.0f}s)")

    # sanity check: medians for normal vs laundering in train
    cols = ["src_out_degree", "dst_in_degree", "src_pagerank", "src_reciprocity",
            "src_pass_through_ratio"]
    print(graph_feats.loc[train.index, cols].groupby(train[TARGET]).median().T
          .rename(columns={0: "normal", 1: "laundering"}).to_string())

    split = pd.Series("train", index=tx.index)
    split[val.index] = "val"
    split[test.index] = "test"

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tx[["tx_id", "timestamp", "src", "dst", TARGET]].assign(split=split).to_parquet(
        PROCESSED_DIR / "meta.parquet")
    basic.to_parquet(PROCESSED_DIR / "features_transaction.parquet")
    time_feats.to_parquet(PROCESSED_DIR / "features_time.parquet")
    graph_feats.to_parquet(PROCESSED_DIR / "features_graph.parquet")
    print(f"Saved feature tables to {PROCESSED_DIR} ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nrows", type=int, default=None)
    parser.add_argument("--betweenness-samples", type=int, default=200)
    parser.add_argument("--no-communities", action="store_true")
    parser.add_argument("--keep-tail", action="store_true",
                        help="keep the days after normal activity ends")
    main(parser.parse_args())
