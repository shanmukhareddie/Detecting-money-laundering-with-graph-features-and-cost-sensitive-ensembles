"""Account-level graph features, computed with NetworkX.

Each account is a node; each pair of accounts that traded is a directed edge from payer
to receiver, weighted by the number and total value of their transactions.

Build the graph from the TRAINING period only, then attach the features to the
training, validation and test transactions with ``add_graph_features``.
"""

from __future__ import annotations

import networkx as nx
import pandas as pd


def build_graph(tx: pd.DataFrame) -> nx.DiGraph:
    """Collapse transactions into a weighted directed graph of accounts."""
    edges = (
        tx.groupby(["src", "dst"], observed=True)
        .agg(n_tx=("amount_paid", "size"), amount=("amount_paid", "sum"))
        .reset_index()
    )
    g = nx.DiGraph()
    g.add_weighted_edges_from(edges[["src", "dst", "n_tx"]].itertuples(index=False), weight="n_tx")
    nx.set_edge_attributes(
        g, {(s, d): a for s, d, a in edges[["src", "dst", "amount"]].itertuples(index=False)}, "amount"
    )
    return g


def account_features(
    tx: pd.DataFrame,
    g: nx.DiGraph | None = None,
    betweenness_samples: int | None = 200,
    communities: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """Return one row of graph features per account (index = account ID).

    Parameters
    ----------
    betweenness_samples
        Betweenness is slow on large graphs, so it is estimated from this many sampled
        nodes. Set to None to skip it.
    communities
        Run Louvain community detection and record the size of each account's
        community. Takes a few minutes on the full HI-Small file.
    """
    if g is None:
        g = build_graph(tx)

    # Transaction counts and money in and out.
    out_stats = tx.groupby("src", observed=True)["amount_paid"].agg(out_tx_count="size", out_amount="sum")
    in_stats = tx.groupby("dst", observed=True)["amount_received"].agg(in_tx_count="size", in_amount="sum")

    feats = pd.DataFrame(index=pd.Index(list(g.nodes), name="account"))
    feats = feats.join(out_stats).join(in_stats).fillna(0)

    # Number of distinct counterparties. Laundering often shows fan-out (one account
    # pays many) or fan-in (many accounts pay one).
    feats["out_degree"] = pd.Series(dict(g.out_degree()))
    feats["in_degree"] = pd.Series(dict(g.in_degree()))
    feats["fan_ratio"] = (feats["out_degree"] + 1) / (feats["in_degree"] + 1)
    # Money that passes straight through an account is a layering signal.
    feats["pass_through_ratio"] = feats["out_amount"] / (feats["in_amount"] + 1)

    # Influence in the network.
    feats["pagerank"] = pd.Series(nx.pagerank(g, weight="n_tx"))

    # Reciprocity: share of counterparties the money also flows back from (2-cycles).
    recip = {}
    for node in g.nodes:
        succ = set(g.successors(node))
        recip[node] = len(succ & set(g.predecessors(node))) / len(succ) if succ else 0.0
    feats["reciprocity"] = pd.Series(recip)

    ug = g.to_undirected()
    feats["clustering"] = pd.Series(nx.clustering(ug))
    feats["triangles"] = pd.Series(nx.triangles(ug))

    if betweenness_samples:
        k = min(betweenness_samples, g.number_of_nodes())
        feats["betweenness"] = pd.Series(nx.betweenness_centrality(g, k=k, seed=seed))

    if communities:
        comms = nx.community.louvain_communities(ug, seed=seed)
        size = {node: len(c) for c in comms for node in c}
        feats["community_size"] = pd.Series(size)

    return feats


def add_graph_features(tx: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Attach account features to each transaction, once for payer and once for receiver.

    Accounts that never appeared in the training graph get missing values plus a
    ``*_seen`` flag of 0. XGBoost, LightGBM and CatBoost handle the missing values
    themselves; for scikit-learn models, impute them first.
    """
    src = feats.add_prefix("src_").reindex(tx["src"]).set_index(tx.index)
    dst = feats.add_prefix("dst_").reindex(tx["dst"]).set_index(tx.index)
    out = pd.concat([src, dst], axis=1)
    out["src_seen"] = tx["src"].isin(feats.index).astype(int)
    out["dst_seen"] = tx["dst"].isin(feats.index).astype(int)
    return out
