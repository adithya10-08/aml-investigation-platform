"""Account-level graph features computed on a transaction graph.

Built only from transactions before a cutoff (the end of the training period), so test
transactions never see graph structure from their own future. Uses scipy sparse
matrices instead of a NetworkX object so it fits in memory for ~500k accounts.
"""

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

GRAPH_COLS = ["g_scc_size", "g_wcc_size", "g_pagerank", "g_out_degree", "g_in_degree",
              "g_in_cycle", "g_flow_through", "g_fan_ratio"]


def _pagerank(adj: csr_matrix, alpha: float = 0.85, iters: int = 50, tol: float = 1e-8):
    n = adj.shape[0]
    out_deg = np.asarray(adj.sum(axis=1)).ravel()
    inv = np.divide(1.0, out_deg, out=np.zeros_like(out_deg, dtype=float), where=out_deg > 0)
    transition = adj.multiply(inv[:, None]).tocsr().T.tocsr()  # column-stochastic
    rank = np.full(n, 1.0 / n)
    dangling = out_deg == 0
    for _ in range(iters):
        new = alpha * (transition @ rank + rank[dangling].sum() / n) + (1 - alpha) / n
        if np.abs(new - rank).sum() < tol:
            return new
        rank = new
    return rank


def account_graph_features(txns: pl.DataFrame) -> pl.DataFrame:
    """One row per account with degree, flow and structural features."""
    edges = txns.filter(pl.col("from_account") != pl.col("to_account"))
    if edges.is_empty():
        return pl.DataFrame(schema={"account": pl.Utf8, **{c: pl.Float64 for c in GRAPH_COLS}})
    accounts = pl.concat([edges["from_account"], edges["to_account"]]).unique().sort()
    idx = pl.DataFrame({"account": accounts, "i": np.arange(len(accounts))})

    e = (edges.group_by("from_account", "to_account")
         .agg(pl.col("amount_paid").cast(pl.Float64).sum().alias("w"), pl.len().alias("n"))
         .join(idx.rename({"account": "from_account", "i": "s"}), on="from_account")
         .join(idx.rename({"account": "to_account", "i": "d"}), on="to_account"))
    n = len(accounts)
    adj = csr_matrix((np.ones(e.height), (e["s"].to_numpy(), e["d"].to_numpy())), shape=(n, n))

    _, scc = connected_components(adj, directed=True, connection="strong")
    scc_size = np.bincount(scc)[scc]
    _, wcc = connected_components(adj, directed=True, connection="weak")
    wcc_size = np.bincount(wcc)[wcc]
    pr = _pagerank(adj)

    out_stats = e.group_by("s").agg(pl.len().alias("g_out_degree"),
                                    pl.col("w").sum().alias("g_out_amount"))
    in_stats = e.group_by("d").agg(pl.len().alias("g_in_degree"),
                                   pl.col("w").sum().alias("g_in_amount"))
    feats = (
        idx.with_columns(
            pl.Series("g_scc_size", scc_size),
            pl.Series("g_wcc_size", wcc_size),
            pl.Series("g_pagerank", pr * n),  # scaled so the mean is ~1
        )
        .join(out_stats.rename({"s": "i"}), on="i", how="left")
        .join(in_stats.rename({"d": "i"}), on="i", how="left")
        .fill_null(0)
        .with_columns(
            (pl.col("g_scc_size") > 1).cast(pl.Int8).alias("g_in_cycle"),
            # share of incoming money that flows back out: ~1 for pass-through accounts
            (pl.col("g_out_amount") / pl.col("g_in_amount").clip(lower_bound=1.0))
            .clip(upper_bound=100).alias("g_flow_through"),
            (pl.col("g_out_degree") / (pl.col("g_in_degree") + 1)).alias("g_fan_ratio"),
        )
        .drop("i", "g_out_amount", "g_in_amount")
    )
    return feats


def join_graph_features(txns: pl.DataFrame, acct_feats: pl.DataFrame) -> pl.DataFrame:
    cols = [c for c in acct_feats.columns if c != "account"]
    src = acct_feats.rename({c: f"src_{c}" for c in cols}).rename({"account": "from_account"})
    dst = acct_feats.rename({c: f"dst_{c}" for c in cols}).rename({"account": "to_account"})
    out = txns.join(src, on="from_account", how="left").join(dst, on="to_account", how="left")
    # accounts unseen before the cutoff get 0s (no graph history)
    return out.with_columns(pl.col(r"^(src|dst)_g_.*$").fill_null(0))
