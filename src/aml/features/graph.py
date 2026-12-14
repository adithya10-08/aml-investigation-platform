"""Account-level graph features computed on a transaction graph.

Computed as daily snapshots: a transaction on day d gets graph features from the
transactions in the window [d - window_days, d), i.e. strictly before its own day. Every
row, in train and test alike, sees the same kind of graph (same window length, no
future data). Uses scipy sparse matrices instead of a NetworkX object so it fits in
memory for ~500k accounts.
"""

from datetime import timedelta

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


def snapshot_graph_features(txns: pl.DataFrame, window_days: int = 7) -> pl.DataFrame:
    """Per (account, day): graph features from the trailing window before that day.
    Only accounts active on that day are kept, to bound memory."""
    df = txns.with_columns(pl.col("ts").dt.date().alias("day"))
    out = []
    for day in df["day"].unique().sort():
        start = day - timedelta(days=window_days)
        hist = df.filter((pl.col("day") >= start) & (pl.col("day") < day))
        today = df.filter(pl.col("day") == day)
        active = pl.concat([today["from_account"], today["to_account"]]).unique()
        feats = account_graph_features(hist).filter(pl.col("account").is_in(active.implode()))
        out.append(feats.with_columns(pl.lit(day).alias("day")))
    return pl.concat(out, how="diagonal_relaxed") if out else pl.DataFrame()


def join_graph_features(txns: pl.DataFrame, snap: pl.DataFrame) -> pl.DataFrame:
    """Attach the sender's and receiver's snapshot features for the transaction's day."""
    cols = [c for c in snap.columns if c not in ("account", "day")]
    df = txns.with_columns(pl.col("ts").dt.date().alias("day"))
    src = snap.rename({c: f"src_{c}" for c in cols} | {"account": "from_account"})
    dst = snap.rename({c: f"dst_{c}" for c in cols} | {"account": "to_account"})
    out = (df.join(src, on=["from_account", "day"], how="left")
             .join(dst, on=["to_account", "day"], how="left").drop("day"))
    # accounts with no history in the window get 0s
    return out.with_columns(
        *[pl.col(f"{p}_{c}").cast(pl.Float64).fill_null(0) for p in ("src", "dst")
          for c in GRAPH_COLS])
