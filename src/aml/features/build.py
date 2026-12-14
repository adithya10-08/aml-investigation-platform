"""Assemble the full feature table."""

from datetime import datetime

import polars as pl

from aml.features.graph import account_graph_features, join_graph_features
from aml.features.tabular import passthrough_feature, row_features, velocity_features

ID_COLS = ["txn_id", "ts", "from_account", "to_account", "is_laundering", "split"]
RAW_COLS = ["amount_received", "receiving_currency", "amount_paid", "payment_currency",
            "payment_format"]


def build_features(txns: pl.DataFrame, graph_cutoff: datetime) -> pl.DataFrame:
    """Return ID columns + numeric feature columns, sorted by time."""
    df = row_features(txns)
    df = velocity_features(df)
    df = passthrough_feature(df)
    graph = account_graph_features(txns.filter(pl.col("ts") < graph_cutoff))
    df = join_graph_features(df, graph)
    return df.drop(RAW_COLS).sort("ts", "txn_id")


def feature_columns(df: pl.DataFrame, include_graph: bool = True) -> list[str]:
    cols = [c for c in df.columns if c not in ID_COLS]
    if not include_graph:
        cols = [c for c in cols if "_g_" not in c]
    return cols
