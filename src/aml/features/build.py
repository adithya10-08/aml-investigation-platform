"""Assemble the full feature table."""

import polars as pl

from aml.features.graph import join_graph_features, snapshot_graph_features
from aml.features.tabular import passthrough_feature, row_features, velocity_features

ID_COLS = ["txn_id", "ts", "from_account", "to_account", "is_laundering", "split"]
RAW_COLS = ["amount_received", "receiving_currency", "amount_paid", "payment_currency",
            "payment_format"]


def build_features(txns: pl.DataFrame, graph_window_days: int = 7) -> pl.DataFrame:
    """Return ID columns + numeric feature columns, sorted by time."""
    df = row_features(txns)
    df = velocity_features(df)
    df = passthrough_feature(df)
    df = join_graph_features(df, snapshot_graph_features(txns, graph_window_days))
    return df.drop(RAW_COLS).sort("ts", "txn_id")


def feature_columns(df: pl.DataFrame, include_graph: bool = True) -> list[str]:
    cols = [c for c in df.columns if c not in ID_COLS]
    if not include_graph:
        cols = [c for c in cols if "_g_" not in c]
    return cols
