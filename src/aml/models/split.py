"""Time-based split. Random splits would let the model train on the future."""

from dataclasses import dataclass
from datetime import datetime

import polars as pl


@dataclass
class TimeSplit:
    train_end: datetime
    val_end: datetime


def time_split(ts: pl.Series, train_frac: float = 0.6, val_frac: float = 0.2) -> TimeSplit:
    """Cut points chosen on transaction-count quantiles of the timestamp."""
    s = ts.sort()
    n = len(s)
    return TimeSplit(train_end=s[int(n * train_frac)], val_end=s[int(n * (train_frac + val_frac))])


def assign(df: pl.DataFrame, split: TimeSplit) -> pl.DataFrame:
    return df.with_columns(
        pl.when(pl.col("ts") < split.train_end).then(pl.lit("train"))
        .when(pl.col("ts") < split.val_end).then(pl.lit("val"))
        .otherwise(pl.lit("test")).alias("split")
    )
