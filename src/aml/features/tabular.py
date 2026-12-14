"""Row-level and past-only behavioural features.

Leakage rule: a feature for a transaction at time t only uses transactions strictly
before t. Rolling windows use closed="left"; cumulative features subtract the current row.
"""

import polars as pl

FORMATS = ["ACH", "Cheque", "Credit Card", "Cash", "Wire", "Reinvestment", "Bitcoin"]


def row_features(df: pl.DataFrame) -> pl.DataFrame:
    """Features that depend only on the transaction itself."""
    amt = pl.col("amount_paid").cast(pl.Float64)
    return df.with_columns(
        amt.log1p().alias("log_amount"),
        pl.col("ts").dt.hour().alias("hour"),
        pl.col("ts").dt.weekday().alias("weekday"),
        ((amt % 100) == 0).cast(pl.Int8).alias("is_round_100"),
        (pl.col("payment_currency") != pl.col("receiving_currency"))
        .cast(pl.Int8).alias("currency_mismatch"),
        (pl.col("from_account").str.split("_").list.first()
         != pl.col("to_account").str.split("_").list.first()).cast(pl.Int8).alias("cross_bank"),
        (pl.col("from_account") == pl.col("to_account")).cast(pl.Int8).alias("self_transfer"),
        *[
            (pl.col("payment_format") == f).cast(pl.Int8)
            .alias("fmt_" + f.lower().replace(" ", "_"))
            for f in FORMATS
        ],
    )


def _rolling(df: pl.DataFrame, key: str, period: str, prefix: str) -> pl.DataFrame:
    """Count and sum of an account's transactions in the window [t - period, t)."""
    keyed = df.select(key, "ts", pl.col("amount_paid").cast(pl.Float64)).sort(key, "ts")
    rolled = keyed.rolling(index_column="ts", period=period, group_by=key, closed="left").agg(
        pl.len().alias(f"{prefix}_cnt_{period}"),
        pl.col("amount_paid").sum().alias(f"{prefix}_sum_{period}"),
    )
    # rows sharing (account, ts) get identical values; keep one per pair for the join
    return rolled.unique(subset=[key, "ts"], keep="first")


def velocity_features(df: pl.DataFrame) -> pl.DataFrame:
    """Past-only activity of the sender and receiver."""
    df = df.sort("ts", "txn_id")
    for key, prefix in (("from_account", "src_out"), ("to_account", "dst_in")):
        for period in ("1d", "7d"):
            df = df.join(_rolling(df, key, period, prefix), on=[key, "ts"], how="left")
    # rolling with closed="left" yields 0 rows -> len 0; null sums mean no history
    df = df.with_columns(pl.col(r"^(src_out|dst_in)_(cnt|sum)_.*$").fill_null(0))

    amt = pl.col("amount_paid").cast(pl.Float64)
    first_pair = pl.struct("from_account", "to_account").is_first_distinct()
    df = df.with_columns(first_pair.cast(pl.Int32).alias("_new_pair"))
    df = df.with_columns(
        # how many distinct receivers the sender had before this txn (fan-out so far)
        (pl.col("_new_pair").cum_sum().over("from_account") - pl.col("_new_pair"))
        .alias("src_distinct_dst_before"),
        # how many distinct senders the receiver had before (fan-in so far)
        (pl.col("_new_pair").cum_sum().over("to_account") - pl.col("_new_pair"))
        .alias("dst_distinct_src_before"),
        pl.col("_new_pair").alias("is_new_counterparty"),
        # minutes since the sender's previous transaction
        (pl.col("ts") - pl.col("ts").shift(1).over("from_account"))
        .dt.total_minutes().fill_null(-1).alias("src_mins_since_prev"),
        # amount relative to the sender's historical mean
        ((amt.cum_sum().over("from_account") - amt)
         / (pl.int_range(pl.len()).over("from_account")).cast(pl.Float64))
        .alias("_src_prev_mean"),
    ).drop("_new_pair")
    df = df.with_columns(
        (amt / pl.col("_src_prev_mean")).fill_nan(None).fill_null(-1).alias("amount_vs_src_mean")
    ).drop("_src_prev_mean")
    return df


def passthrough_feature(df: pl.DataFrame) -> pl.DataFrame:
    """Sender's incoming amount in the prior 1d (as a receiver) vs this outgoing amount."""
    incoming = _rolling(
        df.rename({"to_account": "acct"}).select("acct", "ts", "amount_paid"),
        "acct", "1d", "acct_in",
    ).rename({"acct": "from_account"})
    df = df.join(incoming.select("from_account", "ts", "acct_in_sum_1d"),
                 on=["from_account", "ts"], how="left")
    return df.with_columns(
        (pl.col("acct_in_sum_1d").fill_null(0)
         / pl.col("amount_paid").cast(pl.Float64).clip(lower_bound=0.01))
        .clip(upper_bound=1e4).alias("src_in_1d_vs_amount")
    ).drop("acct_in_sum_1d")
