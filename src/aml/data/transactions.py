"""Read the IBM AML transactions CSV into a clean Polars DataFrame.

The raw CSV header is:
    Timestamp, From Bank, Account, To Bank, Account, Amount Received,
    Receiving Currency, Amount Paid, Payment Currency, Payment Format, Is Laundering

Note the duplicated "Account" column, and that account ids are only unique
*within a bank*, so we build a global id "<bank>_<account>".
"""

from pathlib import Path

import polars as pl

RAW_COLUMNS = [
    "timestamp", "from_bank", "from_acct", "to_bank", "to_acct",
    "amount_received", "receiving_currency", "amount_paid",
    "payment_currency", "payment_format", "is_laundering",
]


def account_key(bank: pl.Expr, acct: pl.Expr) -> pl.Expr:
    return pl.concat_str([bank.cast(pl.Utf8), acct.cast(pl.Utf8)], separator="_")


def read_transactions(path: Path, n_rows: int | None = None) -> pl.DataFrame:
    df = pl.read_csv(
        path,
        has_header=True,
        new_columns=RAW_COLUMNS,
        n_rows=n_rows,
        schema_overrides={"from_bank": pl.Utf8, "to_bank": pl.Utf8,
                          "from_acct": pl.Utf8, "to_acct": pl.Utf8},
    )
    return (
        df.with_row_index("txn_id")
        .with_columns(
            pl.col("txn_id").cast(pl.Int64),
            pl.col("timestamp").str.strptime(pl.Datetime, "%Y/%m/%d %H:%M").alias("ts"),
            account_key(pl.col("from_bank"), pl.col("from_acct")).alias("from_account"),
            account_key(pl.col("to_bank"), pl.col("to_acct")).alias("to_account"),
            pl.col("is_laundering").cast(pl.Boolean),
        )
        .select(
            "txn_id", "ts", "from_account", "to_account", "amount_received",
            "receiving_currency", "amount_paid", "payment_currency",
            "payment_format", "is_laundering",
        )
    )
