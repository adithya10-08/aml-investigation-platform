from datetime import datetime

import polars as pl

from aml.features.build import build_features, feature_columns
from aml.features.descriptions import describe
from aml.features.graph import account_graph_features


def _txns(rows):
    return pl.DataFrame(
        rows,
        schema=["txn_id", "ts", "from_account", "to_account", "amount_paid"],
        orient="row",
    ).with_columns(
        pl.col("amount_paid").cast(pl.Float64),
        pl.col("amount_paid").alias("amount_received"),
        pl.lit("US Dollar").alias("payment_currency"),
        pl.lit("US Dollar").alias("receiving_currency"),
        pl.lit("ACH").alias("payment_format"),
        pl.lit(False).alias("is_laundering"),
    )


T = datetime(2022, 9, 1)


def test_velocity_uses_only_the_past():
    df = _txns([
        (0, T.replace(hour=1), "1_A", "1_B", 100),
        (1, T.replace(hour=2), "1_A", "1_C", 200),
        (2, T.replace(hour=3), "1_A", "1_D", 300),
    ])
    f = build_features(df).sort("txn_id")
    # first txn has no history; third sees exactly the two earlier ones
    assert f["src_out_cnt_1d"].to_list() == [0, 1, 2]
    assert f["src_out_sum_1d"].to_list() == [0, 100, 300]
    assert f["src_distinct_dst_before"].to_list() == [0, 1, 2]


def test_future_rows_do_not_change_past_features():
    base = [(0, T.replace(hour=1), "1_A", "1_B", 100), (1, T.replace(hour=2), "1_A", "1_C", 50)]
    f1 = build_features(_txns(base)).sort("txn_id")
    future = base + [(2, T.replace(hour=5), "1_A", "1_Z", 9999)]
    f2 = build_features(_txns(future)).sort("txn_id").head(2)
    cols = feature_columns(f1)  # includes graph features: they must not see the future either
    assert f1.select(cols).equals(f2.select(cols))


def test_graph_features_detect_cycle_and_degree():
    df = _txns([
        (0, T, "1_A", "1_B", 10), (1, T, "1_B", "1_C", 10), (2, T, "1_C", "1_A", 10),
        (3, T, "1_A", "1_D", 10),
    ])
    g = {r["account"]: r for r in account_graph_features(df).iter_rows(named=True)}
    assert g["1_A"]["g_in_cycle"] == 1 and g["1_D"]["g_in_cycle"] == 0
    assert g["1_A"]["g_out_degree"] == 2
    assert g["1_A"]["g_scc_size"] == 3


def test_descriptions_cover_all_features():
    df = _txns([(0, T, "1_A", "1_B", 10)])
    for c in feature_columns(build_features(df)):
        assert describe(c) != c, f"missing description for {c}"


def test_graph_snapshot_uses_only_earlier_days():
    day1, day2 = T, T.replace(day=2)
    df = _txns([
        (0, day1, "1_A", "1_B", 10), (1, day1, "1_B", "1_C", 10), (2, day1, "1_C", "1_A", 10),
        (3, day2, "1_A", "1_D", 10),
    ])
    f = build_features(df).sort("txn_id")
    # day-1 rows have no earlier history; the day-2 row sees the day-1 cycle through A
    assert f["src_g_in_cycle"].to_list() == [0, 0, 0, 1]
    assert f["src_g_scc_size"][3] == 3
