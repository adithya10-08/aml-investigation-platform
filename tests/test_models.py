import numpy as np
import polars as pl

from aml.models.evaluate import at_budget, best_f1_threshold, evaluate
from aml.models.split import assign, time_split


def test_time_split_is_ordered():
    ts = pl.Series(pl.datetime_range(pl.datetime(2022, 1, 1), pl.datetime(2022, 1, 10),
                                     "1h", eager=True))
    s = time_split(ts)
    assert s.train_end < s.val_end
    df = assign(pl.DataFrame({"ts": ts}), s)
    last_train = df.filter(pl.col("split") == "train")["ts"].max()
    first_test = df.filter(pl.col("split") == "test")["ts"].min()
    assert last_train < first_test


def test_metrics():
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.95])
    thr = best_f1_threshold(y, s)
    m = evaluate(y, s, thr, budget=0.34)
    assert 0 < m["pr_auc"] <= 1
    assert m["tp"] + m["fn"] == 2
    b = at_budget(y, s, 0.34)
    assert b["k"] == 2 and b["precision"] == 0.5
