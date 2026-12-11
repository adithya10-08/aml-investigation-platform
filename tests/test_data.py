from datetime import datetime
from pathlib import Path

from aml.data.patterns import parse_patterns
from aml.data.transactions import read_transactions

FIX = Path(__file__).parent / "fixtures"


def test_read_transactions_builds_global_account_ids():
    df = read_transactions(FIX / "sample_trans.csv")
    assert df.height == 3
    assert df["from_account"][0] == "010_8000EBD30"
    # leading zeros in bank codes must survive (read as strings, not ints)
    assert df["from_account"][2] == "021174_800737690"
    assert df["is_laundering"].to_list() == [False, False, True]
    assert df["ts"][2] == datetime(2022, 9, 1, 0, 6)


def test_parse_patterns():
    patterns = parse_patterns(FIX / "sample_patterns.txt")
    assert [p.pattern_type for p in patterns] == ["FAN-OUT", "CYCLE"]
    assert patterns[0].description == "Max 16-degree Fan-Out"
    assert len(patterns[1].transactions) == 3
    cyc = patterns[1].transactions
    assert cyc[0].from_account == cyc[-1].to_account == "001_A1"
