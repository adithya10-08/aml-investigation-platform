"""Build the feature table and time split.

    python -m aml.features.run       # -> data/processed/features.parquet
"""

import json
import time
from pathlib import Path

from aml.config import settings
from aml.data.transactions import read_transactions
from aml.features.build import build_features
from aml.models.split import assign, time_split

OUT = Path("data/processed")


def main() -> None:
    t = time.time()
    txns = read_transactions(settings.transactions_csv)
    print(f"read {txns.height:,} transactions in {time.time() - t:.0f}s")
    split = time_split(txns["ts"])
    print(f"train < {split.train_end} <= val < {split.val_end} <= test")
    feats = assign(build_features(txns, graph_cutoff=split.train_end), split)
    OUT.mkdir(parents=True, exist_ok=True)
    feats.write_parquet(OUT / "features.parquet")
    (OUT / "split.json").write_text(json.dumps(
        {"train_end": str(split.train_end), "val_end": str(split.val_end)}))
    print(f"wrote {feats.height:,} rows x {feats.width} cols in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
