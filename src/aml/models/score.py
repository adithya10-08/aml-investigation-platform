"""Score the post-training period and write alerts with SHAP reasons to Postgres.

    python -m aml.models.score --max-alerts 5000
"""

import argparse
import io
import json
from pathlib import Path

import joblib
import numpy as np
import polars as pl

from aml.db.session import get_engine
from aml.models.explain import make_explainer, reason_codes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=Path("data/processed/features.parquet"))
    ap.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    ap.add_argument("--max-alerts", type=int, default=5000)
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model, cols, thr, version = (bundle["model"], bundle["features"], bundle["threshold"],
                                 bundle["version"])
    df = pl.read_parquet(args.features).filter(pl.col("split") != "train")
    X = df.select(cols).to_numpy().astype(np.float32)
    scores = model.predict_proba(X)[:, 1]
    df = df.with_columns(pl.Series("risk_score", scores))

    alerts = (df.with_row_index("_row").filter(pl.col("risk_score") >= thr)
              .sort("risk_score", descending=True).head(args.max_alerts))
    print(f"scored {df.height:,} transactions; {alerts.height:,} alerts (threshold {thr:.4f})")
    reasons = reason_codes(make_explainer(model), X[alerts["_row"].to_numpy()], cols)

    raw = get_engine().raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("TRUNCATE txn_scores")
        buf = io.StringIO()
        df.select("txn_id", "risk_score").write_csv(buf, include_header=False)
        buf.seek(0)
        with cur.copy("COPY txn_scores (txn_id, risk_score) FROM STDIN WITH (FORMAT csv)") as c:
            c.write(buf.read())
        cur.execute("DELETE FROM alerts")
        cur.executemany(
            "INSERT INTO alerts (txn_id, model_version, risk_score, reasons) "
            "VALUES (%s, %s, %s, %s)",
            [(int(t), version, float(s), json.dumps(r)) for t, s, r in
             zip(alerts["txn_id"], alerts["risk_score"], reasons, strict=True)],
        )
        raw.commit()
    finally:
        raw.close()
    print("alerts written.")


if __name__ == "__main__":
    main()
