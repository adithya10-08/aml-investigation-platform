"""Load the raw dataset into Postgres.

    python -m aml.data.load                # full dataset
    python -m aml.data.load --sample 200000  # quick dev load
"""

import argparse
import io

from aml.config import settings
from aml.data.patterns import parse_patterns
from aml.data.transactions import read_transactions
from aml.db.session import get_engine

TXN_COLS = (
    "txn_id, ts, from_account, to_account, amount_received, receiving_currency, "
    "amount_paid, payment_currency, payment_format, is_laundering"
)


def copy_csv(cursor, table: str, columns: str, buf: io.StringIO) -> None:
    buf.seek(0)
    with cursor.copy(f"COPY {table} ({columns}) FROM STDIN WITH (FORMAT csv)") as copy:
        while chunk := buf.read(1 << 20):
            copy.write(chunk)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None, help="load only the first N rows")
    args = parser.parse_args()

    print(f"Reading {settings.transactions_csv} ...")
    txns = read_transactions(settings.transactions_csv, n_rows=args.sample)
    print(f"{txns.height:,} transactions")

    patterns = parse_patterns(settings.patterns_txt)
    print(f"{len(patterns):,} laundering patterns")

    raw = get_engine().raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("TRUNCATE pattern_transactions, laundering_patterns, transactions CASCADE")

        for start in range(0, txns.height, 500_000):  # chunks keep memory bounded
            buf = io.StringIO()
            txns.slice(start, 500_000).write_csv(buf, include_header=False)
            copy_csv(cur, "transactions", TXN_COLS, buf)
            print(f"  copied {min(start + 500_000, txns.height):,} rows", flush=True)

        p_buf, pt_buf = io.StringIO(), io.StringIO()
        for p in patterns:
            desc = p.description.replace('"', "'")
            p_buf.write(f'{p.pattern_id},"{p.pattern_type}","{desc}"\n')
            for t in p.transactions:
                pt_buf.write(
                    f"{p.pattern_id},{t.ts:%Y-%m-%d %H:%M},{t.from_account},"
                    f"{t.to_account},{t.amount_paid}\n"
                )
        copy_csv(cur, "laundering_patterns", "pattern_id, pattern_type, description", p_buf)
        copy_csv(cur, "pattern_transactions",
                 "pattern_id, ts, from_account, to_account, amount_paid", pt_buf)
        raw.commit()
    finally:
        raw.close()
    from aml.data.fx import build_fx

    print(f"derived USD rates for {len(build_fx())} currencies")
    print("Done.")


if __name__ == "__main__":
    main()
