"""Derive USD exchange rates from the dataset's own cross-currency transactions.

Each transaction records amount_paid in one currency and amount_received in another, so
the median of amount_paid / amount_received over USD-paid transactions gives the USD value
of one unit of the receiving currency (and the reverse direction fills gaps).

    python -m aml.data.fx
"""

from sqlalchemy import text

from aml.db.session import get_engine

SQL = """
CREATE TABLE IF NOT EXISTS fx_rates (currency TEXT PRIMARY KEY, usd_per_unit DOUBLE PRECISION);
TRUNCATE fx_rates;
INSERT INTO fx_rates (currency, usd_per_unit)
SELECT currency, avg(rate) FROM (
    SELECT receiving_currency AS currency,
           percentile_cont(0.5) WITHIN GROUP (ORDER BY amount_paid / amount_received) AS rate
    FROM transactions
    WHERE payment_currency = 'US Dollar' AND receiving_currency <> 'US Dollar'
      AND amount_received > 0 AND amount_paid > 0
    GROUP BY receiving_currency
    UNION ALL
    SELECT payment_currency,
           percentile_cont(0.5) WITHIN GROUP (ORDER BY amount_received / amount_paid)
    FROM transactions
    WHERE receiving_currency = 'US Dollar' AND payment_currency <> 'US Dollar'
      AND amount_received > 0 AND amount_paid > 0
    GROUP BY payment_currency
    UNION ALL
    SELECT 'US Dollar', 1.0
) r GROUP BY currency;
"""


def build_fx() -> list[tuple]:
    with get_engine().begin() as c:
        for stmt in SQL.split(";"):
            if stmt.strip():
                c.execute(text(stmt))
        return c.execute(text("SELECT currency, usd_per_unit FROM fx_rates ORDER BY 1")).all()


def main() -> None:
    for cur, rate in build_fx():
        print(f"{cur:20s} 1 unit = {rate:,.6f} USD")


if __name__ == "__main__":
    main()
