"""FastAPI backend.  Run:  uvicorn api.main:app --reload"""

from fastapi import FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from aml.db.session import get_engine

app = FastAPI(title="AML Investigation Platform", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/health/db")
def health_db() -> dict:
    try:
        with get_engine().connect() as conn:
            n = conn.execute(text("SELECT count(*) FROM transactions")).scalar_one()
    except SQLAlchemyError as exc:
        detail = f"database unavailable: {exc.__class__.__name__}"
        raise HTTPException(status_code=503, detail=detail) from exc
    return {"status": "ok", "transactions": n}


@app.get("/accounts/{account_id}/transactions")
def account_transactions(account_id: str, limit: int = 50) -> list[dict]:
    """Most recent transactions sent or received by an account (dataset RECORDS)."""
    limit = max(1, min(limit, 500))
    q = text(
        """
        SELECT txn_id, ts, from_account, to_account, amount_paid, payment_currency,
               payment_format
        FROM transactions
        WHERE from_account = :a OR to_account = :a
        ORDER BY ts DESC LIMIT :n
        """
    )
    with get_engine().connect() as conn:
        rows = conn.execute(q, {"a": account_id, "n": limit}).mappings().all()
    if not rows:
        raise HTTPException(status_code=404, detail="account not found")
    return [dict(r) for r in rows]

# Later phases add: /alerts, /alerts/{id}, /graph/{account}, /cases, /assistant, /report
