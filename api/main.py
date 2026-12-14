"""FastAPI backend.  Run:  uvicorn api.main:app --reload   (docs at /docs)"""

import json
from decimal import Decimal
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from aml.config import settings
from aml.db.session import get_engine
from aml.network import analyse, ego_edges
from aml.rag import tools

app = FastAPI(title="AML Investigation Platform", version="1.0.0")

CaseStatus = Literal["open", "under_review", "escalated", "closed_no_action", "closed_reported"]
ACCOUNT_PATTERN = r"^\d{1,6}_[0-9A-Za-z]{1,12}$"


def _rows(sql: str, **params) -> list[dict]:
    """Run a query; NUMERIC columns come back as Decimal, so convert them to float."""
    with get_engine().connect() as c:
        rows = c.execute(text(sql), params).mappings().all()
    return [{k: float(v) if isinstance(v, Decimal) else v for k, v in r.items()} for r in rows]


# ---------------------------------------------------------------- health / stats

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


@app.get("/stats")
def stats() -> dict:
    s = _rows("""
        SELECT (SELECT count(*) FROM transactions) AS transactions,
               (SELECT count(*) FROM alerts) AS alerts,
               (SELECT count(*) FROM cases) AS cases,
               (SELECT count(*) FROM cases WHERE status IN ('open','under_review','escalated'))
                 AS open_cases,
               (SELECT min(ts) FROM transactions) AS first_ts,
               (SELECT max(ts) FROM transactions) AS last_ts
    """)[0]
    metrics_path = settings.artifacts_dir / "metrics.json"
    s["model"] = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
    s["alerts_by_format"] = _rows("""
        SELECT t.payment_format, count(*) AS n FROM alerts a JOIN transactions t USING (txn_id)
        GROUP BY 1 ORDER BY 2 DESC""")
    s["alerts_by_day"] = _rows("""
        SELECT date_trunc('day', t.ts) AS day, count(*) AS n
        FROM alerts a JOIN transactions t USING (txn_id) GROUP BY 1 ORDER BY 1""")
    return s


# ---------------------------------------------------------------- alerts

ALERT_SELECT = """
    SELECT a.alert_id, a.txn_id, a.risk_score, a.model_version, a.reasons, a.created_at,
           t.ts, t.from_account, t.to_account, t.amount_paid, t.payment_currency,
           t.payment_format,
           (SELECT array_agg(ca.case_id) FROM case_alerts ca WHERE ca.alert_id = a.alert_id)
             AS case_ids
    FROM alerts a JOIN transactions t USING (txn_id)
"""


@app.get("/alerts")
def list_alerts(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
                min_score: float = Query(0.0, ge=0, le=1),
                account: str | None = None, unassigned: bool = False) -> list[dict]:
    where = ["a.risk_score >= :m"]
    if account:
        where.append("(t.from_account = :acct OR t.to_account = :acct)")
    if unassigned:
        where.append("NOT EXISTS (SELECT 1 FROM case_alerts ca WHERE ca.alert_id = a.alert_id)")
    return _rows(ALERT_SELECT + " WHERE " + " AND ".join(where) +
                 " ORDER BY a.risk_score DESC LIMIT :l OFFSET :o",
                 m=min_score, acct=account, l=limit, o=offset)


@app.get("/alerts/{alert_id}")
def get_alert(alert_id: int) -> dict:
    rows = _rows(ALERT_SELECT + " WHERE a.alert_id = :i", i=alert_id)
    if not rows:
        raise HTTPException(404, "alert not found")
    return rows[0]


# ---------------------------------------------------------------- accounts

@app.get("/accounts/{account_id}")
def account(account_id: str) -> dict:
    summary = tools.get_account_summary(account_id)
    if summary is None:
        raise HTTPException(404, "account not found")
    risk = tools.get_account_risk(account_id)
    agg = _rows("""
        SELECT max(s.risk_score) AS max_risk, avg(s.risk_score) AS mean_risk,
               count(s.txn_id) AS n_scored
        FROM transactions t JOIN txn_scores s USING (txn_id)
        WHERE t.from_account = :a OR t.to_account = :a""", a=account_id)[0]
    return {"account_id": account_id, "summary": summary.content,
            "risk_summary": risk.content if risk else None, **agg}


@app.get("/accounts/{account_id}/transactions")
def account_transactions(account_id: str, limit: int = Query(50, ge=1, le=500)) -> list[dict]:
    rows = _rows("""
        SELECT t.txn_id, t.ts, t.from_account, t.to_account, t.amount_paid,
               t.payment_currency, t.payment_format, s.risk_score
        FROM transactions t LEFT JOIN txn_scores s USING (txn_id)
        WHERE t.from_account = :a OR t.to_account = :a
        ORDER BY t.ts DESC LIMIT :n""", a=account_id, n=limit)
    if not rows:
        raise HTTPException(404, "account not found")
    return rows


@app.get("/accounts/{account_id}/network")
def account_network(account_id: str, hops: int = Query(2, ge=1, le=3),
                    max_edges: int = Query(200, ge=10, le=1000)) -> dict:
    edges = ego_edges(account_id, hops=hops, max_edges=max_edges)
    if not edges:
        raise HTTPException(404, "account not found or has no counterparties")
    return {"account_id": account_id, "edges": edges, "analysis": analyse(account_id, edges)}


@app.get("/accounts/{account_id}/ground-truth")
def account_ground_truth(account_id: str) -> dict:
    """Dataset labels, for EVALUATION/demo only. Never shown to the assistant."""
    pats = _rows("""
        SELECT DISTINCT p.pattern_id, p.pattern_type, p.description
        FROM pattern_transactions pt JOIN laundering_patterns p USING (pattern_id)
        WHERE pt.from_account = :a OR pt.to_account = :a""", a=account_id)
    n = _rows("""SELECT count(*) FILTER (WHERE is_laundering) AS laundering, count(*) AS total
                 FROM transactions WHERE from_account = :a OR to_account = :a""",
              a=account_id)[0]
    return {"account_id": account_id, "labelled_laundering_txns": n["laundering"],
            "total_txns": n["total"], "patterns": pats,
            "note": "Ground-truth labels from the synthetic dataset, for evaluation only."}


# ---------------------------------------------------------------- cases

class CaseCreate(BaseModel):
    title: str = Field(min_length=3, max_length=200)
    account_id: str | None = Field(default=None, pattern=ACCOUNT_PATTERN)
    alert_ids: list[int] = []
    notes: str | None = Field(default=None, max_length=10_000)


class CaseUpdate(BaseModel):
    status: CaseStatus | None = None
    notes: str | None = Field(default=None, max_length=10_000)


class AlertLink(BaseModel):
    alert_ids: list[int] = Field(min_length=1)


def _link_alerts(conn, case_id: int, alert_ids: list[int]) -> None:
    if not alert_ids:
        return
    found = {r[0] for r in conn.execute(
        text("SELECT alert_id FROM alerts WHERE alert_id = ANY(:ids)"), {"ids": alert_ids})}
    if missing := set(alert_ids) - found:
        raise HTTPException(422, f"unknown alert ids: {sorted(missing)}")
    conn.execute(text("""INSERT INTO case_alerts (case_id, alert_id) VALUES (:c, :a)
                         ON CONFLICT DO NOTHING"""),
                 [{"c": case_id, "a": a} for a in alert_ids])


@app.post("/cases", status_code=201)
def create_case(body: CaseCreate) -> dict:
    with get_engine().begin() as conn:
        case_id = conn.execute(text("""
            INSERT INTO cases (title, account_id, notes) VALUES (:t, :a, :n)
            RETURNING case_id"""), {"t": body.title, "a": body.account_id,
                                    "n": body.notes}).scalar_one()
        _link_alerts(conn, case_id, body.alert_ids)
    return get_case(case_id)


@app.get("/cases")
def list_cases(status: CaseStatus | None = None) -> list[dict]:
    return _rows("""
        SELECT c.*, count(ca.alert_id) AS n_alerts FROM cases c
        LEFT JOIN case_alerts ca USING (case_id)
        WHERE (CAST(:s AS TEXT) IS NULL OR c.status = :s)
        GROUP BY c.case_id ORDER BY c.updated_at DESC""", s=status)


@app.get("/cases/{case_id}")
def get_case(case_id: int) -> dict:
    rows = _rows("SELECT * FROM cases WHERE case_id = :i", i=case_id)
    if not rows:
        raise HTTPException(404, "case not found")
    case = rows[0]
    case["alerts"] = _rows(ALERT_SELECT + """ JOIN case_alerts ca ON ca.alert_id = a.alert_id
                           WHERE ca.case_id = :i ORDER BY a.risk_score DESC""", i=case_id)
    return case


@app.patch("/cases/{case_id}")
def update_case(case_id: int, body: CaseUpdate) -> dict:
    with get_engine().begin() as conn:
        n = conn.execute(text("""
            UPDATE cases SET status = coalesce(:s, status), notes = coalesce(:n, notes),
                   updated_at = now() WHERE case_id = :i"""),
                         {"s": body.status, "n": body.notes, "i": case_id}).rowcount
    if not n:
        raise HTTPException(404, "case not found")
    return get_case(case_id)


@app.post("/cases/{case_id}/alerts")
def add_case_alerts(case_id: int, body: AlertLink) -> dict:
    get_case(case_id)
    with get_engine().begin() as conn:
        _link_alerts(conn, case_id, body.alert_ids)
        conn.execute(text("UPDATE cases SET updated_at = now() WHERE case_id = :i"),
                     {"i": case_id})
    return get_case(case_id)


@app.get("/cases/{case_id}/report", response_class=PlainTextResponse)
def case_report(case_id: int, ai_summary: bool = True) -> str:
    from aml.rag.report import case_report as build

    try:
        return build(case_id, include_ai_summary=ai_summary)
    except KeyError as exc:
        raise HTTPException(404, "case not found") from exc


# ---------------------------------------------------------------- assistant

class Question(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    account_id: str | None = Field(default=None, pattern=ACCOUNT_PATTERN)
    alert_id: int | None = None
    txn_id: int | None = None


@app.post("/assistant")
def assistant(q: Question) -> dict:
    from aml.rag.assistant import answer_question

    return answer_question(q.question, account=q.account_id, alert_id=q.alert_id,
                           txn_id=q.txn_id).to_dict()
