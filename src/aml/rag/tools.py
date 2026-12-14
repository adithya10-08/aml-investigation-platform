"""Exact evidence tools. Records are fetched with SQL, never guessed or embedded."""

import json

from sqlalchemy import text

from aml.db.session import get_engine
from aml.network import analyse, ego_edges
from aml.rag.evidence import Evidence


def _fmt_txn(r) -> str:
    return (f"Transaction {r['txn_id']} at {r['ts']:%Y-%m-%d %H:%M}: {r['from_account']} paid "
            f"{float(r['amount_paid']):,.2f} {r['payment_currency']} to {r['to_account']} "
            f"(received {float(r['amount_received']):,.2f} {r['receiving_currency']}) "
            f"via {r['payment_format']}.")


def get_transaction(txn_id: int) -> Evidence | None:
    with get_engine().connect() as c:
        r = c.execute(text("SELECT * FROM transactions WHERE txn_id = :i"),
                      {"i": txn_id}).mappings().first()
    if r is None:
        return None
    return Evidence("RECORD", f"txn:{txn_id}", f"Transaction {txn_id}", _fmt_txn(r))


def get_alert(alert_id: int) -> tuple[Evidence, dict] | None:
    with get_engine().connect() as c:
        r = c.execute(text("SELECT * FROM alerts WHERE alert_id = :i"),
                      {"i": alert_id}).mappings().first()
    if r is None:
        return None
    reasons = r["reasons"] if isinstance(r["reasons"], list) else json.loads(r["reasons"] or "[]")
    lines = [f"Alert {alert_id}: model {r['model_version']} gave transaction {r['txn_id']} a "
             f"risk score of {r['risk_score']:.3f} (0 to 1). This is a model prediction, not a "
             "finding. Top factors that raised the score (SHAP contributions):"]
    lines += [f"- {x['description']} = {x['value']} (contribution +{x['contribution']})"
              for x in reasons]
    return Evidence("PREDICTION", f"alert:{alert_id}", f"Alert {alert_id}",
                    "\n".join(lines)), dict(r)


def get_account_summary(account: str) -> Evidence | None:
    q = text("""
        SELECT
          count(*) FILTER (WHERE from_account = :a) AS n_out,
          count(*) FILTER (WHERE to_account = :a)   AS n_in,
          coalesce(sum(amount_paid) FILTER (WHERE from_account = :a), 0) AS amt_out,
          coalesce(sum(amount_received) FILTER (WHERE to_account = :a), 0) AS amt_in,
          count(DISTINCT to_account) FILTER (WHERE from_account = :a) AS n_dst,
          count(DISTINCT from_account) FILTER (WHERE to_account = :a) AS n_src,
          min(ts) AS first_ts, max(ts) AS last_ts,
          array_agg(DISTINCT payment_format) AS formats
        FROM transactions WHERE from_account = :a OR to_account = :a
    """)
    with get_engine().connect() as c:
        r = c.execute(q, {"a": account}).mappings().first()
    if not r or (r["n_out"] + r["n_in"]) == 0:
        return None
    body = (f"Account {account} (bank {account.split('_')[0]}): {r['n_out']} outgoing "
            f"transactions totalling {float(r['amt_out']):,.2f} to {r['n_dst']} distinct "
            f"accounts; {r['n_in']} incoming totalling {float(r['amt_in']):,.2f} from "
            f"{r['n_src']} distinct accounts; active {r['first_ts']:%Y-%m-%d %H:%M} to "
            f"{r['last_ts']:%Y-%m-%d %H:%M}; payment formats: {', '.join(r['formats'])}. "
            "Amounts are summed in their original currencies.")
    return Evidence("RECORD", f"account:{account}", f"Account {account} activity", body)


def get_account_transactions(account: str, limit: int = 15) -> list[Evidence]:
    q = text("""SELECT * FROM transactions WHERE from_account = :a OR to_account = :a
                ORDER BY ts DESC LIMIT :n""")
    with get_engine().connect() as c:
        rows = c.execute(q, {"a": account, "n": limit}).mappings().all()
    return [Evidence("RECORD", f"txn:{r['txn_id']}", f"Transaction {r['txn_id']}", _fmt_txn(r))
            for r in rows]


def get_account_risk(account: str) -> Evidence | None:
    q = text("""
        SELECT count(*) AS n_scored, max(s.risk_score) AS max_score,
               count(a.alert_id) AS n_alerts, array_agg(a.alert_id) FILTER
               (WHERE a.alert_id IS NOT NULL) AS alert_ids
        FROM transactions t JOIN txn_scores s USING (txn_id)
        LEFT JOIN alerts a USING (txn_id)
        WHERE t.from_account = :a OR t.to_account = :a
    """)
    with get_engine().connect() as c:
        r = c.execute(q, {"a": account}).mappings().first()
    if not r or not r["n_scored"]:
        return None
    ids = ", ".join(map(str, (r["alert_ids"] or [])[:10])) or "none"
    body = (f"Model view of account {account}: {r['n_scored']} of its transactions were scored "
            f"(post-training period); highest risk score {r['max_score']:.3f}; "
            f"{r['n_alerts']} alerts (alert ids: {ids}). Scores are predictions, not findings.")
    return Evidence("PREDICTION", f"risk:{account}", f"Risk summary for {account}", body)


def get_network_analysis(account: str) -> tuple[Evidence, list[dict]]:
    edges = ego_edges(account, hops=2)
    a = analyse(account, edges)
    cyc = "; ".join(" -> ".join(c) for c in a["cycles"]) or "none found (up to 6 hops)"
    body = (f"Network around {account} (2 hops, {len(edges)} aggregated links): pays "
            f"{a['out_degree']} accounts, receives from {a['in_degree']} accounts; "
            f"outgoing {a.get('outgoing_amount', 0):,.2f} vs incoming "
            f"{a.get('incoming_amount', 0):,.2f} (pass-through ratio "
            f"{a['pass_through_ratio']}); payment cycles through this account: {cyc}.")
    return Evidence("ANALYSIS", f"network:{account}", f"Network analysis {account}", body), edges
