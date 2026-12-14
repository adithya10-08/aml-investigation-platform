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


# Transactions with USD-equivalent amounts (rates from fx_rates; 1.0 if a rate is missing).
USD_TXNS = """
    SELECT t.*, t.from_account = t.to_account AS self,
           t.amount_paid * coalesce(fp.usd_per_unit, 1) AS usd_paid,
           t.amount_received * coalesce(fr.usd_per_unit, 1) AS usd_received
    FROM transactions t
    LEFT JOIN fx_rates fp ON fp.currency = t.payment_currency
    LEFT JOIN fx_rates fr ON fr.currency = t.receiving_currency
"""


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
          count(*) FILTER (WHERE from_account = :a AND NOT self) AS n_out,
          count(*) FILTER (WHERE to_account = :a AND NOT self)   AS n_in,
          count(*) FILTER (WHERE self) AS n_self,
          coalesce(sum(usd_paid) FILTER (WHERE from_account = :a AND NOT self), 0) AS amt_out,
          coalesce(sum(usd_received) FILTER (WHERE to_account = :a AND NOT self), 0) AS amt_in,
          count(DISTINCT to_account) FILTER (WHERE from_account = :a AND NOT self) AS n_dst,
          count(DISTINCT from_account) FILTER (WHERE to_account = :a AND NOT self) AS n_src,
          min(ts) AS first_ts, max(ts) AS last_ts,
          array_agg(DISTINCT payment_format) AS formats,
          array_agg(DISTINCT payment_currency) AS currencies
        FROM (""" + USD_TXNS + """) t
        WHERE from_account = :a OR to_account = :a
    """)
    with get_engine().connect() as c:
        r = c.execute(q, {"a": account}).mappings().first()
    if not r or (r["n_out"] + r["n_in"]) == 0:
        return None
    body = (f"Account {account} (bank {account.split('_')[0]}): {r['n_out']} outgoing "
            f"transactions to {r['n_dst']} distinct accounts totalling about "
            f"{float(r['amt_out']):,.2f} USD-equivalent; {r['n_in']} incoming from "
            f"{r['n_src']} distinct accounts totalling about {float(r['amt_in']):,.2f} "
            f"USD-equivalent; {r['n_self']} transfers to itself (excluded from totals); active "
            f"{r['first_ts']:%Y-%m-%d %H:%M} to {r['last_ts']:%Y-%m-%d %H:%M}; payment formats: "
            f"{', '.join(r['formats'])}; currencies: {', '.join(r['currencies'])}. "
            "USD-equivalents use exchange rates derived from the dataset.")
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


def red_flags(a: dict, edges: list[dict], account: str) -> list[str]:
    """Deterministic typology checks, so the LLM doesn't have to guess what is unusual."""
    flags = []
    if a["out_degree"] >= 10:
        flags.append(f"fan-out: paid {a['out_degree']} distinct accounts")
    if a["in_degree"] >= 10:
        flags.append(f"fan-in: received from {a['in_degree']} distinct accounts")
    if a["out_degree"] >= 5 and a["in_degree"] >= 5:
        flags.append("hub: many senders and many receivers (gather-scatter shape)")
    ratio = a["pass_through_ratio"]
    if ratio is not None and 0.8 <= ratio <= 1.25 and a.get("incoming_amount", 0) > 0:
        flags.append(f"pass-through: sends on about as much as it receives (ratio {ratio})")
    if a["cycles"]:
        flags.append(f"{len(a['cycles'])} payment cycle(s) return funds to this account")
    risky = {e["dst"] if e["src"] == account else e["src"] for e in edges
             if account in (e["src"], e["dst"]) and (e["max_risk"] or 0) >= 0.5}
    if risky:
        flags.append(f"{len(risky)} direct counterparties linked by a transaction scored >= 0.5")
    return flags


def get_network_analysis(account: str) -> tuple[Evidence, list[dict]]:
    edges = ego_edges(account, hops=2)
    a = analyse(account, edges)
    flags = red_flags(a, edges, account)
    cyc = "; ".join(" -> ".join(c) for c in a["cycles"]) or "none found (up to 6 hops)"
    body = (f"Network around {account} (2 hops, {len(edges)} aggregated links, self-transfers "
            f"excluded): pays {a['out_degree']} accounts, receives from {a['in_degree']} "
            f"accounts; outgoing about {a.get('outgoing_amount', 0):,.2f} USD-equivalent vs "
            f"incoming about {a.get('incoming_amount', 0):,.2f} USD-equivalent (out/in ratio "
            f"{a['pass_through_ratio']}; near 1 means money passes through, far above 1 means "
            f"it sends much more than it receives); payment cycles through this account: {cyc}. "
            f"Rule-based red flags: {'; '.join(flags) if flags else 'none triggered'}.")
    return Evidence("ANALYSIS", f"network:{account}", f"Network analysis {account}", body), edges
