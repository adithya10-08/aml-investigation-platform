"""Local transaction-network analysis around one account (NetworkX, small subgraphs)."""

from datetime import datetime, timedelta

import networkx as nx
from sqlalchemy import text

from aml.db.session import get_engine


def ego_edges(account: str, hops: int = 2, max_edges: int = 400,
              around: datetime | None = None, days: int = 7) -> list[dict]:
    """Aggregated edges within `hops` of an account, optionally within +-days of a time."""
    time_filter = ""
    params: dict = {"n": max_edges}
    if around is not None:
        time_filter = "AND t.ts BETWEEN :t0 AND :t1"
        params |= {"t0": around - timedelta(days=days), "t1": around + timedelta(days=days)}
    frontier, seen, edges = {account}, {account}, {}
    with get_engine().connect() as conn:
        for _ in range(hops):
            if not frontier:
                break
            q = text(f"""
                SELECT t.from_account AS src, t.to_account AS dst, count(*) AS n,
                       sum(t.amount_paid * coalesce(fx.usd_per_unit, 1)) AS amount,
                       min(t.ts) AS first_ts, max(t.ts) AS last_ts,
                       max(s.risk_score) AS max_risk
                FROM transactions t LEFT JOIN txn_scores s USING (txn_id)
                LEFT JOIN fx_rates fx ON fx.currency = t.payment_currency
                WHERE (t.from_account = ANY(:f) OR t.to_account = ANY(:f))
                  AND t.from_account <> t.to_account {time_filter}
                GROUP BY 1, 2 ORDER BY 4 DESC LIMIT :n
            """)
            rows = conn.execute(q, params | {"f": list(frontier)}).mappings().all()
            nxt = set()
            for r in rows:
                edges[(r["src"], r["dst"])] = dict(r)
                nxt |= {r["src"], r["dst"]}
            frontier = nxt - seen
            seen |= nxt
            if len(edges) >= max_edges:
                break
    return [
        {**e, "amount": float(e["amount"]),
         "max_risk": None if e["max_risk"] is None else float(e["max_risk"])}
        for e in list(edges.values())[:max_edges]
    ]


def analyse(account: str, edges: list[dict], max_cycle_len: int = 6) -> dict:
    """Deterministic structure checks around the account."""
    g = nx.DiGraph()
    for e in edges:
        g.add_edge(e["src"], e["dst"], amount=e["amount"], n=e["n"])
    if account not in g:
        return {"out_degree": 0, "in_degree": 0, "cycles": [], "pass_through_ratio": None}
    out_amt = sum(d["amount"] for _, _, d in g.out_edges(account, data=True))
    in_amt = sum(d["amount"] for _, _, d in g.in_edges(account, data=True))
    cycles = []
    for c in nx.simple_cycles(g, length_bound=max_cycle_len):
        if account in c:
            i = c.index(account)
            cycles.append(c[i:] + c[:i] + [account])
        if len(cycles) >= 5:
            break
    return {
        "out_degree": g.out_degree(account),
        "in_degree": g.in_degree(account),
        "outgoing_amount": round(out_amt, 2),
        "incoming_amount": round(in_amt, 2),
        "pass_through_ratio": round(out_amt / in_amt, 3) if in_amt else None,
        "cycles": cycles,
    }
