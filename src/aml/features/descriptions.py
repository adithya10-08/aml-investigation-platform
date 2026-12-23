"""Plain-English meaning of each feature, used in alert reasons and by the assistant."""

import re

_EXACT = {
    "log_amount": "transaction amount (log scale)",
    "hour": "hour of day",
    "weekday": "day of week",
    "is_round_100": "amount is a round multiple of 100",
    "currency_mismatch": "paid and received currencies differ",
    "cross_bank": "sender and receiver are at different banks",
    "self_transfer": "sender and receiver are the same account",
    "src_distinct_dst_before": "number of distinct accounts the sender had paid before",
    "dst_distinct_src_before": "number of distinct accounts that had paid the receiver before",
    "is_new_counterparty": "first transaction between these two accounts",
    "src_mins_since_prev": "minutes since the sender's previous transaction",
    "amount_vs_src_mean": "amount relative to the sender's past average",
    "src_in_1d_vs_amount": "money received by the sender in the prior day, relative to this amount",
}
_GRAPH = {
    "scc_size": "size of the circular-flow group the account belongs to",
    "wcc_size": "size of the connected network the account belongs to",
    "pagerank": "centrality of the account in the transaction network",
    "out_degree": "number of distinct accounts it sent money to",
    "in_degree": "number of distinct accounts it received money from",
    "in_cycle": "account is part of a cycle of payments",
    "flow_through": "share of received money that was sent on",
    "fan_ratio": "ratio of outgoing to incoming counterparties",
}


def describe(feature: str) -> str:
    if feature in _EXACT:
        return _EXACT[feature]
    if feature.startswith("fmt_"):
        return f"payment format is {feature[4:].replace('_', ' ')}"
    if m := re.match(r"(src|dst)_g_(.+)$", feature):
        who = "sender" if m.group(1) == "src" else "receiver"
        return f"{who}: {_GRAPH.get(m.group(2), m.group(2))} (network over the previous 7 days)"
    if m := re.match(r"(src_out|dst_in)_(cnt|sum)_(\w+)$", feature):
        who = "sender's outgoing" if m.group(1) == "src_out" else "receiver's incoming"
        what = "transaction count" if m.group(2) == "cnt" else "total amount"
        return f"{who} {what} in the previous {m.group(3)}"
    return feature
