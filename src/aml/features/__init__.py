"""Feature engineering (Phase 2, written by you).

Planned modules:
  tabular.py  - amount stats, currency/format encodings, time-of-day, per-account
                velocity (txn count/amount over rolling 1h/24h/7d windows)
  graph.py    - NetworkX features per account: in/out degree, unique counterparties,
                fan-in/fan-out ratios, cycle membership, burstiness

Rule: every feature for a transaction at time t may only use data from before t
(no future leakage). Write a test that proves it.
"""
