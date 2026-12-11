"""Investigation assistant (Phases 5-6, written by you).

Planned modules:
  knowledge/  - typology guidance, model card, SYNTHETIC case notes (labelled)
  ingest.py   - chunk + embed docs into ChromaDB (sentence-transformers)
  tools.py    - exact SQL tools: get_transaction, get_account_activity,
                get_alert_reasons, get_patterns_for_account
  assistant.py- route question -> tools + retrieval -> prompt -> Ollama -> cited answer
  evaluate.py - retrieval hit-rate, citation correctness, refusal tests

Every piece of evidence carries a source tag: RECORD | PREDICTION | DOCUMENT | SYNTHETIC.
The assistant must never state that laundering is proven because a model flagged it.
"""
