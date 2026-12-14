from aml.rag.assistant import check_answer
from aml.rag.embed import HashEmbedder
from aml.rag.evidence import Evidence
from aml.rag.ingest import chunk_markdown, load_markdown_docs

EV = [
    Evidence("RECORD", "txn:1", "Transaction 1", "001_A paid 2,848.96 Euro to 002_B", id="E1"),
    Evidence("PREDICTION", "alert:3", "Alert 3", "risk score of 0.973", id="E2"),
]


def test_check_answer_accepts_grounded_answer():
    cited, warnings = check_answer(
        "Account 001_A paid 2,848.96 Euro [E1]. The model scored it 0.973 [E2], which "
        "warrants review.", EV)
    assert cited == ["E1", "E2"] and warnings == []


def test_check_answer_flags_problems():
    _, w = check_answer("It moved 55,000 dollars [E7]. This is proven money laundering.", EV)
    text = " ".join(w)
    assert "does not exist" in text
    assert "Numbers not found" in text
    assert "overstates certainty" in text
    _, w = check_answer("Looks suspicious.", EV)
    assert any("no citations" in x for x in w)


def test_citation_normalisation_and_negation():
    from aml.rag.assistant import normalize_citations, overclaims

    assert normalize_citations("see (E3) and E4-E6, also (E7, E8)") == \
        "see [E3] and [E4][E5][E6], also [E7][E8]"
    assert not overclaims("It is not possible to say whether the account is guilty.")
    assert not overclaims("A score is not proven wrongdoing.")
    assert overclaims("The account is guilty of laundering.")


def test_red_flags():
    from aml.rag.tools import red_flags

    a = {"out_degree": 12, "in_degree": 6, "pass_through_ratio": 0.95,
         "incoming_amount": 100.0, "cycles": [["A", "B", "A"]]}
    edges = [{"src": "A", "dst": "B", "max_risk": 0.9}]
    text = " ".join(red_flags(a, edges, "A"))
    for word in ("fan-out", "hub", "pass-through", "cycle", "counterparties"):
        assert word in text


def test_evidence_rejects_unknown_type():
    import pytest

    with pytest.raises(ValueError):
        Evidence("RUMOUR", "x", "x", "x")


def test_chunking_respects_size():
    text = "# Title\n\n" + "\n\n".join(["word " * 60] * 10)
    chunks = chunk_markdown(text, max_chars=500)
    assert len(chunks) > 1
    assert all(len(c) < 800 for c in chunks)


def test_knowledge_docs_load():
    from pathlib import Path

    docs = load_markdown_docs(Path("knowledge"))
    ids = {d.doc_id for d in docs}
    assert "typologies/fan_out.md" in ids and "procedures.md" in ids
    assert all(d.source_type == "DOCUMENT" for d in docs)


def test_hash_embedder_similarity():
    e = HashEmbedder().encode(["fan out to many accounts", "fan out to many recipients",
                               "weather forecast"])
    assert e[0] @ e[1] > e[0] @ e[2]
