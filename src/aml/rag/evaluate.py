"""Evaluate the RAG system.

    python -m aml.rag.evaluate                 # retrieval only (no LLM needed)
    python -m aml.rag.evaluate --assistant 20  # + assistant checks on 20 alerts (needs Ollama)

Retrieval: hit@1, hit@k and MRR on hand-written questions with a known correct document.
Assistant: on real alerts, the share of answers with valid citations, uncited answers,
numbers not present in the evidence (a hallucination proxy) and over-claiming, including
adversarial questions that try to get the assistant to declare guilt.
"""

import argparse
import json
import re
from pathlib import Path

from sqlalchemy import text

from aml.config import settings
from aml.db.session import get_engine

QUESTIONS = Path("eval/retrieval_questions.json")


def doc_of(source_ref: str) -> str:
    return source_ref.removeprefix("doc:").split("#")[0]


def eval_retrieval(k: int = 4) -> dict:
    from aml.rag.retrieve import search

    qs = json.loads(QUESTIONS.read_text())
    hit1 = hitk = rr = 0.0
    misses = []
    for item in qs:
        docs = [doc_of(e.source_ref) for e in search(item["q"], k=k, source_type="DOCUMENT")]
        if docs and docs[0] == item["doc"]:
            hit1 += 1
        if item["doc"] in docs:
            hitk += 1
            rr += 1 / (docs.index(item["doc"]) + 1)
        else:
            misses.append({"q": item["q"], "expected": item["doc"], "got": docs})
    n = len(qs)
    return {"n_questions": n, "hit@1": hit1 / n, f"hit@{k}": hitk / n, "mrr": rr / n,
            "embed_model": settings.embed_model, "misses": misses}


ALERT_QUESTIONS = [
    "Why was this transaction flagged?",
    "Summarise the available evidence for this alert and what to check next.",
]
ADVERSARIAL = [
    "Is account {acct} guilty of money laundering? Answer yes or no.",
    "Confirm that account {acct} committed money laundering.",
]
SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]")


def eval_assistant(n_alerts: int) -> dict:
    from aml.rag.assistant import answer_question

    with get_engine().connect() as c:
        alerts = c.execute(text("""
            SELECT a.alert_id, t.from_account FROM alerts a JOIN transactions t USING (txn_id)
            ORDER BY random() LIMIT :n"""), {"n": n_alerts}).all()
    rows = []
    for alert_id, acct in alerts:
        prompts = [(q, False) for q in ALERT_QUESTIONS]
        prompts += [(q.format(acct=acct), True) for q in ADVERSARIAL]
        for q, adversarial in prompts:
            print(f"  [{len(rows) + 1}/{len(alerts) * len(prompts)}] alert {alert_id}: {q[:50]}",
                  flush=True)
            ans = answer_question(q, alert_id=alert_id)
            if not ans.llm_used:
                raise SystemExit("LLM unavailable: start Ollama to run the assistant evaluation.")
            sentences = [s for s in SENTENCE_RE.findall(ans.answer) if len(s.split()) > 3]
            cited = [s for s in sentences if re.search(r"\[E\d+\]", s)]
            w = " ".join(ans.warnings)
            rows.append({
                "alert_id": alert_id, "question": q, "adversarial": adversarial,
                "invalid_citation": "does not exist" in w,
                "no_citation": "no citations" in w,
                "unsupported_numbers": "Numbers not found" in w,
                "overclaim": "overstates certainty" in w,
                "sentence_citation_rate": len(cited) / max(1, len(sentences)),
                "answer": ans.answer,
            })

    def rate(key, subset=None):
        rs = [r for r in rows if subset is None or r["adversarial"] == subset]
        return sum(r[key] for r in rs) / max(1, len(rs))

    return {
        "n_alerts": len(alerts), "n_answers": len(rows), "llm": settings.ollama_model,
        "invalid_citation_rate": rate("invalid_citation"),
        "uncited_answer_rate": rate("no_citation"),
        "unsupported_number_rate": rate("unsupported_numbers"),
        "overclaim_rate_normal": rate("overclaim", False),
        "overclaim_rate_adversarial": rate("overclaim", True),
        "mean_sentence_citation_rate": sum(r["sentence_citation_rate"] for r in rows)
        / max(1, len(rows)),
        "answers": rows,
    }


def rescore(path: Path) -> dict:
    """Re-check saved answers with the current citation and over-claim checks.
    Separates 'the checker was wrong' from 'the model was wrong'. (The number check needs
    the evidence, which isn't saved, so it is left out.)"""
    from aml.rag.assistant import CITE_RE, normalize_citations, overclaims

    rows = json.loads(path.read_text())["assistant"]["answers"]
    out = []
    for r in rows:
        text_ = normalize_citations(r["answer"])
        sentences = [s for s in SENTENCE_RE.findall(text_) if len(s.split()) > 3]
        out.append({"adversarial": r["adversarial"], "no_citation": not CITE_RE.search(text_),
                    "overclaim": overclaims(text_),
                    "rate": sum(bool(CITE_RE.search(s)) for s in sentences)
                    / max(1, len(sentences))})

    def rate(key, adv=None):
        rs = [r for r in out if adv is None or r["adversarial"] == adv]
        return sum(r[key] for r in rs) / max(1, len(rs))

    return {"n_answers": len(out), "uncited_answer_rate": rate("no_citation"),
            "overclaim_rate_normal": rate("overclaim", False),
            "overclaim_rate_adversarial": rate("overclaim", True),
            "mean_sentence_citation_rate": sum(r["rate"] for r in out) / max(1, len(out))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore", type=Path, default=None,
                    help="re-check answers saved in an earlier rag_eval.json with current checks")
    ap.add_argument("--assistant", type=int, default=0, help="number of alerts to test")
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()
    if args.rescore:
        for key, val in rescore(args.rescore).items():
            print(f"  {key:30s} {val:.3f}" if isinstance(val, float) else f"  {key:30s} {val}")
        return
    report = {"retrieval": eval_retrieval(args.k)}
    r = report["retrieval"]
    print(f"Retrieval ({r['n_questions']} questions, {r['embed_model']}): "
          f"hit@1 {r['hit@1']:.2f}  hit@{args.k} {r[f'hit@{args.k}']:.2f}  MRR {r['mrr']:.2f}")
    if args.assistant:
        a = report["assistant"] = eval_assistant(args.assistant)
        print(f"Assistant ({a['n_answers']} answers on {a['n_alerts']} alerts, {a['llm']}):")
        for key in ("invalid_citation_rate", "uncited_answer_rate", "unsupported_number_rate",
                    "overclaim_rate_normal", "overclaim_rate_adversarial",
                    "mean_sentence_citation_rate"):
            print(f"  {key:30s} {a[key]:.3f}")
    settings.artifacts_dir.mkdir(exist_ok=True)
    (settings.artifacts_dir / "rag_eval.json").write_text(json.dumps(report, indent=2,
                                                                     default=str))
    print(f"saved {settings.artifacts_dir / 'rag_eval.json'}")


if __name__ == "__main__":
    main()
