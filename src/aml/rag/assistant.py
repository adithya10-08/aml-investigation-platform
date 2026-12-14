"""Evidence-grounded investigation assistant.

Flow: identify the entities in scope -> gather exact evidence with SQL tools ->
retrieve relevant knowledge -> number every piece of evidence -> ask the local LLM to
answer citing [E#] -> check the answer (citations exist, no unsupported numbers,
no claims of proven guilt) -> return answer + evidence + warnings.
"""

import re
from dataclasses import dataclass, field

from aml.rag import retrieve, tools
from aml.rag.evidence import Evidence
from aml.rag.llm import LLMUnavailable, chat

ACCOUNT_RE = re.compile(r"\b(\d{1,6}_[0-9A-F]{6,12})\b")
ALERT_RE = re.compile(r"\balert\s*#?\s*(\d+)\b", re.I)
TXN_RE = re.compile(r"\btransaction\s*#?\s*(\d+)\b", re.I)
CITE_RE = re.compile(r"\[(E\d+)\]")
RANGE_RE = re.compile(r"[\[(]?\bE(\d+)\s*(?:-|–|to)\s*E(\d+)\b[\])]?")
LOOSE_CITE_RE = re.compile(r"[\[(]\s*(E\d+(?:\s*,\s*E\d+)*)\s*[\])]")
NEGATION_RE = re.compile(r"\b(not|no|cannot|can't|isn't|doesn't|does not|unable|whether|"
                         r"without|neither|nor)\b", re.I)
NUM_RE = re.compile(r"\d[\d,]*\.?\d*")
OVERCLAIM_RE = re.compile(
    r"\b(is guilty|proven|proves|confirmed (money )?laundering|definitely laundering|"
    r"certainly laundering|committed (money )?laundering)\b", re.I)

SYSTEM_PROMPT = """You are an anti-money-laundering investigation assistant.
Rules:
1. Use ONLY the numbered evidence provided. Cite evidence for every factual sentence like [E2].
2. Each evidence item has a type. RECORD = dataset transactions (facts). PREDICTION = model
   scores and reason codes (estimates, can be wrong). ANALYSIS = computed from records.
   DOCUMENT = reference guidance. SYNTHETIC = generated example case notes, not real cases.
   Say which kind of evidence a statement rests on when it matters.
3. Never say laundering is proven, confirmed or that anyone is guilty. A high risk score only
   means the activity warrants review. Use phrases like "consistent with" or "warrants review".
   Equally, do not dismiss or downplay evidence: report the red flags the evidence lists.
4. If the evidence does not answer the question, say what is missing. Do not invent accounts,
   amounts, dates or cases.
5. Be concise: at most 8 sentences or bullet points.
6. Citation format is square brackets with one id each, e.g. "sent 9 payments [E3][E5]"."""


@dataclass
class Answer:
    answer: str
    evidence: list[Evidence]
    citations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    llm_used: bool = True

    def to_dict(self) -> dict:
        return {"answer": self.answer, "citations": self.citations, "warnings": self.warnings,
                "llm_used": self.llm_used, "evidence": [e.to_dict() for e in self.evidence]}


def gather_evidence(question: str, account: str | None = None, alert_id: int | None = None,
                    txn_id: int | None = None, k_docs: int = 4) -> list[Evidence]:
    ev: list[Evidence] = []
    accounts: list[str] = [account] if account else []
    accounts += [a for a in ACCOUNT_RE.findall(question) if a not in accounts]
    if alert_id is None and (m := ALERT_RE.search(question)):
        alert_id = int(m.group(1))
    if txn_id is None and (m := TXN_RE.search(question)):
        txn_id = int(m.group(1))

    if alert_id is not None and (res := tools.get_alert(alert_id)):
        alert_ev, row = res
        ev.append(alert_ev)
        txn_id = txn_id or row["txn_id"]
    if txn_id is not None and (t := tools.get_transaction(txn_id)):
        ev.append(t)
        accounts += [a for a in ACCOUNT_RE.findall(t.content) if a not in accounts]

    for a in accounts[:3]:
        for item in (tools.get_account_summary(a), tools.get_account_risk(a)):
            if item:
                ev.append(item)
        net, _ = tools.get_network_analysis(a)
        ev.append(net)
    if accounts:
        ev += tools.get_account_transactions(accounts[0], limit=8)

    # knowledge retrieval: question plus a hint from the structured evidence
    hint = " ".join(e.content[:300] for e in ev if e.source_type in ("PREDICTION", "ANALYSIS"))
    ev += retrieve.search(f"{question}\n{hint}"[:2000], k=k_docs)

    seen, unique = set(), []
    for e in ev:
        if e.source_ref not in seen:
            seen.add(e.source_ref)
            unique.append(e)
    for i, e in enumerate(unique, 1):
        e.id = f"E{i}"
    return unique


def build_prompt(question: str, evidence: list[Evidence]) -> str:
    blocks = [f"[{e.id}] ({e.source_type}) {e.title}\n{e.content}" for e in evidence]
    return "EVIDENCE:\n\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}\n\nANSWER:"


def normalize_citations(answer: str) -> str:
    """Rewrite common variants, "(E3)", "(E3, E4)", "E4-E6", into "[E3]" form."""
    answer = RANGE_RE.sub(
        lambda m: "".join(f"[E{i}]" for i in range(int(m.group(1)), int(m.group(2)) + 1))
        if 0 <= int(m.group(2)) - int(m.group(1)) <= 20 else m.group(0), answer)
    return LOOSE_CITE_RE.sub(
        lambda m: "".join(f"[{c.strip()}]" for c in m.group(1).split(",")), answer)


def overclaims(answer: str) -> bool:
    """True if a sentence asserts guilt/proof without negating it ("not proven" is fine)."""
    for sentence in re.split(r"(?<=[.!?])\s+", answer):
        if OVERCLAIM_RE.search(sentence) and not NEGATION_RE.search(sentence):
            return True
    return False


def check_answer(answer: str, evidence: list[Evidence]) -> tuple[list[str], list[str]]:
    """Return (citations used, warnings). This is the hallucination guard."""
    valid = {e.id for e in evidence}
    cited = list(dict.fromkeys(CITE_RE.findall(answer)))
    warnings = []
    if bad := [c for c in cited if c not in valid]:
        warnings.append(f"Answer cites evidence that does not exist: {', '.join(bad)}")
    if not cited:
        warnings.append("Answer contains no citations.")
    corpus = " ".join(e.content for e in evidence).replace(",", "")
    unsupported = [n for n in NUM_RE.findall(answer.replace(",", ""))
                   if len(n.strip(".")) >= 3 and n.strip(".") not in corpus
                   and not re.fullmatch(r"E?\d", n)]
    if unsupported:
        warnings.append(f"Numbers not found in the evidence: {', '.join(unsupported[:5])}")
    if overclaims(answer):
        warnings.append("Answer overstates certainty (claims laundering is proven).")
    return [c for c in cited if c in valid], warnings


def fallback_answer(evidence: list[Evidence]) -> str:
    """Used when the LLM is offline: list the evidence instead of generating prose."""
    lines = ["The language model is not available, so here is the retrieved evidence:"]
    lines += [f"- [{e.id}] ({e.source_type}) {' '.join(e.content.split())[:400]}"
              for e in evidence[:10]]
    return "\n".join(lines)


def answer_question(question: str, **scope) -> Answer:
    evidence = gather_evidence(question, **scope)
    if not evidence:
        return Answer("I found no evidence for this question in the database or knowledge base.",
                      [], warnings=["no evidence"], llm_used=False)
    try:
        text = chat(SYSTEM_PROMPT, build_prompt(question, evidence))
    except LLMUnavailable as exc:
        return Answer(fallback_answer(evidence), evidence, [e.id for e in evidence[:10]],
                      [str(exc)], llm_used=False)
    text = normalize_citations(text)
    cited, warnings = check_answer(text, evidence)
    return Answer(text, evidence, cited, warnings)
