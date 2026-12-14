"""Build the vector index of knowledge documents.

    python -m aml.rag.ingest
"""

import json
import random
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from sqlalchemy import text

from aml.config import settings
from aml.rag.embed import get_embedder

COLLECTION = "aml_knowledge"


@dataclass
class Doc:
    doc_id: str
    title: str
    text: str
    source_type: str  # DOCUMENT or SYNTHETIC


def chunk_markdown(text_: str, max_chars: int = 900, overlap: int = 150) -> list[str]:
    """Split on headings first, then on paragraphs, keeping chunks under max_chars."""
    sections = re.split(r"\n(?=#{1,3} )", text_.strip())
    chunks: list[str] = []
    for sec in sections:
        if len(sec) <= max_chars:
            chunks.append(sec.strip())
            continue
        heading = sec.splitlines()[0] if sec.startswith("#") else ""
        buf = ""
        for para in sec.split("\n\n"):
            if buf and len(buf) + len(para) > max_chars:
                chunks.append(buf.strip())
                tail = buf[-overlap:]
                buf = f"{heading}\n...{tail}\n\n" if heading else tail
            buf += para + "\n\n"
        if buf.strip():
            chunks.append(buf.strip())
    return [c for c in chunks if c]


def load_markdown_docs(root: Path) -> list[Doc]:
    docs = []
    for path in sorted(root.rglob("*.md")):
        if path.name == "README.md":
            continue
        rel = path.relative_to(root).as_posix()
        body = path.read_text(encoding="utf-8")
        title = body.splitlines()[0].lstrip("# ").strip()
        docs.append(Doc(rel, title, body, "DOCUMENT"))
    return docs


def model_card(metrics_path: Path) -> Doc | None:
    if not metrics_path.exists():
        return None
    m = json.loads(metrics_path.read_text())
    chosen = m["chosen_model"]
    t = m["results"][chosen]["test"]
    b = m["alert_budget"]
    lines = [
        "# Model card: transaction risk model",
        f"Deployed model: {chosen} (version {m['version']}), chosen by validation PR-AUC.",
        "Training data: IBM AMLworld synthetic transactions, earliest 60% by time. "
        "Validation: next 20%. Test: final 20%.",
        f"Test-period performance: PR-AUC {t['pr_auc']:.3f}, ROC-AUC {t['roc_auc']:.3f}, "
        f"precision {t['precision']:.3f}, recall {t['recall']:.3f} at the alert threshold "
        f"{t['threshold']:.3f}. Base rate of laundering in the test period: {t['base_rate']:.4%}.",
        f"If investigators review only the top {b:.1%} of transactions by score, precision is "
        f"{t[f'precision_at_{b:g}']:.3f} and recall is {t[f'recall_at_{b:g}']:.3f}.",
        f"Out of {t['tp'] + t['fp']:,} test alerts, {t['fp']:,} were false positives; "
        f"{t['fn']:,} laundering transactions were missed.",
        "",
        "## Limitations",
        "The model learns from synthetic data and may not transfer to real banking data. "
        "Risk scores indicate similarity to past laundering examples and are not proof. "
        "Graph features use daily snapshots of the previous 7 days of transactions.",
    ]
    return Doc("model_card", "Model card", "\n".join(lines), "DOCUMENT")


TEMPLATES = [
    "Case note {cid} (SYNTHETIC, generated for demonstration). Review of a {kind} pattern "
    "involving {n} transactions between {start} and {end}, total {total:,.2f} {cur}. Central "
    "account {hub}. Counterparties included {others}. Reviewer noted {obs}. Outcome: {outcome}.",
]
OBS = {
    "FAN-OUT": "rapid dispersal of funds to many first-time recipients",
    "FAN-IN": "consolidation of funds from many unrelated senders",
    "CYCLE": "funds returning to the originating account after several hops",
    "SCATTER-GATHER": "intermediaries forwarding similar amounts to one beneficiary",
    "GATHER-SCATTER": "a hub collecting from many accounts and redistributing quickly",
    "STACK": "layered transfers between groups of accounts",
    "BIPARTITE": "dense cross-payments between two groups of accounts",
    "RANDOM": "an irregular chain of hops across banks",
}


def synthetic_case_notes(max_notes: int = 300, seed: int = 0) -> list[Doc]:
    """Template notes for laundering attempts that finished before the training cutoff,
    standing in for an institution's historical case files."""
    from aml.db.session import get_engine

    split_path = Path("data/processed/split.json")
    if not split_path.exists():
        return []
    cutoff = datetime.fromisoformat(json.loads(split_path.read_text())["train_end"])
    q = text("""
        SELECT p.pattern_id, p.pattern_type, min(t.ts) AS start, max(t.ts) AS end_,
               count(*) AS n, sum(t.amount_paid) AS total,
               mode() WITHIN GROUP (ORDER BY t.from_account) AS hub,
               array_agg(DISTINCT t.to_account) AS others
        FROM laundering_patterns p JOIN pattern_transactions t USING (pattern_id)
        GROUP BY p.pattern_id, p.pattern_type
        HAVING max(t.ts) < :cutoff
        ORDER BY p.pattern_id
    """)
    with get_engine().connect() as conn:
        rows = conn.execute(q, {"cutoff": cutoff}).mappings().all()
    rng = random.Random(seed)
    rows = rng.sample(list(rows), min(max_notes, len(rows)))
    docs = []
    for r in rows:
        cid = f"CN-{r['pattern_id']:05d}"
        txt = TEMPLATES[0].format(
            cid=cid, kind=r["pattern_type"].lower(), n=r["n"], start=r["start"], end=r["end_"],
            total=float(r["total"]), cur="(mixed currencies)", hub=r["hub"],
            others=", ".join(r["others"][:4]), obs=OBS.get(r["pattern_type"], "unusual flows"),
            outcome=rng.choice(["escalated for SAR consideration", "escalated to senior review"]),
        )
        docs.append(Doc(f"case_note/{cid}", f"Case note {cid}", txt, "SYNTHETIC"))
    return docs


def build_index(docs: list[Doc]) -> int:
    import chromadb

    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    try:
        client.delete_collection(COLLECTION)
    except Exception:  # noqa: BLE001 - collection may not exist yet
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    ids, texts, metas = [], [], []
    for d in docs:
        for i, chunk in enumerate(chunk_markdown(d.text)):
            ids.append(f"{d.doc_id}#{i}")
            texts.append(chunk)
            metas.append({"doc_id": d.doc_id, "title": d.title, "source_type": d.source_type})
    emb = get_embedder().encode(texts)
    for start in range(0, len(ids), 500):
        sl = slice(start, start + 500)
        col.add(ids=ids[sl], documents=texts[sl], metadatas=metas[sl],
                embeddings=[e.tolist() for e in emb[sl]])
    return len(ids)


def main() -> None:
    docs = load_markdown_docs(settings.knowledge_dir)
    if card := model_card(settings.artifacts_dir / "metrics.json"):
        docs.append(card)
    notes = synthetic_case_notes()
    docs += notes
    n = build_index(docs)
    print(f"indexed {len(docs)} documents ({len(notes)} synthetic case notes) as {n} chunks")


if __name__ == "__main__":
    main()
