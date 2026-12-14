"""Semantic search over the knowledge base."""

from functools import lru_cache

from aml.config import settings
from aml.rag.embed import get_embedder
from aml.rag.evidence import Evidence
from aml.rag.ingest import COLLECTION


@lru_cache
def _collection():
    import chromadb

    return chromadb.PersistentClient(path=str(settings.chroma_dir)).get_collection(COLLECTION)


def search(query: str, k: int = 4, source_type: str | None = None) -> list[Evidence]:
    where = {"source_type": source_type} if source_type else None
    emb = get_embedder().encode([query])[0].tolist()
    res = _collection().query(query_embeddings=[emb], n_results=k, where=where)
    out = []
    for cid, doc, meta in zip(res["ids"][0], res["documents"][0], res["metadatas"][0],
                              strict=True):
        out.append(Evidence(meta["source_type"], f"doc:{cid}", meta["title"], doc))
    return out
