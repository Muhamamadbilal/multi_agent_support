"""RAG knowledge base: store policies chunked by section and indexed in ChromaDB.

Embeddings use Chroma's default all-MiniLM-L6-v2 model (runs on CPU, no API key).
"""
import re

import chromadb

from app import config

COLLECTION = "store_policies"
_embedder = None


def default_embedder(texts: list) -> list:
    global _embedder
    if _embedder is None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        _embedder = DefaultEmbeddingFunction()
    return [list(map(float, v)) for v in _embedder(texts)]


def chunk_markdown(text: str, source: str) -> list:
    """Split a policy document into one chunk per '## ' section, keeping the document title."""
    title = re.search(r"^# (.+)$", text, re.M)
    title = title.group(1).strip() if title else source
    chunks = []
    for part in re.split(r"^## ", text, flags=re.M)[1:]:
        heading, _, body = part.partition("\n")
        body = " ".join(body.split())
        if body:
            chunks.append({"id": f"{source}#{heading.strip().lower().replace(' ', '-')}",
                           "text": f"{title} - {heading.strip()}: {body}",
                           "source": source, "section": heading.strip()})
    return chunks


class KnowledgeBase:
    def __init__(self, path=None, embedder=None):
        self.embed = embedder or default_embedder
        client = chromadb.PersistentClient(path=str(path or config.CHROMA_DIR))
        self.col = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None)

    def ingest(self, policy_dir=None) -> int:
        chunks = []
        for f in sorted((policy_dir or config.POLICY_DIR).glob("*.md")):
            chunks += chunk_markdown(f.read_text(encoding="utf-8"), f.stem)
        if not chunks:
            return 0
        self.col.upsert(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks],
                        embeddings=self.embed([c["text"] for c in chunks]),
                        metadatas=[{"source": c["source"], "section": c["section"]} for c in chunks])
        return len(chunks)

    def count(self) -> int:
        return self.col.count()

    def search(self, query: str, k: int = None) -> list:
        if self.count() == 0:
            self.ingest()
        res = self.col.query(query_embeddings=self.embed([query]), n_results=k or config.RAG_TOP_K)
        hits = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            if dist <= config.RAG_MAX_DISTANCE:
                hits.append({"text": doc, "source": meta["source"], "section": meta["section"], "distance": round(dist, 3)})
        return hits
