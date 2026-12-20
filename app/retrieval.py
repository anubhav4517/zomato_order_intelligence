"""Help-centre retrieval: ChromaDB dense search, BM25, hybrid fusion (RRF) and cross-encoder re-ranking.

Every document is indexed as the string "<doc_id>: <text>" because customers quote policy identifiers.
"""
import json
import re

import numpy as np

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
CHROMA_DIR = "chroma_store"
COLLECTION = "help_center"
RRF_K = 60
TOP_N = 10

_CACHE = {}


def load_corpus(path="data/help_center.json"):
    """List of dicts with doc_id, text and the indexed string '<doc_id>: <text>'."""
    docs = json.load(open(path, encoding="utf-8"))
    for d in docs:
        d["indexed"] = f"{d['doc_id']}: {d['text']}"
        d["category"] = d["doc_id"].split("-")[1]       # the two letters after ZPOL-
    return docs


def tokenize(text):
    """Split on anything that is not a letter or digit: ZPOL-GC-04 -> zpol, gc, 04."""
    return re.findall(r"[a-z0-9]+", text.lower())


def embedder():
    if "embed" not in _CACHE:
        from sentence_transformers import SentenceTransformer
        _CACHE["embed"] = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _CACHE["embed"]


def embed(texts):
    """Unit-length embeddings (same model for documents and queries)."""
    return embedder().encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)


def build_collection(docs):
    """(Re)create the persisted cosine Chroma collection from the corpus."""
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}},
                                   embedding_function=None)
    vectors = embed([d["indexed"] for d in docs])
    col.add(ids=[d["doc_id"] for d in docs], documents=[d["indexed"] for d in docs],
            embeddings=vectors.tolist(), metadatas=[{"category": d["category"]} for d in docs])
    _CACHE["collection"] = col
    return col, vectors


def collection():
    """Open the persisted collection (raises if scripts/partD_build_index.py was never run)."""
    if "collection" not in _CACHE:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _CACHE["collection"] = client.get_collection(COLLECTION, embedding_function=None)
    return _CACHE["collection"]


def dense(query, n=TOP_N, where=None):
    """[(doc_id, cosine similarity)] best first; similarity = 1 - cosine distance."""
    res = collection().query(query_embeddings=embed([query]).tolist(), n_results=n, where=where)
    return [(i, 1 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


class BM25Retriever:
    def __init__(self, docs):
        from rank_bm25 import BM25Okapi
        self.ids = [d["doc_id"] for d in docs]
        self.bm25 = BM25Okapi([tokenize(d["indexed"]) for d in docs])

    def search(self, query, n=TOP_N):
        """[(doc_id, score)] for documents with a positive score only, best first."""
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")
        return [(self.ids[i], float(scores[i])) for i in order[:n] if scores[i] > 0]


def bm25(query, n=TOP_N):
    if "bm25" not in _CACHE:
        _CACHE["bm25"] = BM25Retriever(load_corpus())
    return _CACHE["bm25"].search(query, n)


def hybrid(query, n=TOP_N):
    """Reciprocal rank fusion of the dense and BM25 top 10: sum of 1 / (60 + rank)."""
    scores = {}
    for ranking in (dense(query, TOP_N), bm25(query, TOP_N)):
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda t: (-t[1], t[0]))[:n]


def reranked(query, n=TOP_N):
    """The hybrid top 10 re-ordered by a cross-encoder relevance score."""
    from sentence_transformers import CrossEncoder
    if "rerank" not in _CACHE:
        _CACHE["rerank"] = CrossEncoder(RERANK_MODEL, device="cpu")
    texts = {d["doc_id"]: d["indexed"] for d in load_corpus()}
    cands = [doc_id for doc_id, _ in hybrid(query, TOP_N)]
    scores = _CACHE["rerank"].predict([(query, texts[c]) for c in cands])
    return sorted(zip(cands, map(float, scores)), key=lambda t: -t[1])[:n]


RETRIEVERS = {"dense": dense, "bm25": bm25, "hybrid": hybrid, "reranked": reranked}
