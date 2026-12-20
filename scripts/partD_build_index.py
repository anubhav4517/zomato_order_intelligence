"""Part D task 2: build (or rebuild) the persisted cosine ChromaDB collection of the help-centre corpus.

Run from the repository root:  PYTHONPATH=. python scripts/partD_build_index.py
"""
import numpy as np

from app import retrieval


def recursive_split(text, chunk_size=300, separators=("\n\n", "\n", ". ", " ")):
    """A short recursive character splitter: split on the first separator that brings pieces under chunk_size."""
    if len(text) <= chunk_size:
        return [text]
    for sep in separators:
        if sep in text:
            chunks, current = [], ""
            for piece in text.split(sep):
                candidate = current + sep + piece if current else piece
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = piece
            chunks.append(current)
            return [c for part in chunks for c in recursive_split(part, chunk_size, separators)]
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


def main():
    docs = retrieval.load_corpus()
    max_text = max(len(d["text"]) for d in docs)
    max_indexed = max(len(d["indexed"]) for d in docs)
    chunks_text = sum(len(recursive_split(d["text"])) for d in docs)
    chunks_indexed = sum(len(recursive_split(d["indexed"])) for d in docs)
    print(f"documents: {len(docs)} | longest policy text: {max_text} chars | longest indexed string: {max_indexed} chars")
    print(f"recursive splitter (chunk_size=300): {chunks_text} chunks from text, {chunks_indexed} chunks from indexed strings")
    assert chunks_text == len(docs) and chunks_indexed == len(docs)

    col, vectors = retrieval.build_collection(docs)
    norms = np.linalg.norm(vectors, axis=1)
    assert vectors.shape[1] == 384, "unexpected embedding dimension"
    assert np.all(np.abs(norms - 1) < 1e-6), "embeddings are not unit length"
    print(f"embedding dimension: {vectors.shape[1]} | max |norm - 1|: {np.abs(norms - 1).max():.2e}")
    print(f"collection '{retrieval.COLLECTION}' count: {col.count()} | space: cosine | path: {retrieval.CHROMA_DIR}/")

    q = "how long does a refund take"
    filtered = retrieval.dense(q, n=3, where={"category": "RF"})
    print(f"metadata-filtered query (category = RF): '{q}'")
    for doc_id, sim in filtered:
        print(f"  {doc_id}  similarity={sim:.4f}")
    return {"max_text": max_text, "max_indexed": max_indexed, "chunks": chunks_indexed, "dim": vectors.shape[1],
            "max_norm_err": float(np.abs(norms - 1).max()), "count": col.count(), "filter_query": q,
            "filtered": filtered}


if __name__ == "__main__":
    main()
