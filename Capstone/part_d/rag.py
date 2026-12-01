"""Part D task 4 (a, b, d): retrieval-augmented policy assistant -- reusable library.

chunk_text(text, size=400, overlap=60)    chunks start at 0, size-overlap, ...; only while start + overlap < len(text)
build_collection(size, overlap)           chromadb.Client(), cosine space, unique ids, metadata {source, chunk}
retrieve(query, k=3)                      -> source, similarity (1 - distance), text
answer(question)                          below-threshold -> "I don't have enough information to answer that." (no model call);
                                          otherwise POLICY ASSISTANT prompt with CONTEXT / QUESTION blocks
Also imported by copilot.py for policy retrieval.

Embedding function: SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
(set EMBEDDING=onnx to use Chroma's built-in ONNXMiniLM_L6_V2 instead, same model without PyTorch).
"""
import os
from functools import lru_cache

import chromadb
from chromadb.utils import embedding_functions

import llm_client
from config import POLICY_DIR

FALLBACK = "I don't have enough information to answer that."
SIMILARITY_THRESHOLD = 0.32  # midpoint of the answerable / unanswerable top-1 similarity ranges, see eval_rag.py

GROUNDED_SYSTEM = (
    "POLICY ASSISTANT. Answer the customer's question using only the context below. "
    "If the context does not contain the answer, say that you do not have enough information."
)
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."


@lru_cache(maxsize=1)
def embedding_function():
    """The embedding function in use (loaded once; the model downloads on first use and is then cached)."""
    if os.environ.get("EMBEDDING", "").lower() == "onnx":
        return embedding_functions.ONNXMiniLM_L6_V2()
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")


def embedding_name():
    """Name of the embedding function in use, for the README."""
    return "ONNXMiniLM_L6_V2" if os.environ.get("EMBEDDING", "").lower() == "onnx" else "SentenceTransformerEmbeddingFunction(all-MiniLM-L6-v2)"


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks: starts 0, size - overlap, ...; a start is used only while
    start + overlap < len(text), so no chunk consists only of text already covered by the previous one."""
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def policy_chunks(size=400, overlap=60):
    """Chunk every file in data/policies/: list of (source file name, chunk index, chunk text)."""
    return [(path.name, i, chunk)
            for path in sorted(POLICY_DIR.glob("*.txt"))
            for i, chunk in enumerate(chunk_text(path.read_text(), size, overlap))]


@lru_cache(maxsize=None)
def build_collection(size=400, overlap=60):
    """In-memory Chroma collection (cosine distance) of all policy chunks, cached per (size, overlap)."""
    client = chromadb.Client()
    name = f"policies_{size}_{overlap}"
    try:
        client.delete_collection(name)
    except Exception:  # first build in this process: nothing to delete
        pass
    collection = client.create_collection(name, embedding_function=embedding_function(),
                                          configuration={"hnsw": {"space": "cosine"}})
    rows = policy_chunks(size, overlap)
    collection.add(ids=[f"{src}::{i}" for src, i, _ in rows],
                   documents=[text for _, _, text in rows],
                   metadatas=[{"source": src, "chunk": i} for src, i, _ in rows])
    return collection


def retrieve(query, k=3, size=400, overlap=60):
    """Top-k chunks for the query as dicts with source, similarity (1 - cosine distance) and text."""
    res = build_collection(size, overlap).query(query_texts=[query], n_results=k)
    return [{"source": meta["source"], "similarity": 1 - dist, "text": doc}
            for meta, dist, doc in zip(res["metadatas"][0], res["distances"][0], res["documents"][0])]


def grounded_messages(question, hits):
    """The two grounded messages: POLICY ASSISTANT system prompt and the CONTEXT / QUESTION user message."""
    context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    return [{"role": "system", "content": GROUNDED_SYSTEM},
            {"role": "user", "content": f"CONTEXT:\n{context}\nQUESTION:\n{question}"}]


def answer(question, threshold=SIMILARITY_THRESHOLD, k=3, size=400, overlap=60):
    """Answer a policy question from retrieved context. Returns (answer text, hits).

    If the best similarity is below the threshold the fallback sentence is returned and the model is not called.
    """
    hits = retrieve(question, k, size, overlap)
    if hits[0]["similarity"] < threshold:
        return FALLBACK, hits
    return llm_client.call_llm(grounded_messages(question, hits)), hits
