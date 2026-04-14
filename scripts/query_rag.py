import json
import os
import re
import time
from typing import Any
import numpy as np
import faiss
from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]
from openai import OpenAI, RateLimitError, APIError
from dotenv import load_dotenv
from scripts.cost_tracker import track_cost

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ── Index loading ─────────────────────────────────────────────────────────────

def load_index_and_chunks():
    if not os.path.exists("data/my_index.faiss") or not os.path.exists("data/chunks.json"):
        raise FileNotFoundError("Index or chunks file not found. Run index_data.py first.")

    index = faiss.read_index("data/my_index.faiss")
    with open("data/chunks.json", "r") as f:
        chunks = json.load(f)
    return index, chunks


def build_bm25(chunks):
    """Build a BM25 index from the chunk texts (done once at startup, free)."""
    tokenized = [re.findall(r"\w+", c["text"].lower()) for c in chunks]
    return BM25Okapi(tokenized)


# ── Retrieval ─────────────────────────────────────────────────────────────────

def get_embeddings(texts):
    response = client.embeddings.create(model="text-embedding-3-small", input=texts)
    track_cost(response, is_embedding=True)
    return [item.embedding for item in response.data]


def _faiss_retrieve(query, index, chunks, k):
    """Vector search via FAISS."""
    query_vec = np.array(get_embeddings([query])).astype("float32")
    faiss.normalize_L2(query_vec)
    scores, indices = index.search(query_vec, k)
    ranked = []
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
        if idx == -1:
            continue
        ranked.append((int(idx), float(score), rank))
    return ranked                          # list of (chunk_idx, score, rank)


def _bm25_retrieve(query, bm25, k):
    """Keyword search via BM25."""
    tokens = re.findall(r"\w+", query.lower())
    scores = bm25.get_scores(tokens)
    top_k = np.argsort(scores)[::-1][:k]
    return [(int(idx), float(scores[idx]), rank)
            for rank, idx in enumerate(top_k)]


def _reciprocal_rank_fusion(faiss_ranked, bm25_ranked, k=60):
    """
    Merge two ranked lists using Reciprocal Rank Fusion (RRF).
    RRF score = Σ 1 / (k + rank)   — higher is better.
    """
    rrf_scores = {}
    for idx, _score, rank in faiss_ranked:
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    for idx, _score, rank in bm25_ranked:
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


def _rerank_chunks_llm(query: str, chunks: list, top_n: int) -> list:
    """
    Re-rank retrieved chunks using GPT (listwise approach).

    Sends all candidates to GPT with numbered labels; GPT returns a
    comma-separated list of indices ordered most → least relevant.
    Costs ~1–2k tokens on gpt-4o-mini per query.
    Falls back to original order if the API call fails.
    """
    numbered_passages = "\n\n".join(
        f"[{i}] {chunk['text'][:400]}"
        for i, chunk in enumerate(chunks)
    )
    messages: list[Any] = [
        {
            "role": "system",
            "content": (
                "You are a passage relevance ranker. "
                "Given a question and a list of numbered passages, output only a "
                "comma-separated list of passage indices ordered from most to least "
                "relevant. Output nothing else — no explanation, no labels."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {query}\n\n"
                f"Passages:\n{numbered_passages}\n\n"
                f"Return the {top_n} most relevant passage indices, "
                f"comma-separated, most relevant first."
            ),
        },
    ]

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0,
            max_tokens=60,
        )
        track_cost(response)
        raw = response.choices[0].message.content or ""
    except (RateLimitError, APIError) as e:
        print(f"LLM re-rank failed ({e}); returning original order.")
        return chunks[:top_n]

    # Parse "2, 0, 5, 1, 3" → [2, 0, 5, 1, 3]
    indices: list[int] = []
    for part in re.split(r"[,\s]+", raw.strip()):
        try:
            idx = int(part)
            if 0 <= idx < len(chunks) and idx not in indices:
                indices.append(idx)
        except ValueError:
            continue

    # If GPT returned fewer than top_n, pad with remaining chunks in original order
    if len(indices) < top_n:
        for i in range(len(chunks)):
            if i not in indices:
                indices.append(i)
            if len(indices) == top_n:
                break

    reranked = []
    for rank, idx in enumerate(indices[:top_n]):
        chunk = dict(chunks[idx])
        chunk["score"] = round(1.0 - rank / top_n, 3)  # rank-based score: 1.0 → best
        reranked.append(chunk)

    return reranked


def retrieve(query, index, chunks, bm25=None, k=8, rerank=False):
    """
    Hybrid retrieval: FAISS (semantic) + BM25 (keyword) merged with RRF.
    Falls back to FAISS-only if bm25 is not provided.

    If rerank=True, fetches 2*k candidates first, then re-ranks with GPT
    (listwise) and returns the top k.
    """
    fetch_k = k * 2 if rerank else k

    faiss_ranked = _faiss_retrieve(query, index, chunks, fetch_k)

    if bm25 is not None:
        bm25_ranked = _bm25_retrieve(query, bm25, fetch_k)
        merged = _reciprocal_rank_fusion(faiss_ranked, bm25_ranked)
        top_indices = [idx for idx, _ in merged[:fetch_k]]
    else:
        top_indices = [idx for idx, _, _ in faiss_ranked]

    results = []
    seen = set()
    for idx in top_indices:
        if idx in seen:
            continue
        seen.add(idx)
        result = dict(chunks[idx])
        result["score"] = next(
            (s for i, s, _ in faiss_ranked if i == idx), 0.0
        )
        results.append(result)

    if rerank and results:
        results = _rerank_chunks_llm(query, results, top_n=k)

    return results

# ── Generation ────────────────────────────────────────────────────────────────

def generate_answer(query, retrieved_chunks, max_retries=3):
    context = "\n\n".join([
        f"[Source: {chunk['source']} p.{chunk['page']}]\n{chunk['text']}"
        for chunk in retrieved_chunks
    ])

    messages: list[Any] = [
        {"role": "system", "content": (
            "You are a helpful regulatory assistant. Answer the question using "
            "the provided context passages. The answer may be spread across "
            "multiple passages — synthesize them into a complete answer. "
            "Always cite which source and page your answer comes from. "
            "Only say 'I don't have enough information to answer this' if the "
            "context contains absolutely no relevant information."
        )},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
    ]

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0,
                max_tokens=600
            )
            track_cost(response)
            return response.choices[0].message.content or ""
        except RateLimitError:
            print(f"Rate limited — retrying in {2 ** attempt}s...")
            time.sleep(2 ** attempt)
        except APIError as e:
            print(f"API error: {e} — retrying in 1s...")
            time.sleep(1)

    return "Sorry, I encountered an error generating the answer. Please try again."


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    import sys
    if len(sys.argv) < 2:
        print("Usage: python scripts/query_rag.py \"your question here\"")
        return

    query = sys.argv[1]

    try:
        index, chunks = load_index_and_chunks()
    except Exception as e:
        print(f"Error: {e}")
        return

    bm25 = build_bm25(chunks)

    print(f"\nQuery: {query}")
    print("Retrieving (hybrid FAISS + BM25 → LLM re-rank)...")
    results = retrieve(query, index, chunks, bm25=bm25, k=8, rerank=True)

    print("Generating answer...")
    answer = generate_answer(query, results)

    print("\n--- ANSWER ---")
    print(answer)
    print("\n--- SOURCES ---")
    for r in results:
        print(f"- {r['source']} (Page {r['page']}) [Score: {r['score']:.3f}]")


if __name__ == "__main__":
    main()
