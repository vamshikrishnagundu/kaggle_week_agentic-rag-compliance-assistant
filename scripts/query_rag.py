import json
import os
import time
import numpy as np
import faiss
from openai import OpenAI, RateLimitError, APIError
from dotenv import load_dotenv
from scripts.cost_tracker import track_cost

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Load (do this when your app starts)
def load_index_and_chunks():
    if not os.path.exists("data/my_index.faiss") or not os.path.exists("data/chunks.json"):
        raise FileNotFoundError("Index or chunks file not found. Run index_data.py first.")
    
    index = faiss.read_index("data/my_index.faiss")
    with open("data/chunks.json", "r") as f:
        chunks = json.load(f)
    return index, chunks

def get_embeddings(texts):
    response = client.embeddings.create(model="text-embedding-3-small", input=texts)
    track_cost(response, is_embedding=True)
    return [item.embedding for item in response.data]

def retrieve(query, index, chunks, k=5):
    query_vec = np.array(get_embeddings([query])).astype('float32')
    faiss.normalize_L2(query_vec)
    scores, indices = index.search(query_vec, k=k)
    results = []
    for i, idx in enumerate(indices[0]):
        if idx == -1:
            continue  # Handle empty search results
        result = dict(chunks[idx])
        result["score"] = float(scores[0][i])
        results.append(result)
    return results

def generate_answer(query, retrieved_chunks, max_retries=3):
    context = "\n\n".join([
        f"[Source: {chunk['source']} p.{chunk['page']}]\n{chunk['text']}" 
        for chunk in retrieved_chunks
    ])
    
    messages = [
        {"role": "system", "content": (
            "You are a helpful assistant. Answer the question based ONLY "
            "on the provided context. If the context doesn't contain the "
            "answer, say 'I don't have enough information to answer this.' "
            "Always cite which source and page your answer comes from."
        )},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
    ]

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0,
                max_tokens=500
            )
            track_cost(response)
            return response.choices[0].message.content
        except RateLimitError:
            print(f"Rate limited — retrying in {2 ** attempt}s...")
            time.sleep(2 ** attempt)
        except APIError as e:
            print(f"API error: {e} — retrying in 1s...")
            time.sleep(1)

    return "Sorry, I encountered an error generating the answer. Please try again."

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
        
    print(f"\nQuery: {query}")
    print("Retrieving...")
    results = retrieve(query, index, chunks, k=5)
    
    print("Generating answer...")
    answer = generate_answer(query, results)
    
    print("\n--- ANSWER ---")
    print(answer)
    print("\n--- SOURCES ---")
    for r in results:
        print(f"- {r['source']} (Page {r['page']}) [Score: {r['score']:.3f}]")

if __name__ == "__main__":
    main()
