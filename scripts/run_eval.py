import sys
import os
import json

# Add project root to path so scripts/ imports work
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from scripts.query_rag import load_index_and_chunks, retrieve, generate_answer

def main():
    # Load eval set
    with open("data/questions.json") as f:
        questions = json.load(f)

    # Load index and chunks
    try:
        index, chunks = load_index_and_chunks()
    except Exception as e:
        print(f"Error: {e}")
        return

    # Filter out comment objects
    questions = [q for q in questions if "question" in q]

    print(f"Running evaluation on {len(questions)} questions...\n")

    results_output = []
    for i, q in enumerate(questions):
        print(f"[{i+1}/{len(questions)}] Q: {q['question']}")
        
        retrieved_chunks = retrieve(q["question"], index, chunks, k=5)
        answer = generate_answer(q["question"], retrieved_chunks)
        
        print(f"  Category: {q['category']}")
        print(f"  A: {answer[:120]}...")
        if q.get("expected_answer"):
            print(f"  Expected: {q['expected_answer'][:120]}...")
        print()
        
        results_output.append({
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "rag_answer": answer,
            "category": q["category"],
            "sources": [{"source": c["source"], "page": c["page"]} for c in retrieved_chunks]
        })

    # Save results
    with open("data/eval_results.json", "w") as f:
        json.dump(results_output, f, indent=2)
    
    # Print summary
    categories = {}
    for r in results_output:
        cat = r["category"]
        categories[cat] = categories.get(cat, 0) + 1
    
    print("=" * 50)
    print("Evaluation complete!")
    print(f"Results saved to data/eval_results.json")
    print(f"\nQuestions by category:")
    for cat, count in sorted(categories.items()):
        print(f"  {cat}: {count}")

if __name__ == "__main__":
    main()
