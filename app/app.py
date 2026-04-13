import sys
import os

# Add project root to path so scripts/ imports work regardless of how app is launched
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import gradio as gr
from scripts.query_rag import load_index_and_chunks, retrieve, generate_answer

# -------------------------------------------------------------------
# Load the FAISS index and chunks ONCE at startup (not per message)
# -------------------------------------------------------------------
print("Loading FAISS index and chunks...")
try:
    INDEX, CHUNKS = load_index_and_chunks()
    print(f"Loaded {len(CHUNKS)} chunks.")
except FileNotFoundError as e:
    print(f"ERROR: {e}")
    print("Run 'python scripts/index_data.py' first to build the index.")
    sys.exit(1)


def chat(message, history):
    """Handle a user message: retrieve context, generate answer, show sources."""
    try:
        results = retrieve(message, INDEX, CHUNKS, k=5)
        answer = generate_answer(message, results)

        # Format source citations for display
        sources_text = "\n\n---\n📚 **Sources:**\n"
        seen = set()
        for r in results:
            key = (r["source"], r["page"])
            if key not in seen:
                seen.add(key)
                sources_text += f"- **{r['source']}** — Page {r['page']} *(relevance: {r['score']:.2f})*\n"

        return answer + sources_text

    except Exception as e:
        return f"⚠️ Error: {str(e)}"


# Define the Gradio interface
demo = gr.ChatInterface(
    fn=chat,
    title="📄 Rag Regulators — Legal & AI Risk Q&A",
    description=(
        "Ask questions about **GDPR**, the **EU AI Act**, "
        "or the **NIST AI Risk Management Framework**.\n\n"
        "Sources and page numbers are cited with every answer."
    ),
    examples=[
        "What are the fines under GDPR?",
        "What makes an AI system high-risk under the EU AI Act?",
        "What are the four functions of the NIST AI RMF?",
        "How do the fines compare between the EU AI Act and GDPR?",
    ],
    theme="soft",
)

if __name__ == "__main__":
    demo.launch()
