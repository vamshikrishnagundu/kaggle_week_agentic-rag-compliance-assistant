# Team Rag Regulators — Kaggle Week

## Team Members

- Amruth Ganta
- Vedant Rajput
- Nithya niharika kotcherla
- rishi varma budime

## Project Description

A RAG (Retrieval-Augmented Generation) application that answers questions about **GDPR**, the **EU AI Act**, and the **NIST AI Risk Management Framework** — with source citations and a web interface.

The system:
- Chunks and embeds a corpus of legal/regulatory documents using OpenAI embeddings
- Indexes them with FAISS for fast similarity search
- Retrieves relevant context for user questions and generates grounded answers via `gpt-4o-mini`
- Cites the source document and page number for every answer
- Handles out-of-scope questions gracefully

## Getting Started

### Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/) package manager
- An OpenAI API key

### Setup

```bash
# Create and activate virtual environment
uv venv --python 3.12
source .venv/bin/activate

# Install dependencies
uv pip install openai python-dotenv tiktoken faiss-cpu numpy gradio pymupdf
```

### Configuration

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-proj-...
```

> ⚠️ Never commit your API key. `.env` is already in `.gitignore`.

### PDF Text Extraction

Place your PDF files in `data/pdfs/`, then run:

```bash
python scripts/extract.py data/pdfs -o data
```

This will produce:
- `data/corpus.json` — all extracted pages with metadata
- `data/sample.json` — first 10 pages for quick review

### Build the FAISS Index

Run this **once** to embed your corpus and build the search index:

```bash
python scripts/index_data.py
```

This creates:
- `data/my_index.faiss` — the vector index
- `data/chunks.json` — chunk metadata

> 💡 Only one teammate needs to run this. Share `my_index.faiss` and `chunks.json` with the team.

### Run the App

```bash
python app/app.py
```

Then open [http://localhost:7860](http://localhost:7860) in your browser.

### Run the Evaluation

Test the system against your evaluation questions:

```bash
python scripts/run_eval.py
```

Results are saved to `data/eval_results.json`.

### Query from the Command Line

```bash
python scripts/query_rag.py "What are the fines under GDPR?"
```

## Repository Structure

```
├── README.md
├── .gitignore
├── .env                      # ← your OpenAI API key (gitignored)
├── cost_tracker.json         # ← auto-generated API cost log
├── scripts/
│   ├── extract.py            # PDF text extraction
│   ├── index_data.py         # Chunk, embed, build FAISS index
│   ├── query_rag.py          # Retrieve + generate (core RAG logic)
│   ├── run_eval.py           # Run evaluation question set
│   ├── cost_tracker.py       # API cost tracking utility
│   └── EXTRACTION_REPORT.md  # Issues & notes from extraction
├── app/
│   └── app.py                # Gradio web interface
├── data/                     # ← gitignored
│   ├── pdfs/
│   ├── corpus.json
│   ├── chunks.json
│   ├── my_index.faiss
│   ├── questions.json
│   └── eval_results.json
```

## Budget

Team budget is **$5.00** shared across all projects. Costs are tracked automatically in `cost_tracker.json`.
