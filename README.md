# Team Rag Regulators — Kaggle Week

## Team Members

- Amruth Ganta
- Vedant Rajput
- Nithya niharika kotcherla
- rishi varma budime

## Project Description

An advanced **Multi-Agent RAG** (Retrieval-Augmented Generation) system that answers questions about **GDPR**, the **EU AI Act**, and the **NIST AI Risk Management Framework**. 

The system has evolved from a simple RAG to a sophisticated pipeline featuring:
- **Hybrid Retrieval**: Combines FAISS (semantic) and BM25 (keyword) search using Reciprocal Rank Fusion (RRF).
- **LLM Re-ranking**: Uses `gpt-4o-mini` to perform listwise re-ranking of retrieved chunks for maximum precision.
- **Multi-Agent Orchestration**: A three-agent team (Researcher, Fact-Checker, Synthesizer) that cross-references internal documents with live web data.
- **MCP Integration**: A custom Model Context Protocol (MCP) server providing the system with tools for web search, dynamic PDF ingestion, and report generation.
- **Human-in-the-Loop**: Interactive CLI for reviewing synthesized answers and dynamically updating the knowledge base.

## Advanced Features

### 1. Hybrid Search & Re-ranking
We implemented a multi-stage retrieval pipeline in `scripts/query_rag.py`:
1. **Stage 1 (Hybrid)**: Parallel search via FAISS (vector) and BM25 (BM25Okapi).
2. **Stage 2 (Fusion)**: Merging results using Reciprocal Rank Fusion (RRF).
3. **Stage 3 (LLM Re-rank)**: Top candidates are re-ordered by `gpt-4o-mini` before generation.

### 2. Multi-Agent Pipeline (`app/agents.py`)
- **Agent 1 (Internal Researcher)**: Deep dives into our indexed corpus of legal documents.
- **Agent 2 (External Fact-Checker)**: Uses the MCP server to verify internal findings against the live web (DuckDuckGo).
- **Agent 3 (Synthesizer)**: Merges internal and external knowledge into a grounded, comprehensive response.

### 3. MCP Server & Tools (`app/mcp_server.py`)
Our custom MCP server exposes several high-impact tools:
- `search_web`: Live search via DuckDuckGo.
- `load_pdf_to_database`: On-the-fly PDF extraction and chunking for the RAG system.
- `create_markdown_report`: Automated report generation.
- `add_to_database`: Direct injection of new facts into the retrieval queue.

### 4. End-to-End Signal Bot (`app/signal_bot.py`)
We integrated the Multi-Agent RAG pipeline into a live **Signal Messenger Bot**:
- **Native Implementation**: Runs securely without Docker or REST wrappers using `signal-cli` directly via polling. 
- **Agentic Toggles**: Users can text `/agentic on` (enables Web Search + Fact Checking) or `/agentic off` (fast local corpus only).
- **Automated Routing**: Automatically intercepts messages, searches vectors, queries the MCP server, and sends final synthesized responses right to the user's phone.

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
uv pip install openai python-dotenv tiktoken faiss-cpu numpy gradio pymupdf rank_bm25 fastmcp duckduckgo_search
```

### Configuration

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-proj-...
```

## Running the Advanced System

The advanced system requires two terminals:

### Terminal 1: Start the MCP Server
```bash
fastmcp run app/mcp_server.py:mcp --transport http --port 8000
```

### Terminal 2: Run the Multi-Agent CLI
```bash
python app/main.py
```

### (Optional) Run the Web UI
For the original single-agent web experience:
```bash
python app/app.py
```

## Repository Structure

```
├── README.md
├── .gitignore
├── .env                      # ← your OpenAI API key
├── cost_tracker.json         # ← auto-generated API cost log
├── app/
│   ├── main.py               # Interactive Multi-Agent CLI (Entry Point)
│   ├── agents.py             # Agent definitions (Researcher, Fact-Checker, Synthesizer)
│   ├── mcp_server.py         # Custom MCP server with search & ingestion tools
│   └── app.py                # Gradio web interface
├── scripts/
│   ├── query_rag.py          # Core RAG logic (Hybrid Search + RRF + Re-ranking)
│   ├── index_data.py         # Vector index construction
│   ├── extract.py            # PDF text extraction & chunking
│   ├── eval_runner.py        # Advanced evaluation runner
│   ├── cost_tracker.py       # API cost tracking utility
│   └── EXTRACTION_REPORT.md  # Extraction logs
├── data/
│   ├── pdfs/                 # Source documents
│   ├── my_index.faiss        # Vector database
│   ├── chunks.json           # Chunk metadata
│   └── live_facts.json       # Dynamic facts queue for re-indexing
```

## Budget

Team budget is **$5.00**. Current expenditure is logged in `cost_tracker.json`. Use of `gpt-4o-mini` for re-ranking and synthesis keeps operations cost-effective.
