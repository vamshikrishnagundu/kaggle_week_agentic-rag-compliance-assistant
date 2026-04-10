# Team Rag Regulators — Kaggle Week

## Team Members

- Amruth Ganta
- Vedant Rajput
- Nithya niharika kotcherla
- rishi varma budime

## Project Description

*(To be filled in during the hackathon)*

## Getting Started

### Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/) package manager

### Setup

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install pymupdf
```

### PDF Text Extraction

Place your PDF files in `data/pdfs/`, then run:

```bash
python scripts/extract.py data/pdfs -o data
```

This will produce:
- `data/corpus.json` — all extracted pages with metadata
- `data/sample.json` — first 10 pages for quick review
- Corpus statistics printed to the terminal

## Repository Structure

```
├── README.md
├── .gitignore
├── scripts/
│   ├── extract.py            # PDF text extraction script
│   └── EXTRACTION_REPORT.md  # Issues & notes from extraction
├── data/                     # ← gitignored
│   ├── pdfs/
│   ├── corpus.json
│   └── sample.json
└── app/                      # ← created during the hackathon
```
