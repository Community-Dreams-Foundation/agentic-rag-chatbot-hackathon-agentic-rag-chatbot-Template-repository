[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/P5MLsfQv)
# Agentic RAG Chatbot

Python CLI chatbot implementing:
- Feature A: file-grounded RAG with citations
- Feature B: selective persistent memory in markdown

## Participant Info
- Full Name: Nishan Shetty
- Email: nishan.shetty1608@gmail.com
- GitHub Username: nishanshettyterm

## Implemented Features
- `A`: ingest local files, chunk/index in Chroma, answer with citations
- `B`: write selective memory entries to `USER_MEMORY.md` and `COMPANY_MEMORY.md` with dedupe behavior
- `C`: not implemented

## Quick Start

Use Python 3.11+.

```bash
# from repo root
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the evaluator flow:

```bash
make sanity
python scripts/verify_output.py artifacts/sanity_output.json
```

If `make` is unavailable on Windows:

```bash
python -m app.cli sanity --output artifacts/sanity_output.json
python scripts/verify_output.py artifacts/sanity_output.json
```

## CLI Usage

Ingest file or directory:

```bash
python -m app.cli ingest sample_docs/tiny_doc.txt
```

Ask a question:

```bash
python -m app.cli ask "What is one concrete numeric result in the document?"
```

## Output Contract

`make sanity` generates:
- `artifacts/sanity_output.json`

Schema is validated by `scripts/verify_output.py`.

## Video Walkthrough

TODO: paste video link

## Architecture

See `ARCHITECTURE.md`.

## Suggested Evaluation Prompts

See `EVAL_QUESTIONS.md`.
