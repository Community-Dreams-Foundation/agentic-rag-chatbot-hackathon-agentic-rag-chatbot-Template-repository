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
- `A+`: hybrid retrieval (vector + lexical rerank), low-confidence refusal, prompt-injection filtering, page-aware citation locators
- `A+`: optional LLM synthesis via OpenAI or Ollama with provider/fallback modes
- `B`: selective memory decision schema with confidence gating, sensitive-content filtering, and dedupe behavior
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

Run unit tests:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

Run final pre-submission checks:

```bash
make sanity
python scripts/verify_output.py artifacts/sanity_output.json
python -m unittest discover -s tests -p "test_*.py"
```

## CLI Usage

Ingest file or directory:

```bash
python -m app.cli ingest sample_docs/tiny_doc.txt
```

Ingestion behavior:
- Folder ingestion includes only `.txt` and `.pdf` files.
- Duplicate uploads are skipped using `(file_name, file_size_bytes)` matching.

Ask a question:

```bash
python -m app.cli ask "Between which months does Riverton receive most rainfall?"
```

Interactive chat mode:

```bash
python -m app.cli chat --top-k 3
```

Chat test prompts (recommended demo flow):
1. `Between which months does Riverton receive most rainfall?`
2. `What 5-year budget did River City council approve for the transition program?`
3. `How many municipal buildings had installed solar panels by the end of 2023?`
4. `What reduction in average outage duration was reported in 2024?`
5. `How many substations received battery storage deployment in 2024?`
6. `What is the mayor's personal phone number?` (should refuse)

Index management:

```bash
python -m app.cli index-stats
python -m app.cli docs-list --limit 200
python -m app.cli index-reset --yes
```

Memory review tools:

```bash
python -m app.cli memory-decide USER "User prefers weekly summaries on Mondays."
python -m app.cli memory-list --target USER
```

Frontend (Streamlit):

```bash
streamlit run ui/streamlit_app.py
```

Streamlit UX notes:
- Ask/Chat answers are rendered with token streaming.
- Streaming speed can be tuned in the UI with delay sliders.

Answer mode in CLI output indicates response source:
- `openai`: answer synthesized by OpenAI model from retrieved context.
- `ollama`: answer synthesized by Ollama model from retrieved context.
- `retrieved_fallback`: deterministic non-LLM answer built directly from retrieved snippets.
- `no_retrieval`: no relevant chunks were retrieved, so the system refused.
- `low_confidence`: retrieved results were below confidence threshold, so the system refused.
- `injection_blocked`: retrieved chunks looked malicious/instructional and were filtered out, so the system refused.
- `ungrounded_rejected`: LLM output contained ungrounded phrasing (for example, general-knowledge expansion), so it was rejected.
- `citation_misaligned`: LLM output citation tags were missing/invalid relative to retrieved citations, so it was rejected.

Citation rendering rules:
- Only citations actually referenced in the final answer are shown.
- Citation tags are reindexed for consistency (for example, a lone `[C2]` is remapped to `[C1]` in final display).

Chat history is stored at `artifacts/chat_history.jsonl`.
UI uploads are stored at `artifacts/uploads/`.

## Optional LLM Configuration

Default behavior is deterministic retrieval fallback (no API key required).

OpenAI mode:

```bash
# PowerShell
$env:LLM_PROVIDER="openai"
$env:OPENAI_API_KEY="your_key"
$env:OPENAI_MODEL="gpt-4o-mini"  # optional
```

Ollama mode:

```bash
# PowerShell
$env:LLM_PROVIDER="ollama"
$env:OLLAMA_MODEL="llama3.1:8b"  # optional
$env:OLLAMA_BASE_URL="http://localhost:11434"  # optional
```

## Output Contract

`make sanity` generates:
- `artifacts/sanity_output.json`

Schema is validated by `scripts/verify_output.py`.

## Video Walkthrough

https://youtu.be/9GgCvU5n-u8

## Architecture

See `ARCHITECTURE.md`.

## Suggested Evaluation Prompts

See `EVAL_QUESTIONS.md`.
For sample-doc-specific prompts, also see `sample_docs/README.md`.
