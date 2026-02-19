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

Ask a question:

```bash
python -m app.cli ask "What is one concrete numeric result in the document?"
```

Interactive chat mode:

```bash
python -m app.cli chat --top-k 3
```

Chat test prompts (recommended demo flow):
1. `What is the population of Riverton?`
2. `Between which months does Riverton receive most rainfall?`
3. `What are the popular attractions in Riverton?`
4. `Which day are most museums closed?`
5. `Summarize River City's energy plan targets, progress, and constraints.`
6. `What budget was approved and what progress was reported in 2024?`
7. `List two program targets and two observed constraints with citations.`
8. `What infrastructure upgrades were completed and what delays were observed?`
9. `What is the mayor's personal phone number?` (should refuse)

Detailed PDF prompts (`sample_docs/Fastfood article.pdf`):
1. `What is the paper's main thesis about fast food and obesity among people of low socioeconomic status?`
2. `Summarize the two sides of the accountability debate discussed in the paper.`
3. `What economic and environmental factors are described as drivers of frequent fast-food consumption?`
4. `Why is McDonald's used as the focal example in this research, and what claim is made about its product value?`
5. `Give a structured summary with: thesis, evidence/examples, counterargument, and proposed direction for intervention, with citations.`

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

Answer mode in CLI output indicates response source:
- `openai`
- `ollama`
- `retrieved_fallback`
- `no_retrieval`
- `low_confidence`
- `injection_blocked`
- `ungrounded_rejected`
- `citation_misaligned`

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

TODO: paste video link

## Architecture

See `ARCHITECTURE.md`.

## Suggested Evaluation Prompts

See `EVAL_QUESTIONS.md`.
For sample-doc-specific prompts, also see `sample_docs/README.md`.
