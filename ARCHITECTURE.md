# Architecture Overview

## Goal
Deliver a minimal, reproducible CLI chatbot that demonstrates:
- file ingestion and indexing
- retrieval with explicit citations
- selective memory persistence
- judge-friendly end-to-end sanity output

## High-Level Flow

### 1) Ingestion (Upload -> Parse -> Chunk)
- Supported inputs: local files and directories (currently tested with `.txt`)
- Parsing approach: `SimpleDirectoryReader` from LlamaIndex
- Chunking strategy: `SentenceSplitter(chunk_size=512, chunk_overlap=50)`
- Metadata captured per chunk:
  - `file_name` from loader metadata
  - synthetic `chunk_id` (format: `<source>-<doc_idx>-<node_idx>`)

### 2) Indexing / Storage
- Vector store: Chroma via `llama-index-vector-stores-chroma`
- Persistence: local disk at `vector_store/chroma`
- Collection name: `rag_docs`
- Embeddings: `MockEmbedding(embed_dim=384)` for deterministic local runs without external keys

### 3) Retrieval + Grounded Answering
- Retrieval method:
  - fetch expanded candidate set from vector retrieval (`top_k * 4`)
  - hybrid rerank using weighted vector score + lexical overlap
  - configurable weight: `VECTOR_WEIGHT` (default `0.65`)
- Answer construction:
  - retrieve relevant chunks
  - apply prompt-injection filtering on retrieved text
  - synthesize response from retrieved text only
  - attach citations from retrieved nodes
- Citation shape:
  - `source`: filename
  - `locator`: chunk id + optional page/section metadata
  - `snippet`: excerpt (trimmed)
- Failure behavior:
  - `no_retrieval`: retrieval empty
  - `low_confidence`: best score below `RETRIEVAL_MIN_SCORE`
  - `injection_blocked`: all candidate chunks filtered as malicious
  - all refusal paths return `I could not find this in the uploaded documents.` and no citations
- LLM provider behavior:
  - optional synthesis via OpenAI or Ollama
  - provider selected with `LLM_PROVIDER` (`openai`, `ollama`, `auto`)
  - safe fallback to deterministic retrieval answer when LLM unavailable

### 4) Memory System (Selective)
- High-signal memory definition:
  - stable user preferences and reusable org-level learnings
- Explicitly not stored:
  - raw transcript dumps
  - secrets/sensitive content
- Write decision:
  - use decision schema: `{should_write, target, summary, confidence, reason}`
  - confidence-threshold gate via `MEMORY_MIN_CONFIDENCE`
  - reject sensitive content (keywords + basic email/phone/SSN patterns)
  - append concise bullet with date stamp only if `should_write` is true
  - dedupe based on existing content match
- Output targets:
  - `USER_MEMORY.md`
  - `COMPANY_MEMORY.md`

### 5) Sanity / Evaluation Flow
- `make sanity` runs: `python -m app.cli sanity --output artifacts/sanity_output.json`
- Sanity command executes:
  - ingest sample doc
  - run QA with citations
  - write/select memory entries
  - emit evaluator JSON with keys: `implemented_features`, `qa`, `demo`
- Validator: `scripts/verify_output.py`

## Tradeoffs & Next Steps
- Why this design:
  - prioritizes fast setup, deterministic local execution, and evaluator compatibility
- Current limitations:
  - hybrid lexical component is simple overlap scoring (not full BM25)
  - prompt-injection detection is pattern-based and conservative
  - PDF parsing is supported through loader path but page metadata depends on parser behavior
- Next improvements:
  - add BM25 + learned reranker for stronger retrieval quality
  - add stronger prompt-injection classifier/heuristics
  - expand evaluation harness with expected-citation regression checks
  - add optional web UI over existing CLI/backend modules
