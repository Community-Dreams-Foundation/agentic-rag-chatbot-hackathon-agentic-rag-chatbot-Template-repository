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
- Retrieval method: top-k vector retrieval (`similarity_top_k`, default 3)
- Answer construction:
  - retrieve relevant chunks
  - synthesize response from retrieved text only
  - attach citations from retrieved nodes
- Citation shape:
  - `source`: filename
  - `locator`: chunk id
  - `snippet`: excerpt (trimmed)
- Failure behavior:
  - if retrieval is empty, return `I could not find this in the uploaded documents.`
  - no fabricated citations are returned in this case

### 4) Memory System (Selective)
- High-signal memory definition:
  - stable user preferences and reusable org-level learnings
- Explicitly not stored:
  - raw transcript dumps
  - secrets/sensitive content
- Write decision:
  - append concise bullet with date stamp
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
  - answer synthesis is retrieval-based, not yet LLM-generated
  - no hybrid retrieval/reranker
  - no production-grade PDF metadata extraction
- Next improvements:
  - add LLM grounded generation with strict citation policy
  - add PDF page-aware parsing and richer metadata
  - add hybrid retrieval (vector + lexical) and reranking
  - add tests for retrieval-failure and citation integrity
