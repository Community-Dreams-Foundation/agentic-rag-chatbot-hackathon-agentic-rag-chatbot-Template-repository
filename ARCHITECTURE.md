# Architecture Overview

## Goal
Provide a brief, readable overview of how your chatbot works:

**Ingestion**: Users upload files (PDF, HTML, TXT, DOCX) or provide URLs. Documents are parsed using specialized libraries (pdfplumber for PDFs, BeautifulSoup for HTML) and split into semantically coherent chunks using section-aware and semantic boundary detection.

**Indexing**: Chunks are embedded using Ollama's `nomic-embed-text` model and stored in ChromaDB (local vector database). A knowledge graph is built from entities and relationships extracted from documents. BM25 lexical index is created for hybrid retrieval.

**Retrieval + Grounding**: Queries use hybrid retrieval (BM25 + embeddings) combined with knowledge graph traversal. Results are reranked using a cross-encoder model. Top-k documents are passed to the LLM (Ollama `llama3:8b`) with context to generate grounded answers. Citations include source, locator (page/chunk), and snippet.

**Memory Writing**: LLM extracts high-signal facts (user preferences, roles, organizational patterns) from conversations. Facts are selectively written to `USER_MEMORY.md` (user-specific) or `COMPANY_MEMORY.md` (org-wide) using a decision structure `{should_write, target, summary, confidence}`. Deduplication prevents repeats.

Keep this short (1–2 pages).

---

## High-Level Flow

### 1) Ingestion (Upload → Parse → Chunk)
- **Supported inputs**: PDF, HTML, TXT, DOCX files, and HTTP/HTTPS URLs
- **Parsing approach**: 
  - PDF: `pdfplumber` (high accuracy, preserves page structure)
  - HTML: `BeautifulSoup` with script/style removal, text extraction
  - TXT: Direct file reading
  - DOCX: `python-docx` library
  - URLs: HTTP fetch + HTML parsing
- **Chunking strategy**: Smart chunking with two modes:
  - **Section-aware**: Detects document sections/headings and preserves boundaries
  - **Semantic boundaries**: Uses embedding similarity to find optimal split points
  - Default: 1000 chars with 200 char overlap, but respects semantic/section boundaries
- **Metadata captured per chunk**:
  - `source`: filename or URL
  - `filename`: original filename
  - `page`: page number (for PDFs)
  - `chunk_id`: unique identifier
  - `file_type`: pdf/html/txt/docx
  - `url`: original URL (if from URL input)

### 2) Indexing / Storage
- **Vector store choice**: ChromaDB (local-first, persistent, efficient)
- **Persistence**: Local SQLite database at `./chroma_db/`, persists across sessions
- **Embeddings**: Ollama `nomic-embed-text` model (768 dimensions) via API calls
- **Optional lexical index (BM25)**: Yes, implemented using `rank_bm25` library
  - BM25 index built from all document chunks for lexical search
  - Used in hybrid retrieval (combined with embeddings via reciprocal rank fusion)
- **Knowledge Graph**: NetworkX-based graph storing:
  - Entities extracted from documents (via LLM)
  - Relationships between entities
  - Document-chunk associations
  - Persisted as `knowledge_graph.pkl`

### 3) Retrieval + Grounded Answering
- **Retrieval method**: Multi-stage hybrid approach:
  1. **Initial candidates**: Vector similarity search (k=20) with optional metadata filters
  2. **Hybrid retrieval**: Combines BM25 (lexical) + embeddings (semantic) using reciprocal rank fusion (RRF), alpha=0.6 (favors embeddings)
  3. **Knowledge graph**: If entities found in query, retrieves related documents via graph traversal
  4. **Reranking**: Cross-encoder model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reranks top candidates
  5. **Final top-k**: Returns top 4 documents (configurable via `RERANK_TOP_K`)
- **How citations are built**:
  - Extracted from retrieved documents after reranking
  - **Citation includes**: 
    - `source`: filename or URL
    - `locator`: page number and/or chunk_id (e.g., "page 5, chunk 2")
    - `snippet`: First 200 characters of relevant document content
  - Citations only shown when documents are actually used (filtered for conversational queries)
- **Failure behavior**:
  - Empty retrieval: Returns "I couldn't find relevant information in the uploaded documents"
  - Conversational queries (e.g., "Hi", "How are you"): Skips retrieval, answers conversationally, no citations
  - Low confidence: Reranking naturally surfaces most relevant documents

### 4) Memory System (Selective)
- **What counts as "high-signal" memory**:
  - **USER_MEMORY.md**: User preferences (formatting, explanation style, communication frequency), user role/context (job title, domain expertise, responsibilities)
  - **COMPANY_MEMORY.md**: 
    - Organizational patterns (workflow bottlenecks, cross-team interactions, reusable insights)
    - Company-wide learnings (technical patterns, process improvements, domain knowledge shared across teams)
  - Must have `confidence > 0.7` and `should_write: true` from LLM extraction
- **What you explicitly do NOT store**:
  - Raw conversation transcripts
  - Secrets, passwords, or sensitive data
  - Temporary or context-specific information
  - Questions without answers
  - Greeting preferences or "no specific question" states
  - One-off reactions or obvious chat behavior
- **How you decide when to write**:
  - LLM analyzes conversation history (last 4 messages + current query/answer)
  - Extracts facts using decision structure: `{should_write, target, summary, confidence}`
  - Only writes if `should_write: true` AND `confidence > 0.7`
  - Deduplication: Skips if summary already exists in memory file
  - Filters: Blocks entries containing "greeting" or "no specific question"
- **Format written to**:
  - `USER_MEMORY.md`: User-specific facts (preferences, role, context)
  - `COMPANY_MEMORY.md`: Org-wide learnings (workflows, patterns, bottlenecks)
  - Format: `- **YYYY-MM-DD HH:MM:SS**: {summary} (confidence: X.XX)`
---

## Tradeoffs & Next Steps

### Why this design?

**Hybrid LangGraph + LangChain approach**: LangGraph provides state management and conditional routing (essential for memory and future tool calling), while LangChain offers robust RAG building blocks (document loaders, text splitters, vector stores).

**ChromaDB over FAISS**: Local-first persistence, easier metadata filtering, and simpler deployment. Tradeoff: Slightly slower than in-memory FAISS, but acceptable for this use case.

**Ollama for LLM/Embeddings**: Free, local, no API keys needed. Tradeoff: Requires local setup, but ensures privacy and no usage limits.

**Hybrid retrieval (BM25 + embeddings)**: Combines lexical precision (BM25) with semantic understanding (embeddings). RRF fusion balances both effectively.

**Smart chunking**: Section-aware + semantic boundaries preserve document structure while ensuring chunks are semantically coherent. Tradeoff: More computation, but significantly better retrieval quality.

**Knowledge graph**: Adds entity-level understanding, enabling relationship-based retrieval. Tradeoff: Requires entity extraction (LLM calls), but provides richer context.

### What you would improve with more time:

1. **Session management**: Multi-user support with isolated memory per session
2. **Advanced reranking**: Fine-tune cross-encoder on domain-specific data
3. **Error handling**: More graceful degradation when components fail
4. **Testing**: Comprehensive test suite for all components
5. **Performance**: Caching, batch processing, and optimization for large document sets