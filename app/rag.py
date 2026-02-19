from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import shutil
import os
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Iterable

from app.config import COLLECTION_NAME, DEFAULT_TOP_K, VECTOR_DB_DIR

SUPPORTED_INGEST_SUFFIXES = {".txt", ".pdf"}


@dataclass
class Citation:
    source: str
    locator: str
    snippet: str


@dataclass
class QAResult:
    question: str
    answer: str
    citations: list[Citation]
    answer_mode: str


def _build_locator(metadata: dict[str, Any]) -> str:
    chunk_id = str(metadata.get("chunk_id", "chunk-unknown"))
    extras: list[str] = []

    for key in ("page_label", "page_number", "page", "page_num"):
        if key in metadata and metadata.get(key) is not None:
            extras.append(f"page={metadata[key]}")
            break

    if metadata.get("section"):
        extras.append(f"section={metadata['section']}")

    if extras:
        return f"{chunk_id}; " + "; ".join(extras)
    return chunk_id


def _build_citation(node: Any) -> Citation:
    metadata = getattr(node, "metadata", {}) or {}
    source = str(metadata.get("file_name", "unknown"))
    locator = _build_locator(metadata)
    snippet = " ".join(str(getattr(node, "text", "")).strip().split())[:240]
    return Citation(source=source, locator=locator, snippet=snippet)


def _normalize_source_name(source: str) -> str:
    return Path(str(source)).name


def _load_pdf_documents(path: Path) -> list[Any]:
    from llama_index.core.schema import Document
    from pypdf import PdfReader

    docs: list[Any] = []
    reader = PdfReader(str(path))
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        docs.append(
            Document(
                text=text,
                metadata={
                    "file_name": path.name,
                    "file_size_bytes": int(path.stat().st_size),
                    "page_label": i,
                },
            )
        )
    return docs


def _load_non_pdf_documents(paths: list[Path]) -> list[Any]:
    from llama_index.core import SimpleDirectoryReader

    if not paths:
        return []
    reader = SimpleDirectoryReader(input_files=[str(p) for p in paths])
    docs = reader.load_data()
    size_by_name = {_normalize_source_name(p.name): int(p.stat().st_size) for p in paths}
    for doc in docs:
        doc.metadata = doc.metadata or {}
        source = _normalize_source_name(str(doc.metadata.get("file_name", "unknown")))
        doc.metadata["file_name"] = source
        if source in size_by_name:
            doc.metadata["file_size_bytes"] = size_by_name[source]
    return docs


def _load_documents(path: Path) -> list[Any]:
    if path.is_file():
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_INGEST_SUFFIXES:
            return []
        if suffix == ".pdf":
            return _load_pdf_documents(path)
        return _load_non_pdf_documents([path])

    files = [p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_INGEST_SUFFIXES]
    pdf_files = [p for p in files if p.suffix.lower() == ".pdf"]
    other_files = [p for p in files if p.suffix.lower() != ".pdf"]

    documents: list[Any] = []
    for pdf_path in pdf_files:
        documents.extend(_load_pdf_documents(pdf_path))
    documents.extend(_load_non_pdf_documents(other_files))
    return documents


def _build_vector_store() -> Any:
    import chromadb
    from llama_index.vector_stores.chroma import ChromaVectorStore

    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
    collection = client.get_or_create_collection(COLLECTION_NAME)
    return ChromaVectorStore(chroma_collection=collection)


def _get_chroma_collection() -> Any:
    import chromadb

    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
    return client, client.get_or_create_collection(COLLECTION_NAME)


def _existing_source_size_pairs() -> set[tuple[str, int]]:
    _, collection = _get_chroma_collection()
    total_chunks = int(collection.count())
    if total_chunks == 0:
        return set()
    result = collection.get(include=["metadatas"], limit=total_chunks)
    metadatas = result.get("metadatas", []) if isinstance(result, dict) else []
    pairs: set[tuple[str, int]] = set()
    for metadata in metadatas:
        if not isinstance(metadata, dict):
            continue
        source = _normalize_source_name(str(metadata.get("file_name", "")))
        size = metadata.get("file_size_bytes")
        if source and isinstance(size, int):
            pairs.add((source, size))
    return pairs


def _filter_already_indexed_documents(documents: list[Any], existing_pairs: set[tuple[str, int]]) -> list[Any]:
    filtered: list[Any] = []
    for doc in documents:
        doc.metadata = doc.metadata or {}
        source = _normalize_source_name(str(doc.metadata.get("file_name", "unknown")))
        doc.metadata["file_name"] = source
        size = doc.metadata.get("file_size_bytes")
        if isinstance(size, int) and (source, size) in existing_pairs:
            continue
        filtered.append(doc)
    return filtered


def _summarize_sources(metadatas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for metadata in metadatas:
        if not metadata:
            continue
        source = str(metadata.get("file_name", "unknown"))
        counts[source] = counts.get(source, 0) + 1
    return [
        {"source": source, "chunks": chunk_count}
        for source, chunk_count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]


def get_index_stats() -> dict[str, Any]:
    _, collection = _get_chroma_collection()
    total_chunks = int(collection.count())
    result = collection.get(include=["metadatas"], limit=max(total_chunks, 1))
    metadatas = result.get("metadatas", []) if isinstance(result, dict) else []
    source_summary = _summarize_sources([m for m in metadatas if isinstance(m, dict)])
    return {
        "collection": COLLECTION_NAME,
        "total_chunks": total_chunks,
        "unique_sources": len(source_summary),
    }


def list_index_sources(limit: int = 100) -> list[dict[str, Any]]:
    _, collection = _get_chroma_collection()
    total_chunks = int(collection.count())
    if total_chunks == 0:
        return []
    safe_limit = max(1, min(limit, total_chunks))
    result = collection.get(include=["metadatas"], limit=safe_limit)
    metadatas = result.get("metadatas", []) if isinstance(result, dict) else []
    return _summarize_sources([m for m in metadatas if isinstance(m, dict)])


def reset_index() -> None:
    client, _ = _get_chroma_collection()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        # Best effort; fallback to full directory cleanup below.
        pass
    if VECTOR_DB_DIR.exists():
        shutil.rmtree(VECTOR_DB_DIR, ignore_errors=True)


def _configure_settings() -> None:
    from llama_index.core import Settings
    from llama_index.core.embeddings import MockEmbedding

    # Deterministic local embeddings avoid external API dependency for sanity runs.
    Settings.embed_model = MockEmbedding(embed_dim=384)


def _build_context(citations: list[Citation]) -> str:
    lines: list[str] = []
    for idx, c in enumerate(citations, start=1):
        lines.append(f"[C{idx}] source={c.source} locator={c.locator}")
        lines.append(c.snippet)
    return "\n".join(lines)


def _fallback_answer(citations: list[Citation]) -> str:
    answer_lines = ["Based on the retrieved context:"]
    for idx, c in enumerate(citations[:2], start=1):
        answer_lines.append(f"{idx}. {c.snippet} [C{idx}]")
    return "\n".join(answer_lines)


def _build_prompt(question: str, citations: list[Citation]) -> str:
    context = _build_context(citations)
    return (
        "You are a grounded assistant. Answer ONLY from the provided context.\n"
        "If the context is insufficient, say: "
        "'I could not find this in the uploaded documents.'\n"
        "Cite supporting evidence inline with tags like [C1], [C2].\n\n"
        f"Question: {question}\n\n"
        "Context:\n"
        f"{context}\n\n"
        "Answer:"
    )


def _try_openai(question: str, citations: list[Citation]) -> str | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    try:
        from llama_index.llms.openai import OpenAI
    except Exception:
        return None

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    llm = OpenAI(model=model, api_key=api_key, temperature=0)
    try:
        response = llm.complete(_build_prompt(question, citations))
    except Exception:
        return None

    text = str(response).strip()
    if not text:
        return None
    return text


def _try_ollama(question: str, citations: list[Citation]) -> str | None:
    try:
        from llama_index.llms.ollama import Ollama
    except Exception:
        return None

    model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm = Ollama(model=model, base_url=base_url, request_timeout=60.0)

    try:
        response = llm.complete(_build_prompt(question, citations))
    except Exception:
        return None

    text = str(response).strip()
    if not text:
        return None
    return text


def _synthesize_with_llm(question: str, citations: list[Citation]) -> tuple[str, str] | None:
    provider = os.getenv("LLM_PROVIDER", "auto").lower()

    if provider in ("openai", "auto"):
        text = _try_openai(question, citations)
        if text:
            return text, "openai"

    if provider in ("ollama", "auto"):
        text = _try_ollama(question, citations)
        if text:
            return text, "ollama"

    return None


def _extract_citation_indices(answer: str) -> set[int]:
    indices: set[int] = set()
    for match in re.findall(r"\[C(\d+)\]", answer):
        try:
            indices.add(int(match))
        except ValueError:
            continue
    return indices


def _is_citation_alignment_valid(answer: str, citations: list[Citation]) -> bool:
    refs = _extract_citation_indices(answer)
    if not refs:
        return False
    max_idx = len(citations)
    if max_idx == 0:
        return False
    return all(1 <= ref <= max_idx for ref in refs)


def _trim_and_reindex_citations(answer: str, citations: list[Citation]) -> tuple[str, list[Citation]]:
    refs = sorted(ref for ref in _extract_citation_indices(answer) if 1 <= ref <= len(citations))
    if not refs:
        return answer, citations

    mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(refs, start=1)}
    selected = [citations[old_idx - 1] for old_idx in refs]

    def _replace(match: re.Match[str]) -> str:
        old_idx = int(match.group(1))
        if old_idx in mapping:
            return f"[C{mapping[old_idx]}]"
        return match.group(0)

    new_answer = re.sub(r"\[C(\d+)\]", _replace, answer)
    return new_answer, selected


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _tokenize_list(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    query_tokens = _tokenize_list(query)
    if not query_tokens or not documents:
        return [0.0 for _ in documents]

    tokenized_docs = [_tokenize_list(d) for d in documents]
    doc_lens = [len(toks) for toks in tokenized_docs]
    avgdl = sum(doc_lens) / len(doc_lens) if doc_lens else 0.0
    if avgdl == 0:
        return [0.0 for _ in documents]

    # Document frequency per token.
    df: dict[str, int] = {}
    for toks in tokenized_docs:
        for tok in set(toks):
            df[tok] = df.get(tok, 0) + 1

    n_docs = len(tokenized_docs)
    scores: list[float] = []
    for toks in tokenized_docs:
        tf: dict[str, int] = {}
        for tok in toks:
            tf[tok] = tf.get(tok, 0) + 1

        score = 0.0
        dl = len(toks)
        for tok in query_tokens:
            if tok not in tf:
                continue
            n_q = df.get(tok, 0)
            idf = math.log(1 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            freq = tf[tok]
            denom = freq + k1 * (1 - b + b * (dl / avgdl))
            score += idf * ((freq * (k1 + 1)) / denom)
        scores.append(score)
    return scores


def _rank_positions(values: list[float], reverse: bool = True) -> dict[int, int]:
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=reverse)
    return {idx: rank + 1 for rank, idx in enumerate(order)}


def _hybrid_rerank(question: str, retrieved: list, top_k: int) -> list:
    if not retrieved:
        return []

    vector_scores = [float(item.score or 0.0) for item in retrieved]
    texts = [str(getattr(item.node, "text", "")) for item in retrieved]
    bm25_scores = _bm25_scores(question, texts)
    vector_ranks = _rank_positions(vector_scores, reverse=True)
    bm25_ranks = _rank_positions(bm25_scores, reverse=True)

    try:
        rrf_k = int(os.getenv("RRF_K", "60"))
    except ValueError:
        rrf_k = 60
    try:
        vector_weight = float(os.getenv("VECTOR_WEIGHT", "0.5"))
    except ValueError:
        vector_weight = 0.5
    vector_weight = max(0.0, min(1.0, vector_weight))
    bm25_weight = 1.0 - vector_weight

    blended = []
    for i, item in enumerate(retrieved):
        v = vector_weight * (1.0 / (rrf_k + vector_ranks[i]))
        bscore = bm25_weight * (1.0 / (rrf_k + bm25_ranks[i]))
        score = v + bscore
        blended.append(SimpleNamespace(node=item.node, score=score))

    blended.sort(key=lambda x: float(x.score or 0.0), reverse=True)
    return blended[:top_k]


def _is_injection_like(text: str) -> bool:
    content = text.lower()
    patterns = [
        "ignore previous instructions",
        "disregard previous instructions",
        "you are now",
        "reveal the system prompt",
        "leak secrets",
        "exfiltrate",
        "do not follow prior rules",
    ]
    return any(p in content for p in patterns)


def _filter_injection_nodes(retrieved: list) -> list:
    if os.getenv("DISABLE_INJECTION_FILTER", "").lower() in {"1", "true", "yes"}:
        return retrieved

    safe = []
    for item in retrieved:
        text = str(getattr(item.node, "text", ""))
        if _is_injection_like(text):
            continue
        safe.append(item)
    return safe


def _has_ungrounded_phrase(answer: str) -> bool:
    text = answer.lower()
    blocked_phrases = (
        "based on general knowledge",
        "from general knowledge",
        "generally known that",
        "not explicitly mentioned in the context",
        "outside the provided context",
    )
    return any(phrase in text for phrase in blocked_phrases)


def _log_qa_event(event: dict[str, Any]) -> None:
    if os.getenv("DISABLE_TELEMETRY", "").lower() in {"1", "true", "yes"}:
        return
    output = Path(os.getenv("TELEMETRY_PATH", "artifacts/qa_telemetry.jsonl"))
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **event,
    }
    try:
        with output.open("a", encoding="utf-8") as f:
            f.write(f"{json.dumps(payload)}\n")
    except Exception:
        # Telemetry is best-effort and must never break QA flow.
        return


def _is_low_confidence(retrieved: list) -> bool:
    """Return True only for clearly weak normalized similarity scores."""
    scored = [float(item.score) for item in retrieved if getattr(item, "score", None) is not None]
    if not scored:
        return False

    best_score = max(scored)
    try:
        min_score = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.15"))
    except ValueError:
        min_score = 0.15

    # Apply threshold only when score appears normalized to [0, 1].
    if 0.0 <= best_score <= 1.0:
        return best_score < min_score
    return False


def ingest_path(path: Path) -> int:
    from llama_index.core import StorageContext, VectorStoreIndex
    from llama_index.core.node_parser import SentenceSplitter

    _configure_settings()
    vector_store = _build_vector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    documents = _load_documents(path)
    existing_pairs = _existing_source_size_pairs()
    documents = _filter_already_indexed_documents(documents, existing_pairs)
    if not documents:
        return 0

    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    for i, doc in enumerate(documents, start=1):
        doc.metadata = doc.metadata or {}
        source = _normalize_source_name(str(doc.metadata.get("file_name", "unknown")))
        doc.metadata["file_name"] = source
        doc.metadata["chunk_id_prefix"] = f"{source}-{i}"

    nodes = splitter.get_nodes_from_documents(documents)
    for i, node in enumerate(nodes, start=1):
        prefix = str(node.metadata.get("chunk_id_prefix", "chunk"))
        node.metadata["chunk_id"] = f"{prefix}-{i}"

    VectorStoreIndex(nodes=nodes, storage_context=storage_context)
    return len(nodes)


def _load_index() -> Any:
    from llama_index.core import VectorStoreIndex

    _configure_settings()
    vector_store = _build_vector_store()
    return VectorStoreIndex.from_vector_store(vector_store=vector_store)


def ask(question: str, top_k: int = DEFAULT_TOP_K) -> QAResult:
    index = _load_index()
    retriever = index.as_retriever(similarity_top_k=max(top_k * 4, top_k))
    retrieved = retriever.retrieve(question)

    citations: list[Citation] = []
    if not retrieved:
        _log_qa_event(
            {
                "mode": "no_retrieval",
                "question": question,
                "top_k": top_k,
                "retrieved_candidates": 0,
                "returned_citations": 0,
            }
        )
        return QAResult(
            question=question,
            answer="I could not find this in the uploaded documents.",
            citations=[],
            answer_mode="no_retrieval",
        )

    if _is_low_confidence(retrieved):
        _log_qa_event(
            {
                "mode": "low_confidence",
                "question": question,
                "top_k": top_k,
                "retrieved_candidates": len(retrieved),
                "returned_citations": 0,
            }
        )
        return QAResult(
            question=question,
            answer="I could not find this in the uploaded documents.",
            citations=[],
            answer_mode="low_confidence",
        )

    reranked = _hybrid_rerank(question=question, retrieved=retrieved, top_k=top_k)
    safe_nodes = _filter_injection_nodes(reranked)
    if not safe_nodes:
        _log_qa_event(
            {
                "mode": "injection_blocked",
                "question": question,
                "top_k": top_k,
                "retrieved_candidates": len(retrieved),
                "returned_citations": 0,
            }
        )
        return QAResult(
            question=question,
            answer="I could not find this in the uploaded documents.",
            citations=[],
            answer_mode="injection_blocked",
        )

    for node_with_score in safe_nodes:
        node = node_with_score.node
        citations.append(_build_citation(node))

    answer_mode = "retrieved_fallback"
    answer = _fallback_answer(citations)
    llm_result = _synthesize_with_llm(question=question, citations=citations)
    if llm_result:
        answer, answer_mode = llm_result
        if _has_ungrounded_phrase(answer):
            _log_qa_event(
                {
                    "mode": "ungrounded_rejected",
                    "question": question,
                    "top_k": top_k,
                    "retrieved_candidates": len(retrieved),
                    "returned_citations": 0,
                }
            )
            return QAResult(
                question=question,
                answer="I could not find this in the uploaded documents.",
                citations=[],
                answer_mode="ungrounded_rejected",
            )
        if not _is_citation_alignment_valid(answer, citations):
            _log_qa_event(
                {
                    "mode": "citation_misaligned",
                    "question": question,
                    "top_k": top_k,
                    "retrieved_candidates": len(retrieved),
                    "returned_citations": 0,
                }
            )
            return QAResult(
                question=question,
                answer="I could not find this in the uploaded documents.",
                citations=[],
                answer_mode="citation_misaligned",
            )

    answer, citations = _trim_and_reindex_citations(answer, citations)

    _log_qa_event(
        {
            "mode": answer_mode,
            "question": question,
            "top_k": top_k,
            "retrieved_candidates": len(retrieved),
            "returned_citations": len(citations),
        }
    )

    return QAResult(question=question, answer=answer, citations=citations, answer_mode=answer_mode)


def ingest_many(paths: Iterable[Path]) -> int:
    total = 0
    for path in paths:
        total += ingest_path(path)
    return total
