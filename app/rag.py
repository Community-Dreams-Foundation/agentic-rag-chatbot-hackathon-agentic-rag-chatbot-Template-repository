from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Iterable

from app.config import COLLECTION_NAME, DEFAULT_TOP_K, VECTOR_DB_DIR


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


def _build_vector_store() -> Any:
    import chromadb
    from llama_index.vector_stores.chroma import ChromaVectorStore

    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
    collection = client.get_or_create_collection(COLLECTION_NAME)
    return ChromaVectorStore(chroma_collection=collection)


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
        answer_lines.append(f"{idx}. {c.snippet}")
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


def _normalize_scores(values: list[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high == low:
        return [1.0 for _ in values]
    return [(v - low) / (high - low) for v in values]


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _lexical_overlap_score(question: str, text: str) -> float:
    q_tokens = _tokenize(question)
    if not q_tokens:
        return 0.0
    d_tokens = _tokenize(text)
    if not d_tokens:
        return 0.0
    overlap = q_tokens.intersection(d_tokens)
    return len(overlap) / len(q_tokens)


def _hybrid_rerank(question: str, retrieved: list, top_k: int) -> list:
    if not retrieved:
        return []

    vector_scores = [float(item.score or 0.0) for item in retrieved]
    lexical_scores = [_lexical_overlap_score(question, str(getattr(item.node, "text", ""))) for item in retrieved]
    vector_norm = _normalize_scores(vector_scores)
    lexical_norm = _normalize_scores(lexical_scores)

    try:
        vector_weight = float(os.getenv("VECTOR_WEIGHT", "0.65"))
    except ValueError:
        vector_weight = 0.65
    vector_weight = max(0.0, min(1.0, vector_weight))
    lexical_weight = 1.0 - vector_weight

    blended = []
    for item, v_score, l_score in zip(retrieved, vector_norm, lexical_norm):
        score = (vector_weight * v_score) + (lexical_weight * l_score)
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
    from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
    from llama_index.core.node_parser import SentenceSplitter

    _configure_settings()
    vector_store = _build_vector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    input_files: list[str] | None = None
    input_dir: str | None = None
    if path.is_file():
        input_files = [str(path)]
    else:
        input_dir = str(path)

    reader = SimpleDirectoryReader(input_dir=input_dir, input_files=input_files)
    documents = reader.load_data()
    if not documents:
        return 0

    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    for i, doc in enumerate(documents, start=1):
        doc.metadata = doc.metadata or {}
        source = str(doc.metadata.get("file_name", "unknown"))
        doc.metadata["chunk_id_prefix"] = f"{Path(source).name}-{i}"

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
        return QAResult(
            question=question,
            answer="I could not find this in the uploaded documents.",
            citations=[],
            answer_mode="no_retrieval",
        )

    if _is_low_confidence(retrieved):
        return QAResult(
            question=question,
            answer="I could not find this in the uploaded documents.",
            citations=[],
            answer_mode="low_confidence",
        )

    reranked = _hybrid_rerank(question=question, retrieved=retrieved, top_k=top_k)
    safe_nodes = _filter_injection_nodes(reranked)
    if not safe_nodes:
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

    return QAResult(question=question, answer=answer, citations=citations, answer_mode=answer_mode)


def ingest_many(paths: Iterable[Path]) -> int:
    total = 0
    for path in paths:
        total += ingest_path(path)
    return total
