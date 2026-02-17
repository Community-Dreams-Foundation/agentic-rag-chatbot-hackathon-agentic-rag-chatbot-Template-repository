from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import chromadb
from llama_index.core import Settings, SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore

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


def _build_vector_store() -> ChromaVectorStore:
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
    collection = client.get_or_create_collection(COLLECTION_NAME)
    return ChromaVectorStore(chroma_collection=collection)


def _configure_settings() -> None:
    # Deterministic local embeddings avoid external API dependency for sanity runs.
    Settings.embed_model = MockEmbedding(embed_dim=384)


def ingest_path(path: Path) -> int:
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


def _load_index() -> VectorStoreIndex:
    _configure_settings()
    vector_store = _build_vector_store()
    return VectorStoreIndex.from_vector_store(vector_store=vector_store)


def ask(question: str, top_k: int = DEFAULT_TOP_K) -> QAResult:
    index = _load_index()
    retriever = index.as_retriever(similarity_top_k=top_k)
    retrieved = retriever.retrieve(question)

    citations: list[Citation] = []
    if not retrieved:
        return QAResult(
            question=question,
            answer="I could not find this in the uploaded documents.",
            citations=[],
        )

    for node_with_score in retrieved:
        node = node_with_score.node
        source = str(node.metadata.get("file_name", "unknown"))
        locator = str(node.metadata.get("chunk_id", "chunk-unknown"))
        snippet = " ".join(node.text.strip().split())[:240]
        citations.append(Citation(source=source, locator=locator, snippet=snippet))

    answer_lines = ["Based on the retrieved context:"]
    for idx, c in enumerate(citations[:2], start=1):
        answer_lines.append(f"{idx}. {c.snippet}")

    return QAResult(question=question, answer="\n".join(answer_lines), citations=citations)


def ingest_many(paths: Iterable[Path]) -> int:
    total = 0
    for path in paths:
        total += ingest_path(path)
    return total

