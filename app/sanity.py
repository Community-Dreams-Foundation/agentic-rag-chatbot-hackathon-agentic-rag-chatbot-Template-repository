from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from app.memory import MemoryWrite, write_company_memory, write_user_memory
from app.rag import ask, ingest_path


def run_sanity(output_path: Path) -> dict:
    sample_path = Path("sample_docs") / "tiny_doc.txt"
    if not sample_path.exists():
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        sample_path.write_text(
            (
                "Project Helios reduces indexing latency by 38 percent after batching.\n"
                "The system currently supports TXT and PDF ingestion.\n"
                "A known limitation is weak performance on scanned PDFs.\n"
            ),
            encoding="utf-8",
        )

    ingest_path(sample_path)
    qa_result = ask("What is one concrete numeric result in the document?")

    mem_writes: list[MemoryWrite] = []
    user_summary = "User prefers weekly summaries on Mondays."
    company_summary = "Scanned PDFs remain a recurring ingestion quality bottleneck."

    user_written = write_user_memory(user_summary, Path("USER_MEMORY.md"))
    mem_writes.append(
        MemoryWrite(
            target="USER",
            summary=user_summary if user_written else f"{user_summary} (already present)",
        )
    )

    company_written = write_company_memory(
        company_summary,
        Path("COMPANY_MEMORY.md"),
    )
    mem_writes.append(
        MemoryWrite(
            target="COMPANY",
            summary=company_summary if company_written else f"{company_summary} (already present)",
        )
    )

    payload = {
        "implemented_features": ["A", "B"],
        "qa": [
            {
                "question": qa_result.question,
                "answer": qa_result.answer,
                "citations": [asdict(c) for c in qa_result.citations],
            }
        ],
        "demo": {
            "memory_writes": [asdict(w) for w in mem_writes],
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
