from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import typer

from app.memory import decide_memory_write, read_memory_entries
from app.rag import ask, get_index_stats, ingest_path, list_index_sources, reset_index
from app.sanity import run_sanity

app = typer.Typer(help="Agentic RAG chatbot CLI")


def _append_chat_history(event: dict) -> None:
    output = Path("artifacts/chat_history.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as f:
        f.write(f"{json.dumps(event)}\n")


@app.command()
def ingest(path: str) -> None:
    """Ingest a file or directory into the vector store."""
    target = Path(path)
    if not target.exists():
        raise typer.BadParameter(f"Path does not exist: {path}")

    ingested_chunks = ingest_path(target)
    typer.echo(f"Ingested chunks: {ingested_chunks}")


@app.command("ask")
def ask_cmd(
    question: str = typer.Argument(..., help="Question to ask"),
    top_k: int = typer.Option(3, help="Number of chunks to retrieve"),
) -> None:
    """Query the indexed content and print grounded answer with citations."""
    result = ask(question=question, top_k=top_k)
    typer.echo(f"Answer mode: {result.answer_mode}")
    typer.echo(result.answer)
    if not result.citations:
        typer.echo("Citations: none")
        return

    typer.echo("Citations:")
    for idx, c in enumerate(result.citations, start=1):
        typer.echo(f"- [C{idx}] source={c.source} locator={c.locator} snippet={c.snippet}")


@app.command("index-stats")
def index_stats_cmd() -> None:
    """Show vector index statistics."""
    stats = get_index_stats()
    typer.echo(json.dumps(stats, indent=2))


@app.command("docs-list")
def docs_list_cmd(limit: int = typer.Option(100, help="Maximum source metadata rows to inspect")) -> None:
    """List indexed document sources and chunk counts."""
    rows = list_index_sources(limit=limit)
    if not rows:
        typer.echo("No indexed sources found.")
        return
    typer.echo("Indexed sources:")
    for row in rows:
        typer.echo(f"- source={row['source']} chunks={row['chunks']}")


@app.command("index-reset")
def index_reset_cmd(yes: bool = typer.Option(False, "--yes", help="Confirm index reset")) -> None:
    """Delete all indexed content from local vector store."""
    if not yes:
        raise typer.BadParameter("Pass --yes to confirm index reset.")
    reset_index()
    typer.echo("Index reset complete.")


@app.command("chat")
def chat_cmd(
    top_k: int = typer.Option(3, help="Number of chunks to retrieve per turn"),
) -> None:
    """Interactive chat loop over indexed content."""
    session_id = uuid4().hex[:8]
    typer.echo("Interactive mode started. Type 'exit' to stop.")
    typer.echo(f"Session: {session_id}")
    while True:
        try:
            question = typer.prompt("You")
        except (EOFError, KeyboardInterrupt):
            typer.echo("\nExiting chat.")
            break

        if question.strip().lower() in {"exit", "quit"}:
            typer.echo("Exiting chat.")
            break
        if not question.strip():
            continue

        result = ask(question=question, top_k=top_k)
        typer.echo(f"Answer mode: {result.answer_mode}")
        typer.echo(result.answer)
        _append_chat_history(
            {
                "session_id": session_id,
                "question": question,
                "answer_mode": result.answer_mode,
                "answer": result.answer,
                "citations": [c.__dict__ for c in result.citations],
            }
        )
        if result.citations:
            typer.echo("Citations:")
            for idx, c in enumerate(result.citations, start=1):
                typer.echo(f"- [C{idx}] source={c.source} locator={c.locator} snippet={c.snippet}")
        else:
            typer.echo("Citations: none")


@app.command("memory-decide")
def memory_decide_cmd(
    target: str = typer.Argument(..., help="Memory target: USER or COMPANY"),
    summary: str = typer.Argument(..., help="Candidate memory summary"),
) -> None:
    """Preview memory write decision without writing to disk."""
    decision = decide_memory_write(summary=summary, target=target)
    typer.echo(
        json.dumps(
            {
                "should_write": decision.should_write,
                "target": decision.target,
                "summary": decision.summary,
                "confidence": decision.confidence,
                "reason": decision.reason,
            },
            indent=2,
        )
    )


@app.command("memory-list")
def memory_list_cmd(
    target: str = typer.Option("USER", help="USER or COMPANY"),
) -> None:
    """List current persisted memory entries."""
    normalized = target.strip().upper()
    if normalized not in {"USER", "COMPANY"}:
        raise typer.BadParameter("target must be USER or COMPANY")
    path = Path("USER_MEMORY.md") if normalized == "USER" else Path("COMPANY_MEMORY.md")
    entries = read_memory_entries(path)
    if not entries:
        typer.echo(f"No entries found in {path}.")
        return
    typer.echo(f"Entries in {path}:")
    for item in entries:
        typer.echo(item)


@app.command("sanity")
def sanity(output: str = typer.Option("artifacts/sanity_output.json", help="Output JSON path")) -> None:
    """Run minimal end-to-end flow and emit evaluator artifact."""
    payload = run_sanity(Path(output))
    typer.echo(json.dumps(payload, indent=2))


if __name__ == "__main__":
    app()
