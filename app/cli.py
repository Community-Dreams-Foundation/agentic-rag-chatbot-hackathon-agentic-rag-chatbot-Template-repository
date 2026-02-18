from __future__ import annotations

import json
from pathlib import Path

import typer

from app.rag import ask, ingest_path
from app.sanity import run_sanity

app = typer.Typer(help="Agentic RAG chatbot CLI")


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
    for c in result.citations:
        typer.echo(f"- source={c.source} locator={c.locator} snippet={c.snippet}")


@app.command("chat")
def chat_cmd(
    top_k: int = typer.Option(3, help="Number of chunks to retrieve per turn"),
) -> None:
    """Interactive chat loop over indexed content."""
    typer.echo("Interactive mode started. Type 'exit' to stop.")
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
        if result.citations:
            typer.echo("Citations:")
            for c in result.citations:
                typer.echo(f"- source={c.source} locator={c.locator} snippet={c.snippet}")
        else:
            typer.echo("Citations: none")


@app.command("sanity")
def sanity(output: str = typer.Option("artifacts/sanity_output.json", help="Output JSON path")) -> None:
    """Run minimal end-to-end flow and emit evaluator artifact."""
    payload = run_sanity(Path(output))
    typer.echo(json.dumps(payload, indent=2))


if __name__ == "__main__":
    app()
