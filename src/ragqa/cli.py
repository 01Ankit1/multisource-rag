"""Command line interface.

Exists so the pipeline is usable and debuggable without starting a server. When retrieval
returns something surprising, the fastest way to find out why is to run the same query
from a shell and look at the scores.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from .config import get_settings
from .ingest import ingest_path
from .qa import answer_question
from .retrieval import retrieve
from .store import build_store, collection_size

app = typer.Typer(
    add_completion=False,
    help="Retrieval-augmented Q&A over PDF, DOCX, CSV, TXT and Markdown.",
)


@app.command()
def ingest(
    path: Path = typer.Argument(None, help="File or directory. Defaults to the data directory."),
) -> None:
    """Read, chunk, embed and index documents."""
    settings = get_settings()
    target = path or settings.data_dir

    typer.echo(f"Ingesting {target} ...")
    store = build_store(settings)
    report = ingest_path(target, settings=settings, store=store)

    typer.echo(
        f"  files: {report.files_read} read, {report.files_failed} failed "
        f"of {report.files_seen} seen"
    )
    typer.echo(
        f"  chunks: {report.chunks_written} written, {report.chunks_skipped} already indexed "
        f"({report.chunks_created} created)"
    )
    typer.echo(f"  index now holds {collection_size(store)} chunks")

    for name, error in report.failures:
        typer.secho(f"  ! {name}: {error}", fg=typer.colors.YELLOW)


@app.command()
def query(
    question: str = typer.Argument(..., help="The question to answer."),
    top_k: int = typer.Option(None, "--top-k", "-k", help="Passages to retrieve."),
    max_distance: float = typer.Option(
        None, "--max-distance", "-d", help="Cosine distance ceiling; lower is stricter."
    ),
    filetype: str = typer.Option(None, "--filetype", "-t", help="Restrict to one format."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON instead of prose."),
) -> None:
    """Answer a question from the indexed corpus."""
    result = answer_question(
        question, top_k=top_k, max_distance=max_distance, filetype=filetype
    )

    if as_json:
        typer.echo(json.dumps(result.as_dict(), indent=2))
        return

    typer.echo(f"\n{result.answer}\n")
    if result.sources:
        typer.secho("Sources", bold=True)
        for index, source in enumerate(result.sources, start=1):
            typer.echo(f"  [{index}] {source.citation}  (similarity {source.score:.2f})")


@app.command()
def search(
    q: str = typer.Argument(..., help="Query text."),
    top_k: int = typer.Option(5, "--top-k", "-k"),
    filetype: str = typer.Option(None, "--filetype", "-t"),
) -> None:
    """Show the passages a query retrieves, with their scores. Useful for tuning."""
    chunks = retrieve(q, top_k=top_k, filetype=filetype)
    if not chunks:
        typer.secho("Nothing matched closely enough.", fg=typer.colors.YELLOW)
        return

    for index, chunk in enumerate(chunks, start=1):
        typer.secho(
            f"[{index}] {chunk.citation}  similarity={chunk.score:.3f} "
            f"distance={chunk.distance:.3f}",
            bold=True,
        )
        preview = chunk.text.strip().replace("\n", " ")
        typer.echo(f"    {preview[:220]}{'...' if len(preview) > 220 else ''}\n")


@app.command()
def stats() -> None:
    """Index size and current retrieval settings."""
    settings = get_settings()
    store = build_store(settings)
    typer.echo(json.dumps({
        "collection": settings.collection,
        "chunks_indexed": collection_size(store),
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "top_k": settings.top_k,
        "max_distance": settings.max_distance,
        "generation_enabled": settings.generation_enabled,
        "mode": "server" if settings.chroma_host else "embedded",
    }, indent=2))


if __name__ == "__main__":
    app()
