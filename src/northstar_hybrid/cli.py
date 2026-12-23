"""Command-line interface. Commands are added milestone by milestone (see docs/plan.md)."""

import json
from collections import Counter

import click

from .config import Settings
from .datasets import inspect_data
from .encoders import DenseEncoder, HashDenseEncoder, SentenceTransformerEncoder
from .indexing import build_index


def _dense_encoder(settings: Settings, smoke: bool) -> DenseEncoder:
    if smoke:
        return HashDenseEncoder()
    return SentenceTransformerEncoder(settings.embedding_model, settings.embedding_revision)


@click.group()
def cli() -> None:
    """Northstar hybrid RAG + LoRA support assistant."""


@cli.command()
def config() -> None:
    """Print the effective settings (from .env and the environment)."""

    click.echo(json.dumps(Settings.from_env().as_dict(), indent=2))


@cli.command("inspect-data")
@click.option("--show-info", is_flag=True, help="Also list info-level findings.")
def inspect_data_command(show_info: bool) -> None:
    """Validate knowledge base, training examples, evaluation and calibration cases."""

    report = inspect_data(Settings.from_env())
    for name, value in report.counts.items():
        click.echo(f"{name:<28}{value}")

    by_level = {level: [i for i in report.issues if i.level == level]
                for level in ("error", "warning", "info")}
    for level in ("error", "warning") + (("info",) if show_info else ()):
        for issue in by_level[level]:
            click.echo(f"{level.upper():<8}{issue.record_id:<28}{issue.message}")

    click.echo("Closest evaluation/training question pairs (difflib ratio):")
    for ratio, case_id, train_id in report.closest_pairs[:5]:
        click.echo(f"  {ratio:.2f}  {case_id:<28}{train_id}")
    click.echo(
        f"{len(by_level['error'])} errors, {len(by_level['warning'])} warnings, "
        f"{len(by_level['info'])} info" + ("" if show_info else " (use --show-info)")
    )
    if not report.ok:
        raise SystemExit(1)


@cli.command()
@click.option("--smoke", is_flag=True, help="Use the offline hash encoder (tests only).")
def index(smoke: bool) -> None:
    """Rebuild the index from data/knowledge_base and print a summary."""

    settings = Settings.from_env()
    dense = _dense_encoder(settings, smoke)
    store, chunks, sparse = build_index(settings, dense)
    try:
        click.echo("Chunks per document:")
        for document_id, count in sorted(Counter(c.document_id for c in chunks).items()):
            click.echo(f"  {document_id:<28} {count}")
        click.echo(f"Total chunks: {len(chunks)}")
        click.echo(f"Embedding model: {dense.name} (dim {dense.dimension})")
        click.echo(f"BM25: k1={sparse.k1}, b={sparse.b}, avg_len={sparse.avg_len:.2f}")
        click.echo("Collection: " + json.dumps(store.collection_info()))
        click.echo("Sample chunk:")
        click.echo(json.dumps(chunks[0].model_dump(), indent=2))
    finally:
        store.close()
