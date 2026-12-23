"""Command-line interface. Commands are added milestone by milestone (see docs/plan.md)."""

import json

import click

from .config import Settings


@click.group()
def cli() -> None:
    """Northstar hybrid RAG + LoRA support assistant."""


@cli.command()
def config() -> None:
    """Print the effective settings (from .env and the environment)."""

    click.echo(json.dumps(Settings.from_env().as_dict(), indent=2))
