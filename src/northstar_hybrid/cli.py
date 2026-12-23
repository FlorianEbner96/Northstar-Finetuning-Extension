"""Command-line interface. Commands are added milestone by milestone (see docs/plan.md)."""

import json
from collections import Counter

import click

from .adapter import load_for_inference, verify_adapter
from .calibration import retrieve_ungated, run_grid, select
from .config import Settings
from .datasets import (
    inspect_data,
    knowledge_base_texts,
    load_cases,
    load_training,
    taught_cases,
)
from .encoders import DenseEncoder, HashDenseEncoder, SentenceTransformerEncoder
from .evaluation import evaluate as run_evaluation
from .generation import LocalGenerator
from .indexing import build_index
from .ingestion import chunk_documents, load_documents
from .judge import GroqJudge
from .pipeline import SYSTEMS, Pipeline, model_for
from .prompts import format_context, render_prompt, style_guidance
from .retrieval import Retriever, accepted_hits, passes_gate
from .training import train_adapter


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


@cli.command()
@click.argument("question")
@click.option("--mode", type=click.Choice(["hybrid", "dense", "bm25"]), default="hybrid")
@click.option("--smoke", is_flag=True, help="Use the offline hash encoder (tests only).")
def retrieve(question: str, mode: str, smoke: bool) -> None:
    """Show the top-k evidence for QUESTION and the gate decision (no generation)."""

    settings = Settings.from_env()
    dense = _dense_encoder(settings, smoke)
    store, _, sparse = build_index(settings, dense)
    try:
        hits = Retriever(store, dense, sparse, settings).retrieve(question, mode)
    finally:
        store.close()
    click.echo(
        f"mode={mode} top_k={settings.top_k} gate: dense >= {settings.min_dense_score} "
        f"and bm25 > {settings.min_bm25_score}"
    )
    for hit in hits:
        verdict = "accepted" if hit.accepted else "rejected"
        click.echo(
            f"  {hit.chunk_id:<22} rrf={hit.rrf_score:.4f} dense={hit.dense_score:.3f} "
            f"(#{hit.dense_rank}) bm25={hit.bm25_score:.2f} (#{hit.bm25_rank})  {verdict}"
        )
        click.echo(f"      {hit.text}")
    accepted = accepted_hits(hits)
    click.echo(
        f"Decision: answer from {[h.chunk_id for h in accepted]}" if accepted
        else "Decision: abstain (no accepted evidence)"
    )


@cli.command()
@click.option(
    "--cases", "cases_path", default="data/calibration/calibration.json", show_default=True,
    help="Labelled cases to calibrate on (never the held-out evaluation set).",
)
@click.option("--smoke", is_flag=True, help="Offline hash encoder; does not write the report.")
def calibrate(cases_path: str, smoke: bool) -> None:
    """Score a grid of gate thresholds on the calibration set and suggest the best pair."""

    settings = Settings.from_env()
    path = (settings.project_root / cases_path).resolve()
    if path == settings.cases_file.resolve():
        raise click.UsageError(
            "Refusing to calibrate on the held-out cases.json: thresholds are chosen on "
            "data/calibration/calibration.json and frozen before the evaluation."
        )
    cases = load_cases(path)
    dense = _dense_encoder(settings, smoke)
    store, _, sparse = build_index(settings, dense)
    try:
        hits_by_case = retrieve_ungated(Retriever(store, dense, sparse, settings), cases)
    finally:
        store.close()
    rows = run_grid(cases, hits_by_case)
    chosen = select(rows)

    bm25_values = sorted({r.min_bm25 for r in rows})
    click.echo("Weighted errors (2 x false answers + false abstentions + wrong evidence):")
    click.echo("  dense \\ bm25 " + "".join(f"{b:>6}" for b in bm25_values))
    for value in sorted({r.min_dense for r in rows}):
        cells = {r.min_bm25: r.errors for r in rows if r.min_dense == value}
        click.echo(f"  {value:>12.2f} " + "".join(f"{cells[b]:>6}" for b in bm25_values))

    per_case = []
    click.echo("Per case (best leg scores in the top-k):")
    for case in cases:
        hits = hits_by_case[case.id]
        accepted = [h.chunk_id for h in hits
                    if passes_gate(h, chosen.min_dense, chosen.min_bm25)]
        item = {
            "id": case.id,
            "should_abstain": case.should_abstain,
            "expected_sources": case.expected_sources,
            "top_dense": round(max((h.dense_score for h in hits), default=0.0), 4),
            "top_bm25": round(max((h.bm25_score for h in hits), default=0.0), 4),
            "accepted_at_selected": accepted,
        }
        per_case.append(item)
        expected = "abstain" if case.should_abstain else "answer "
        decision = "answer " if accepted else "abstain"
        click.echo(
            f"  {case.id:<28} expected {expected} top dense {item['top_dense']:.3f}"
            f"  top bm25 {item['top_bm25']:5.2f}  -> {decision} {accepted}"
        )
    click.echo(
        f"Selected: MIN_DENSE_SCORE={chosen.min_dense}  MIN_BM25_SCORE={chosen.min_bm25}  "
        f"(false answers {chosen.false_answers}, false abstentions {chosen.false_abstentions}, "
        f"wrong evidence {chosen.wrong_evidence}, accepted precision {chosen.accepted_precision})"
    )
    if smoke:
        return
    settings.reports_dir.mkdir(exist_ok=True)
    out = settings.reports_dir / "calibration.json"
    payload = {
        "cases_file": path.relative_to(settings.project_root).as_posix(),
        "embedding_model": dense.name,
        "top_k": settings.top_k,
        "rrf_k": settings.rrf_k,
        "dense_grid": sorted({r.min_dense for r in rows}),
        "bm25_grid": bm25_values,
        "selected": chosen.model_dump(),
        "per_case": per_case,
        "rows": [r.model_dump() for r in rows],
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    click.echo(f"Wrote {out.relative_to(settings.project_root).as_posix()}")


@cli.command()
def train() -> None:
    """Train the LoRA adapter locally and save it with training_summary.json."""

    settings = Settings.from_env()
    report = inspect_data(settings)
    if not report.ok:
        raise click.ClickException("Data validation failed; run `inspect-data` first.")
    train_adapter(settings, log=click.echo)


@cli.command("check-adapter")
@click.option(
    "--question", default="How fast is express delivery?", show_default=True,
    help="Question for the logit comparison; its context is the shipping policy.",
)
def check_adapter(question: str) -> None:
    """Verify the adapter's provenance, reload it, and show that it changes the model."""

    import torch

    settings = Settings.from_env()
    summary = verify_adapter(settings)
    click.echo(f"Provenance OK: {summary['base_model']}@{summary['base_model_revision']}, "
               f"training data sha256 {summary['training_sha256'][:12]}..., "
               f"prompt format {summary['prompt_format']}")
    click.echo(f"LoRA r={summary['lora']['r']} alpha={summary['lora']['alpha']} "
               f"dropout={summary['lora']['dropout']} on {summary['lora']['target_modules']}; "
               f"final epoch loss {summary['epoch_losses'][-1]}")

    chunks = chunk_documents(load_documents(settings.knowledge_base_dir, settings.project_root))
    context = format_context([c for c in chunks if c.document_id == "shipping"],
                             style_guidance(chunks))
    tokenizer, base = load_for_inference(settings, with_adapter=False)
    _, hybrid = load_for_inference(settings, with_adapter=True)
    prompt = render_prompt(tokenizer, context, question)
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        base_logits = base(**ids).logits[0, -1]
        hybrid_logits = hybrid(**ids).logits[0, -1]
    trainable = sum(p.numel() for p in hybrid.parameters() if p.requires_grad)
    click.echo(f"Reloaded for inference: {trainable} trainable parameters (frozen)")
    click.echo(f"Prompt tokens: {ids['input_ids'].shape[1]}; "
               f"max |logit difference| on the next token: "
               f"{float((hybrid_logits - base_logits).abs().max()):.4f}")
    for name, logits in (("base", base_logits), ("hybrid", hybrid_logits)):
        top = torch.topk(logits.softmax(-1), 3)
        tokens = ", ".join(f"{tokenizer.decode([int(i)])!r} {float(p):.2f}"
                           for p, i in zip(top.values, top.indices, strict=True))
        click.echo(f"  {name:<7} first-token top 3: {tokens}")


@cli.command()
@click.argument("question")
@click.option(
    "--system", "systems", type=click.Choice(SYSTEMS), multiple=True, default=("base",),
    show_default=True, help="Repeat to compare systems on one shared retrieval.",
)
@click.option("--json", "as_json", is_flag=True, help="Print the full answer records.")
def ask(question: str, systems: tuple[str, ...], as_json: bool) -> None:
    """Answer QUESTION with each chosen system: answered, abstained or rejected."""

    settings = Settings.from_env()
    pipeline = Pipeline.build(settings, _dense_encoder(settings, smoke=False))
    try:
        hits = pipeline.retrieve(question)
        generators: dict[str, LocalGenerator] = {}  # base and no-rag share one model
        answers = []
        for system in dict.fromkeys(systems):
            model = model_for(system)
            if model not in generators:
                generators[model] = LocalGenerator(settings, with_adapter=model == "hybrid")
            answers.append(pipeline.answer(question, system, generators[model], hits=hits))
    finally:
        pipeline.close()

    if as_json:
        click.echo(json.dumps([a.model_dump() for a in answers], indent=2))
        return
    click.echo(f"Evidence (gate: dense >= {settings.min_dense_score} "
               f"and bm25 > {settings.min_bm25_score}):")
    for hit in hits:
        verdict = "accepted" if hit.accepted else "rejected"
        click.echo(f"  {hit.chunk_id:<22} dense={hit.dense_score:.3f} "
                   f"bm25={hit.bm25_score:.2f}  {verdict}")
    for a in answers:
        click.echo(f"\n[{a.system}] {a.status}" + (f" ({a.reason})" if a.reason else "")
                   + (" [truncated]" if a.truncated else "") + f"  {a.latency_ms:.0f} ms")
        click.echo(f"  answer:    {a.answer}")
        if a.status != "answered" and a.raw_output:
            click.echo(f"  model said: {a.raw_output}")
        if a.citations:
            click.echo(f"  citations: {a.citations}")


@cli.command()
@click.option(
    "--system", "systems", type=click.Choice(SYSTEMS), multiple=True,
    default=("base", "hybrid"), show_default=True, help="Systems to compare (repeatable).",
)
@click.option("--judge", "use_judge", is_flag=True,
              help="Also grade answers with the optional LLM judge (needs GROQ_API_KEY).")
def evaluate(systems: tuple[str, ...], use_judge: bool) -> None:
    """Run the held-out cases.json through every system and write reports/evaluation.json."""

    settings = Settings.from_env()
    report = inspect_data(settings)
    if not report.ok:
        raise click.ClickException("Data validation failed; run `inspect-data` first.")
    verify_adapter(settings)  # fail before any work if the adapter does not match
    cases = load_cases(settings.cases_file)
    taught = taught_cases(load_training(settings.training_file), cases)
    try:
        judge = GroqJudge(settings.judge_model) if use_judge else None
    except ValueError as error:
        raise click.ClickException(str(error)) from error

    generators: dict[str, LocalGenerator] = {}
    for model in dict.fromkeys(model_for(s) for s in systems):
        generators[model] = LocalGenerator(settings, with_adapter=model == "hybrid")
    pipeline = Pipeline.build(settings, _dense_encoder(settings, smoke=False))
    try:
        result = run_evaluation(
            pipeline, cases, {s: generators[model_for(s)] for s in dict.fromkeys(systems)},
            taught=taught,
            judge=judge,
            policies=knowledge_base_texts(settings.knowledge_base_dir),
            cases_file=settings.cases_file.relative_to(settings.project_root).as_posix(),
            log=click.echo,
        )
    finally:
        pipeline.close()

    r = result.retrieval
    click.echo(f"Retrieval (once, {r.n_cases} cases): recall@{settings.top_k} "
               f"{r.recall_at_k:.3f}  MRR {r.mrr:.3f}  gate accuracy {r.gate_accuracy:.3f}")
    fields = ("decision_accuracy", "coverage", "raw_coverage", "forbidden_hits",
              "citation_correctness", "faithfulness", "style_compliance", "truncated",
              "mean_latency_ms") + (("judge_correct", "judge_correct_raw",
                                     "judge_unsupported_raw") if judge else ())
    click.echo(f"{'system':<8}{'subset':<18}" + "".join(f"{f[:12]:>13}" for f in fields))
    for summary in result.summaries:
        cells = (getattr(summary, f) for f in fields)
        click.echo(f"{summary.system:<8}{summary.subset:<18}" + "".join(
            f"{'n/a' if v is None else round(v, 3):>13}" for v in cells))
    settings.reports_dir.mkdir(exist_ok=True)
    out = settings.reports_dir / "evaluation.json"
    out.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    click.echo(f"Wrote {out.relative_to(settings.project_root).as_posix()}")
