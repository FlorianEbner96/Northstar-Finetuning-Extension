"""Held-out evaluation: retrieval once, then every system on the same hits.

Deterministic rubric (no API key, no judge model):

Retrieval (shared, top-k before the gate; supported cases):
- recall@k: share of the expected source documents among the top-k chunks.
- MRR@k: 1 / rank of the first chunk from an expected document (0 if none).
- gate accuracy (all cases): supported -> at least one accepted hit, unsupported -> none.

Per system:
- decision accuracy (all cases): supported -> `answered`, unsupported -> `abstained`.
  A rejected answer is wrong in both cases: the user sees the fallback sentence, but
  the system did not decide to abstain.
- required-term coverage (supported cases): share of `required_terms` found as whole
  terms in the DELIVERED answer; an abstained or rejected case scores 0. The same
  measure on `raw_output` shows what the model wrote before citation validation, which
  separates content from format failures. Literal, not semantic.
- forbidden terms (all generated rows): a `forbidden_terms` phrase appears in the
  delivered answer (and, separately, in the raw output). Literal: a paraphrase of a
  forbidden claim is not caught.
- citation correctness (answered supported cases): at least one citation, and every
  citation is an expected source. Not applicable to `no-rag`, which has nothing to cite.
- faithfulness (answered cases): every cited span shares at least
  SUPPORT_MIN_OVERLAP of its content words with the text of the sources it cites, and
  no content words are left after the last citation. A proxy: it cannot see a negation
  flip or a fact moved between sources.
- style compliance (rows where the model generated): the raw output cites at least one
  source, has at most MAX_STYLE_WORDS words, was not truncated, and does not echo the
  prompt or the response-style instructions.
- latency: generation + validation per answer (the shared retrieval is timed once).

`no-rag` (bonus baseline: base model, question only) is scored with the same rubric.
Without evidence, none of its answers can be grounded, so its faithfulness and the
`cited` style check are 0 by construction; coverage and forbidden terms show what
the model knows on its own.

Optional LLM judge (`judge.py`, only with `--judge` and a key): a separate metric,
never mixed into the rubric above.

Cases whose required terms a training answer already contains (`taught_cases`, see
docs/data-quality.md) are reported in every aggregate both included and excluded.
"""

import re
import time
from statistics import mean, median

from pydantic import BaseModel

from .encoders import tokenize
from .generation import CITATION_PATTERN, citations_in
from .judge import JUDGE_PROMPT_VERSION, GroqJudge
from .models import Answer, EvalCase, Hit, Status, System
from .pipeline import Generator, Pipeline
from .prompts import STYLE_SOURCE_ID

SUPPORT_MIN_OVERLAP = 0.6
MAX_STYLE_WORDS = 40  # the longest training answer has 23 words
INSTRUCTION_ECHOES = (
    "start with the direct answer",
    "cite every policy claim",
    "do not invent exceptions",
    "you are a northstar support assistant",
    "context:",
    "question:",
)


# --- rubric functions -------------------------------------------------------------


def recall_at_k(retrieved_docs: list[str], expected: list[str]) -> float:
    if not expected:
        raise ValueError("recall@k needs at least one expected source.")
    return len(set(expected) & set(retrieved_docs)) / len(set(expected))


def reciprocal_rank(retrieved_docs: list[str], expected: list[str]) -> float:
    for rank, document_id in enumerate(retrieved_docs, start=1):
        if document_id in expected:
            return 1 / rank
    return 0.0


def _has_term(text: str, term: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE) is not None


def term_coverage(text: str, required_terms: list[str]) -> float:
    if not required_terms:
        return 1.0
    return sum(_has_term(text, t) for t in required_terms) / len(required_terms)


def has_forbidden(text: str, forbidden_terms: list[str]) -> bool:
    return any(_has_term(text, t) for t in forbidden_terms)


def cited_spans(text: str) -> tuple[list[tuple[str, list[str]]], str]:
    """(claim, its citations) pairs plus the uncited tail after the last citation."""

    spans: list[tuple[str, list[str]]] = []
    position = 0
    for match in CITATION_PATTERN.finditer(text):
        claim = text[position : match.start()].strip()
        cited = citations_in(match.group(0))
        if claim:
            spans.append((claim, cited))
        elif spans:  # "... [a] [b]": both support the same claim
            spans[-1] = (spans[-1][0], spans[-1][1] + cited)
        position = match.end()
    return spans, text[position:].strip()


def is_supported(text: str, sources: dict[str, str]) -> bool:
    """Every cited span is backed by the text of the sources it cites; nothing uncited."""

    spans, tail = cited_spans(text)
    if not spans or tokenize(tail):
        return False
    for claim, cited in spans:
        claim_terms = set(tokenize(claim))
        evidence = {t for c in cited for t in tokenize(sources.get(c, ""))}
        if claim_terms and len(claim_terms & evidence) / len(claim_terms) < SUPPORT_MIN_OVERLAP:
            return False
    return True


def style_checks(text: str, truncated: bool) -> dict[str, bool]:
    lowered = text.lower()
    return {
        "cited": bool(citations_in(text)),
        "concise": len(text.split()) <= MAX_STYLE_WORDS,
        "complete": not truncated,
        "no_echo": not any(e in lowered for e in INSTRUCTION_ECHOES),
    }


def cited_sources(hits: list[Hit], style_text: str) -> dict[str, str]:
    """Citable text per source ID: the accepted chunks plus the response-style line."""

    sources: dict[str, str] = {STYLE_SOURCE_ID: style_text}
    for h in hits:
        if h.accepted and h.document_id != STYLE_SOURCE_ID:
            sources[h.document_id] = f"{sources.get(h.document_id, '')} {h.text}".strip()
    return sources


# --- records ----------------------------------------------------------------------


class RetrievalRow(BaseModel):
    id: str
    should_abstain: bool
    expected_sources: list[str]
    retrieved_docs: list[str]
    accepted_docs: list[str]
    top_dense: float
    top_bm25: float
    recall: float | None
    rr: float | None
    gate_correct: bool
    latency_ms: float


class AnswerRow(BaseModel):
    id: str
    system: System
    should_abstain: bool
    taught: bool
    status: Status
    reason: str | None
    answer: str
    raw_output: str
    citations: list[str]
    truncated: bool
    generated: bool
    decision_correct: bool
    coverage: float | None
    raw_coverage: float | None
    forbidden: bool | None
    raw_forbidden: bool | None
    citation_correct: bool | None
    faithful: bool | None
    style: dict[str, bool] | None
    style_ok: bool | None
    latency_ms: float
    # Optional LLM judge (None when not run or not applicable)
    judge_correct: bool | None = None  # delivered answer; abstained/rejected -> False
    judge_correct_raw: bool | None = None
    judge_unsupported_raw: bool | None = None
    judge_reason: str | None = None


class RetrievalSummary(BaseModel):
    n_cases: int
    recall_at_k: float
    mrr: float
    gate_accuracy: float
    mean_latency_ms: float


class SystemSummary(BaseModel):
    system: System
    subset: str
    n_cases: int
    answered: int
    abstained: int
    rejected: int
    decision_accuracy: float
    coverage: float | None
    raw_coverage: float | None
    forbidden_hits: int
    raw_forbidden_hits: int
    n_answered_supported: int
    citation_correctness: float | None
    n_answered: int
    faithfulness: float | None
    n_generated: int
    style_compliance: float | None
    style_parts: dict[str, float]
    truncated: int
    mean_latency_ms: float
    median_latency_ms: float
    max_latency_ms: float
    n_judged: int = 0
    judge_correct: float | None = None
    judge_correct_raw: float | None = None
    judge_unsupported_raw: float | None = None


class Evaluation(BaseModel):
    judge_model: str | None = None
    judge_prompt_version: str | None = None
    cases_file: str
    taught_cases: dict[str, list[str]]
    retrieval: RetrievalSummary
    retrieval_rows: list[RetrievalRow]
    summaries: list[SystemSummary]
    rows: list[AnswerRow]


# --- scoring ----------------------------------------------------------------------


def _mean(values: list) -> float | None:
    values = [float(v) for v in values if v is not None]
    return round(mean(values), 4) if values else None


def retrieval_row(case: EvalCase, hits: list[Hit], latency_ms: float) -> RetrievalRow:
    docs = [h.document_id for h in hits]
    accepted = [h.document_id for h in hits if h.accepted]
    supported = not case.should_abstain
    return RetrievalRow(
        id=case.id,
        should_abstain=case.should_abstain,
        expected_sources=case.expected_sources,
        retrieved_docs=docs,
        accepted_docs=accepted,
        top_dense=round(max((h.dense_score for h in hits), default=0.0), 4),
        top_bm25=round(max((h.bm25_score for h in hits), default=0.0), 4),
        recall=recall_at_k(docs, case.expected_sources) if supported else None,
        rr=reciprocal_rank(docs, case.expected_sources) if supported else None,
        gate_correct=bool(accepted) == supported,
        latency_ms=round(latency_ms, 1),
    )


def score_answer(case: EvalCase, answer: Answer, style_text: str, taught: bool) -> AnswerRow:
    supported = not case.should_abstain
    answered = answer.status == "answered"
    generated = bool(answer.raw_output)
    delivered = answer.answer if answered else ""
    style = style_checks(answer.raw_output, answer.truncated) if generated else None
    return AnswerRow(
        id=case.id,
        system=answer.system,
        should_abstain=case.should_abstain,
        taught=taught,
        status=answer.status,
        reason=answer.reason,
        answer=answer.answer,
        raw_output=answer.raw_output,
        citations=answer.citations,
        truncated=answer.truncated,
        generated=generated,
        decision_correct=answer.status == ("answered" if supported else "abstained"),
        coverage=term_coverage(delivered, case.required_terms) if supported else None,
        raw_coverage=term_coverage(answer.raw_output, case.required_terms) if supported else None,
        forbidden=has_forbidden(delivered, case.forbidden_terms) if generated else None,
        raw_forbidden=has_forbidden(answer.raw_output, case.forbidden_terms) if generated else None,
        citation_correct=(bool(answer.citations)
                          and set(answer.citations) <= set(case.expected_sources))
        if answered and supported and answer.system != "no-rag" else None,
        faithful=is_supported(answer.answer, cited_sources(answer.hits, style_text))
        if answered else None,
        style=style,
        style_ok=all(style.values()) if style else None,
        latency_ms=answer.latency_ms,
    )


def summarize(rows: list[AnswerRow], system: System, subset: str) -> SystemSummary:
    rows = [r for r in rows if r.system == system]
    generated = [r for r in rows if r.style]
    latencies = [r.latency_ms for r in rows if r.generated] or [0.0]
    return SystemSummary(
        system=system,
        subset=subset,
        n_cases=len(rows),
        answered=sum(r.status == "answered" for r in rows),
        abstained=sum(r.status == "abstained" for r in rows),
        rejected=sum(r.status == "rejected" for r in rows),
        decision_accuracy=_mean([r.decision_correct for r in rows]) or 0.0,
        coverage=_mean([r.coverage for r in rows]),
        raw_coverage=_mean([r.raw_coverage for r in rows]),
        forbidden_hits=sum(bool(r.forbidden) for r in rows),
        raw_forbidden_hits=sum(bool(r.raw_forbidden) for r in rows),
        n_answered_supported=sum(r.citation_correct is not None for r in rows),
        citation_correctness=_mean([r.citation_correct for r in rows]),
        n_answered=sum(r.faithful is not None for r in rows),
        faithfulness=_mean([r.faithful for r in rows]),
        n_generated=len(generated),
        style_compliance=_mean([r.style_ok for r in rows]),
        style_parts={k: _mean([r.style[k] for r in generated]) or 0.0
                     for k in ("cited", "concise", "complete", "no_echo")} if generated else {},
        truncated=sum(r.truncated for r in rows),
        mean_latency_ms=round(mean(latencies), 1),
        median_latency_ms=round(median(latencies), 1),
        max_latency_ms=round(max(latencies), 1),
        n_judged=sum(r.judge_correct_raw is not None for r in rows),
        judge_correct=_mean([r.judge_correct for r in rows]),
        judge_correct_raw=_mean([r.judge_correct_raw for r in rows]),
        judge_unsupported_raw=_mean([r.judge_unsupported_raw for r in rows]),
    )


def evaluate(
    pipeline: Pipeline,
    cases: list[EvalCase],
    generators: dict[System, Generator],
    *,
    taught: dict[str, list[str]],
    cases_file: str,
    judge: GroqJudge | None = None,
    policies: dict[str, str] | None = None,
    log=lambda message: None,
) -> Evaluation:
    """Retrieve each case once, answer it with every system, score with the rubric.

    With `judge` (and `policies`: document ID -> full text), supported cases are also
    graded by the LLM judge.
    """

    retrieval_rows, rows = [], []
    for case in cases:
        started = time.perf_counter()
        hits = pipeline.retrieve(case.question)
        retrieval_rows.append(retrieval_row(case, hits, (time.perf_counter() - started) * 1000))
        for system, generator in generators.items():
            answer = pipeline.answer(case.question, system, generator, hits=hits)
            row = score_answer(case, answer, pipeline.style_text, case.id in taught)
            if judge and not case.should_abstain:
                apply_judge(row, case, judge, policies or {})
            rows.append(row)
            log(f"  {case.id:<28} {system:<7} {answer.status:<10} {answer.reason or ''}")

    supported = [r for r in retrieval_rows if not r.should_abstain]
    retrieval = RetrievalSummary(
        n_cases=len(retrieval_rows),
        recall_at_k=_mean([r.recall for r in supported]) or 0.0,
        mrr=_mean([r.rr for r in supported]) or 0.0,
        gate_accuracy=_mean([r.gate_correct for r in retrieval_rows]) or 0.0,
        mean_latency_ms=round(mean(r.latency_ms for r in retrieval_rows), 1),
    )
    held_out = [r for r in rows if not r.taught]
    summaries = [summarize(subset, system, name)
                 for system in generators
                 for name, subset in (("all", rows), ("excluding_taught", held_out))]
    return Evaluation(judge_model=judge.model if judge else None,
                      judge_prompt_version=JUDGE_PROMPT_VERSION if judge else None,
                      cases_file=cases_file, taught_cases=taught, retrieval=retrieval,
                      retrieval_rows=retrieval_rows, summaries=summaries, rows=rows)


def apply_judge(row: AnswerRow, case: EvalCase, judge: GroqJudge,
                policies: dict[str, str]) -> None:
    """Grade the raw output once; the delivered verdict follows from the status."""

    row.judge_correct = False
    if not row.generated:
        return
    policy = "\n\n".join(f"[{s}] {policies[s]}" for s in case.expected_sources)
    verdict = judge.grade(policy, case.question, row.raw_output)
    if verdict is None:
        row.judge_reason = "judge returned no valid verdict"
        return
    row.judge_correct_raw = verdict.correct
    row.judge_unsupported_raw = verdict.unsupported_claim
    row.judge_reason = verdict.reason
    row.judge_correct = verdict.correct and row.status == "answered"

