"""Choose the evidence-gate thresholds on the calibration set only.

The gate decides answer-vs-abstain before any model runs, so it is calibrated on
retrieval alone and is identical for baseline RAG and hybrid RAG + LoRA. Each case
is retrieved once with the gate disabled; because the top-k order (RRF) does not
depend on the thresholds, every (min_dense, min_bm25) cell can then be scored from
the stored leg scores.

Errors per cell:
- false answer:      an unsupported case keeps at least one accepted chunk (weight 2:
                     a confident wrong policy is worse than "insufficient material"),
- false abstention:  a supported case keeps no accepted chunk,
- wrong evidence:    a supported case keeps accepted chunks, none from an expected source.

The chosen pair is frozen in config.py before data/evaluation/cases.json is run.
"""

from statistics import median_low

from pydantic import BaseModel, computed_field

from .models import EvalCase, Hit
from .retrieval import Retriever, passes_gate

DENSE_GRID = [round(0.20 + 0.05 * i, 2) for i in range(9)]  # 0.20 ... 0.60
BM25_GRID = [round(0.5 * i, 1) for i in range(7)]  # 0.0 ... 3.0


class CalibrationRow(BaseModel):
    """Decision errors of one threshold pair on the calibration cases."""

    min_dense: float
    min_bm25: float
    false_answers: int
    false_abstentions: int
    wrong_evidence: int
    # Share of accepted chunks (over supported cases) that come from an expected source.
    accepted_precision: float | None

    @computed_field
    @property
    def errors(self) -> int:
        return 2 * self.false_answers + self.false_abstentions + self.wrong_evidence


def retrieve_ungated(retriever: Retriever, cases: list[EvalCase]) -> dict[str, list[Hit]]:
    """Top-k hits per case with the gate disabled; thresholds are applied afterwards."""

    return {
        case.id: retriever.retrieve(case.question, min_dense_score=0.0, min_bm25_score=-1.0)
        for case in cases
    }


def score_cell(
    cases: list[EvalCase], hits_by_case: dict[str, list[Hit]], min_dense: float, min_bm25: float
) -> CalibrationRow:
    false_answers = false_abstentions = wrong_evidence = 0
    relevant = accepted_total = 0
    for case in cases:
        accepted = [h for h in hits_by_case[case.id] if passes_gate(h, min_dense, min_bm25)]
        if case.should_abstain:
            false_answers += bool(accepted)
            continue
        on_source = [h for h in accepted if h.document_id in case.expected_sources]
        if not accepted:
            false_abstentions += 1
        elif not on_source:
            wrong_evidence += 1
        relevant += len(on_source)
        accepted_total += len(accepted)
    return CalibrationRow(
        min_dense=min_dense,
        min_bm25=min_bm25,
        false_answers=false_answers,
        false_abstentions=false_abstentions,
        wrong_evidence=wrong_evidence,
        accepted_precision=round(relevant / accepted_total, 4) if accepted_total else None,
    )


def run_grid(
    cases: list[EvalCase],
    hits_by_case: dict[str, list[Hit]],
    dense_grid: list[float] = DENSE_GRID,
    bm25_grid: list[float] = BM25_GRID,
) -> list[CalibrationRow]:
    return [score_cell(cases, hits_by_case, d, b) for d in dense_grid for b in bm25_grid]


def select(rows: list[CalibrationRow]) -> CalibrationRow:
    """Fewest weighted errors; ties -> smallest bm25 floor, then the middle dense value.

    The bm25 floor is fixed first so that a strict keyword floor cannot compensate for a
    loose dense floor. Taking the middle of the remaining error-free dense range keeps the
    largest safety margin on both sides instead of sitting at the edge of what the
    calibration cases allow.
    """

    best = min(row.errors for row in rows)
    tied = [row for row in rows if row.errors == best]
    min_bm25 = min(row.min_bm25 for row in tied)
    at_floor = [row for row in tied if row.min_bm25 == min_bm25]
    middle_dense = median_low(sorted(row.min_dense for row in at_floor))
    return next(row for row in at_floor if row.min_dense == middle_dense)
