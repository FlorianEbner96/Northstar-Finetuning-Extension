import dataclasses

import pytest

from northstar_hybrid.config import Settings
from northstar_hybrid.datasets import load_cases, load_training, taught_cases
from northstar_hybrid.evaluation import (
    cited_spans,
    evaluate,
    has_forbidden,
    is_supported,
    recall_at_k,
    reciprocal_rank,
    style_checks,
    term_coverage,
)
from northstar_hybrid.generation import Generation
from northstar_hybrid.models import EvalCase
from northstar_hybrid.pipeline import Pipeline
from northstar_hybrid.prompts import INSUFFICIENT_TEXT
from northstar_hybrid.retrieval import Retriever

# Own test cases; deliberately not taken from data/evaluation/cases.json.
EXPRESS = EvalCase(id="t-express", question="How long does express shipping take?",
                   expected_sources=["shipping"], required_terms=["one to two business days"],
                   forbidden_terms=["same day"], should_abstain=False)
WEATHER = EvalCase(id="t-weather", question="Is the weather nice today?", expected_sources=[],
                   should_abstain=True)


class ScriptedGenerator:
    def __init__(self, text, name="base", truncated=False):
        self.text, self.name, self.truncated = text, name, truncated

    def generate(self, context, question):
        return Generation(self.text, self.truncated, 10, 5, 1.0)


@pytest.fixture
def pipeline(indexed_store, hash_encoder, sparse_encoder, corpus_chunks, tmp_path):
    settings = dataclasses.replace(Settings.from_env(tmp_path), min_dense_score=0.3)
    return Pipeline(Retriever(indexed_store, hash_encoder, sparse_encoder, settings),
                    corpus_chunks)


# --- rubric functions -------------------------------------------------------------


def test_ranking_metrics():
    assert recall_at_k(["refunds", "shipping"], ["shipping"]) == 1.0
    assert recall_at_k(["refunds"], ["shipping", "refunds"]) == 0.5
    assert reciprocal_rank(["refunds", "shipping"], ["shipping"]) == 0.5
    assert reciprocal_rank(["refunds"], ["shipping"]) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(["shipping"], [])


def test_term_coverage_matches_whole_terms_only():
    assert term_coverage("It takes 30 days. [x]", ["30 days", "once"]) == 0.5
    assert term_coverage("not", ["not"]) == 1.0
    assert term_coverage("cannot", ["not"]) == 0.0  # whole terms, literal
    assert term_coverage("anything", []) == 1.0


def test_forbidden_terms():
    assert has_forbidden("Delivery is Same Day.", ["same day"])
    assert not has_forbidden("Delivery takes two days.", ["same day"])


def test_cited_spans_merge_back_to_back_citations():
    spans, tail = cited_spans("A fact. [shipping] [refunds] Another. [incidents] tail")
    assert spans == [("A fact.", ["shipping", "refunds"]), ("Another.", ["incidents"])]
    assert tail == "tail"


def test_support_needs_overlap_with_the_cited_source():
    sources = {"shipping": "Express shipping usually takes one to two business days."}

    assert is_supported("Express shipping takes one to two business days. [shipping]", sources)
    assert not is_supported("Refunds go to the original card. [shipping]", sources)
    assert not is_supported("Express takes two days. [refunds]", sources)  # wrong source
    assert not is_supported("Express takes two days.", sources)  # nothing cited
    assert not is_supported("Express shipping takes two days. [shipping] Refunds too.", sources)


def test_style_checks():
    assert all(style_checks("Two days. [shipping]", truncated=False).values())
    checks = style_checks("Start with the direct answer. " + "word " * 40, truncated=True)
    assert checks == {"cited": False, "concise": False, "complete": False, "no_echo": False}


def test_taught_cases_match_the_data_quality_notes():
    settings = Settings.from_env()
    taught = taught_cases(load_training(settings.training_file), load_cases(settings.cases_file))
    assert taught == {"eval-standard-shipping": ["train-shipping-01", "train-style-03"],
                      "eval-annual-refund": ["train-subscription-02"]}


# --- evaluate ---------------------------------------------------------------------


def _run(pipeline, base_text, hybrid_text):
    generators = {"base": ScriptedGenerator(base_text),
                  "hybrid": ScriptedGenerator(hybrid_text, name="hybrid")}
    return evaluate(pipeline, [EXPRESS, WEATHER], generators,
                    taught={"t-express": ["train-x"]}, cases_file="test")


def test_evaluate_scores_each_system_on_shared_retrieval(pipeline):
    result = _run(pipeline, "Express takes one to two business days.",
                  "Express shipping usually takes one to two business days. [shipping]")

    assert result.retrieval.recall_at_k == 1.0 and result.retrieval.gate_accuracy == 1.0
    rows = {(r.id, r.system): r for r in result.rows}
    base, hybrid = rows["t-express", "base"], rows["t-express", "hybrid"]

    assert (base.status, base.coverage, base.raw_coverage) == ("rejected", 0.0, 1.0)
    assert base.decision_correct is False and base.style == {
        "cited": False, "concise": True, "complete": True, "no_echo": True}
    assert (hybrid.status, hybrid.coverage, hybrid.citation_correct) == ("answered", 1.0, True)
    assert hybrid.faithful and hybrid.style_ok and hybrid.taught
    for system in ("base", "hybrid"):
        weather = rows["t-weather", system]
        assert (weather.status, weather.decision_correct, weather.generated) == (
            "abstained", True, False)


def test_summaries_include_and_exclude_taught_cases(pipeline):
    result = _run(pipeline, INSUFFICIENT_TEXT, "Two days, same day. [shipping]")
    summaries = {(s.system, s.subset): s for s in result.summaries}

    hybrid = summaries["hybrid", "all"]
    assert (hybrid.n_cases, hybrid.answered, hybrid.decision_accuracy) == (2, 1, 1.0)
    assert hybrid.forbidden_hits == 1 and hybrid.coverage == 0.0
    base = summaries["base", "all"]
    assert (base.abstained, base.decision_accuracy, base.faithfulness) == (2, 0.5, None)

    held_out = summaries["hybrid", "excluding_taught"]
    assert (held_out.n_cases, held_out.coverage, held_out.n_generated) == (1, None, 0)


def test_no_rag_is_scored_without_citation_correctness(pipeline):
    generators = {"no-rag": ScriptedGenerator("Express takes one to two business days.")}
    result = evaluate(pipeline, [EXPRESS], generators, taught={}, cases_file="test")
    row = result.rows[0]

    assert (row.status, row.coverage, row.citation_correct) == ("answered", 1.0, None)
    assert row.faithful is False and row.style["cited"] is False
    assert result.retrieval.recall_at_k == 1.0  # retrieval is still measured once
