import dataclasses

import pytest

from northstar_hybrid.config import Settings
from northstar_hybrid.generation import Generation
from northstar_hybrid.models import Hit
from northstar_hybrid.pipeline import Pipeline, check_output, model_for
from northstar_hybrid.prompts import INSUFFICIENT_TEXT
from northstar_hybrid.retrieval import Retriever

# Own test questions; deliberately not taken from data/evaluation/cases.json.
EXPRESS = "How long does express shipping take?"
OFF_TOPIC = "Is the weather nice today?"


class ScriptedGenerator:
    """Returns a fixed reply and records what it was asked."""

    def __init__(self, text, name="base", truncated=False):
        self.text, self.name, self.truncated = text, name, truncated
        self.calls = []

    def generate(self, context, question):
        self.calls.append((context, question))
        return Generation(self.text, self.truncated, prompt_tokens=10, new_tokens=5,
                          latency_ms=1.0)


@pytest.fixture
def pipeline(indexed_store, hash_encoder, sparse_encoder, corpus_chunks, tmp_path):
    # The hash encoder's cosines are low, so its tests use a 0.3 dense floor.
    settings = dataclasses.replace(Settings.from_env(tmp_path), min_dense_score=0.3)
    return Pipeline(Retriever(indexed_store, hash_encoder, sparse_encoder, settings),
                    corpus_chunks)


def _hit(document_id, accepted=True, position=0):
    return Hit(
        chunk_id=f"{document_id}-{position}", document_id=document_id, title=document_id,
        position=position, text=f"{document_id} policy text.", word_count=3,
        source_path=f"data/knowledge_base/{document_id}.md", content_sha256="0" * 64,
        dense_score=0.6, bm25_score=1.0, accepted=accepted,
    )  # fmt: skip


SHIPPING = [_hit("shipping"), _hit("refunds", accepted=False)]


# --- check_output -------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "status", "reason"),
    [
        ("Two days. [shipping]", "answered", None),
        ("Two days. [shipping] Be concise. [response-style]", "answered", None),
        (INSUFFICIENT_TEXT, "abstained", "model_abstained"),
        ("  ", "rejected", "empty_output"),
        ("Two days. [refunds]", "rejected", "unretrieved_citation: refunds"),
        ("Two days. [shipping, billing]", "rejected", "unretrieved_citation: billing"),
        ("Two days.", "rejected", "missing_citation"),
    ],
)
def test_check_output(text, status, reason):
    allowed = {"shipping", "response-style"}
    assert check_output(text, allowed, require_citation=True) == (status, reason)


def test_check_output_without_required_citation():
    assert check_output("Two days.", set(), require_citation=False) == ("answered", None)
    assert check_output("Two days. [shipping]", set(), require_citation=False)[0] == "rejected"


def test_model_for_systems():
    assert [model_for(s) for s in ("base", "hybrid", "no-rag")] == ["base", "hybrid", "base"]


# --- answer path --------------------------------------------------------------


def test_answered_with_valid_citation(pipeline):
    gen = ScriptedGenerator("Express takes one to two business days. [shipping]")
    answer = pipeline.answer("q", "base", gen, hits=SHIPPING)

    assert (answer.status, answer.reason) == ("answered", None)
    assert answer.answer == answer.raw_output == gen.text
    assert answer.citations == ["shipping"]
    assert answer.hits == SHIPPING


def test_only_accepted_hits_reach_the_prompt(pipeline):
    gen = ScriptedGenerator("x [shipping]")
    pipeline.answer("q", "base", gen, hits=SHIPPING)
    context, question = gen.calls[0]

    assert question == "q"
    assert "[shipping] shipping policy text." in context
    assert "[refunds]" not in context
    assert context.splitlines()[-1].startswith("[response-style] ")


def test_citing_a_rejected_hit_is_rejected(pipeline):
    gen = ScriptedGenerator("Refund it. [refunds]")
    answer = pipeline.answer("q", "base", gen, hits=SHIPPING)

    assert (answer.status, answer.reason) == ("rejected", "unretrieved_citation: refunds")
    assert answer.answer == INSUFFICIENT_TEXT
    assert answer.raw_output == "Refund it. [refunds]"
    assert answer.citations == []


def test_no_accepted_evidence_abstains_without_generating(pipeline):
    gen = ScriptedGenerator("should not be called [shipping]", name="hybrid")
    answer = pipeline.answer("q", "hybrid", gen, hits=[_hit("shipping", accepted=False)])

    assert (answer.status, answer.reason) == ("abstained", "no_accepted_evidence")
    assert answer.answer == INSUFFICIENT_TEXT
    assert answer.raw_output == ""
    assert gen.calls == []


def test_model_abstention_is_abstained(pipeline):
    answer = pipeline.answer("q", "base", ScriptedGenerator(INSUFFICIENT_TEXT), hits=SHIPPING)
    assert (answer.status, answer.reason) == ("abstained", "model_abstained")


def test_empty_question_abstains(pipeline):
    gen = ScriptedGenerator("x [shipping]")
    answer = pipeline.answer("   ", "base", gen)

    assert (answer.status, answer.reason) == ("abstained", "empty_question")
    assert gen.calls == []


def test_truncated_flag_is_kept(pipeline):
    gen = ScriptedGenerator("Express takes one [shipping] and", truncated=True)
    answer = pipeline.answer("q", "base", gen, hits=SHIPPING)

    assert answer.status == "answered" and answer.truncated


def test_base_and_hybrid_get_the_same_prompt(pipeline):
    base, hybrid = ScriptedGenerator("x [shipping]"), ScriptedGenerator("y", name="hybrid")
    pipeline.answer("q", "base", base, hits=SHIPPING)
    pipeline.answer("q", "hybrid", hybrid, hits=SHIPPING)

    assert base.calls == hybrid.calls


def test_wrong_generator_for_system_is_refused(pipeline):
    with pytest.raises(ValueError, match="needs the 'hybrid' generator"):
        pipeline.answer("q", "hybrid", ScriptedGenerator("x"), hits=SHIPPING)
    with pytest.raises(ValueError, match="Unknown system"):
        pipeline.answer("q", "rag", ScriptedGenerator("x"), hits=SHIPPING)


def test_no_rag_sends_the_question_alone(pipeline):
    gen = ScriptedGenerator("Express takes two days.")
    answer = pipeline.answer(EXPRESS, "no-rag", gen)

    assert gen.calls == [("", EXPRESS)]
    assert (answer.status, answer.hits) == ("answered", [])


def test_no_rag_citation_is_invented(pipeline):
    answer = pipeline.answer(EXPRESS, "no-rag", ScriptedGenerator("Two days. [shipping]"))
    assert (answer.status, answer.reason) == ("rejected", "unretrieved_citation: shipping")


def test_real_retrieval_answers_and_abstains(pipeline):
    gen = ScriptedGenerator("Express takes one to two business days. [shipping]")

    supported = pipeline.answer(EXPRESS, "base", gen)
    off_topic = pipeline.answer(OFF_TOPIC, "base", gen)

    assert supported.status == "answered"
    assert any(h.accepted and h.document_id == "shipping" for h in supported.hits)
    assert (off_topic.status, off_topic.reason) == ("abstained", "no_accepted_evidence")
    assert len(gen.calls) == 1
