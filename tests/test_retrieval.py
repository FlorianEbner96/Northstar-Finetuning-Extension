import pytest
from click.testing import CliRunner

from northstar_hybrid.cli import cli
from northstar_hybrid.config import Settings
from northstar_hybrid.models import Hit
from northstar_hybrid.retrieval import Retriever, accepted_hits, passes_gate

# Own test questions; deliberately not taken from data/evaluation/cases.json.
EXPRESS = "How long does express shipping take?"
PAUSE = "When does a paused subscription resume?"
OFF_TOPIC = "Is the weather nice today?"


@pytest.fixture
def settings(tmp_path):
    return Settings.from_env(tmp_path)  # defaults: top_k=3, candidate_k=25, min_dense=0.50


@pytest.fixture
def retriever(indexed_store, hash_encoder, sparse_encoder, settings):
    return Retriever(indexed_store, hash_encoder, sparse_encoder, settings)


def _hit(dense: float, bm25: float) -> Hit:
    return Hit(
        chunk_id="x-0", document_id="x", title="X", position=0, text="x", word_count=1,
        source_path="data/knowledge_base/x.md", content_sha256="0" * 64,
        dense_score=dense, bm25_score=bm25,
    )  # fmt: skip


def test_hybrid_hits_carry_both_leg_ranks(retriever):
    hits = retriever.retrieve(EXPRESS)

    assert len(hits) == 3
    top = hits[0]
    assert top.chunk_id == "shipping-0"
    assert top.dense_rank == 1 and top.bm25_rank == 1
    assert top.rrf_score > 0
    assert [h.rrf_score for h in hits] == sorted((h.rrf_score for h in hits), reverse=True)


def test_hits_keep_source_metadata(retriever):
    top = retriever.retrieve(EXPRESS)[0]

    assert (top.document_id, top.title, top.position) == ("shipping", "Shipping Policy", 0)
    assert "Express shipping" in top.text


def test_bm25_mode_orders_by_keyword_score(retriever):
    hits = retriever.retrieve(PAUSE, mode="bm25")

    assert hits
    assert all(h.bm25_score > 0 for h in hits)
    assert [h.bm25_score for h in hits] == sorted((h.bm25_score for h in hits), reverse=True)
    assert all(h.rrf_score == 0.0 for h in hits)


def test_dense_mode_orders_by_cosine(retriever):
    hits = retriever.retrieve(PAUSE, mode="dense")

    assert [h.dense_rank for h in hits] == [1, 2, 3]


def test_gate_requires_lexical_overlap():
    assert not passes_gate(_hit(dense=0.9, bm25=0.0), min_dense=0.3, min_bm25=0.0)
    assert passes_gate(_hit(dense=0.9, bm25=0.1), min_dense=0.3, min_bm25=0.0)
    assert not passes_gate(_hit(dense=0.2, bm25=5.0), min_dense=0.3, min_bm25=0.0)


def test_gate_threshold_overrides(retriever):
    hits = retriever.retrieve(EXPRESS, min_dense_score=1.01)

    assert hits
    assert accepted_hits(hits) == []


def test_on_topic_question_is_accepted(retriever):
    # Hash test vectors score lower than MiniLM (0.47 here), so set the floor explicitly.
    hits = retriever.retrieve(EXPRESS, min_dense_score=0.3)

    assert [h.chunk_id for h in accepted_hits(hits)] == ["shipping-0"]


def test_off_topic_question_has_no_accepted_evidence(retriever):
    # Hybrid still returns the nearest chunks; the gate is what makes the system abstain.
    hits = retriever.retrieve(OFF_TOPIC)

    assert len(hits) == 3
    assert accepted_hits(hits) == []


def test_candidate_k_covers_corpus(indexed_store, settings):
    assert settings.candidate_k >= indexed_store.count()


def test_unknown_mode_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve(EXPRESS, mode="fuzzy")


def test_retrieve_command_shows_gate_decision(monkeypatch):
    monkeypatch.setenv("MIN_DENSE_SCORE", "0.3")  # hash encoder scale, see above
    runner = CliRunner()

    supported = runner.invoke(cli, ["retrieve", EXPRESS, "--smoke"])
    unsupported = runner.invoke(cli, ["retrieve", OFF_TOPIC, "--smoke"])

    assert supported.exit_code == 0, supported.output
    assert "shipping-0" in supported.output and "accepted" in supported.output
    assert unsupported.exit_code == 0, unsupported.output
    assert "abstain" in unsupported.output
