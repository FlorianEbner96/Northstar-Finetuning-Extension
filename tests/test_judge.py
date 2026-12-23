import dataclasses
import json
from types import SimpleNamespace

import pytest

from northstar_hybrid.config import Settings
from northstar_hybrid.evaluation import evaluate
from northstar_hybrid.generation import Generation
from northstar_hybrid.judge import GroqJudge, Verdict, judge_messages, parse_verdict
from northstar_hybrid.models import EvalCase
from northstar_hybrid.pipeline import Pipeline
from northstar_hybrid.retrieval import Retriever

# Own test cases; deliberately not taken from data/evaluation/cases.json.
EXPRESS = EvalCase(id="t-express", question="How long does express shipping take?",
                   expected_sources=["shipping"], required_terms=["one to two business days"],
                   should_abstain=False)
WEATHER = EvalCase(id="t-weather", question="Is the weather nice today?", expected_sources=[],
                   should_abstain=True)


class FakeClient:
    """Mimics groq.Groq().chat.completions.create and records the requests."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        content = self.replies.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class ScriptedGenerator:
    def __init__(self, text, name="base"):
        self.text, self.name = text, name

    def generate(self, context, question):
        return Generation(self.text, False, 10, 5, 1.0)


def _verdict(correct, unsupported=False):
    return json.dumps({"correct": correct, "unsupported_claim": unsupported, "reason": "r"})


def test_parse_verdict():
    assert parse_verdict(_verdict(True)) == Verdict(correct=True, unsupported_claim=False,
                                                    reason="r")
    assert parse_verdict("not json") is None
    assert parse_verdict('{"correct": "maybe"}') is None


def test_judge_sees_policy_question_and_reply():
    messages = judge_messages("POLICY", "Q?", "A.")
    assert messages[0]["role"] == "system" and "JSON" in messages[0]["content"]
    assert messages[1]["content"] == "Policy text:\nPOLICY\n\nQuestion: Q?\n\nReply: A."


def test_grade_uses_deterministic_json_requests():
    client = FakeClient([_verdict(True)])
    verdict = GroqJudge("judge-model", client=client).grade("P", "Q?", "A.")

    assert verdict.correct is True
    request = client.requests[0]
    assert request["model"] == "judge-model" and request["temperature"] == 0
    assert request["response_format"] == {"type": "json_object"}


def test_judge_without_key_is_refused():
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqJudge("judge-model")


@pytest.fixture
def pipeline(indexed_store, hash_encoder, sparse_encoder, corpus_chunks, tmp_path):
    settings = dataclasses.replace(Settings.from_env(tmp_path), min_dense_score=0.3)
    return Pipeline(Retriever(indexed_store, hash_encoder, sparse_encoder, settings),
                    corpus_chunks)


def test_evaluate_with_judge(pipeline):
    # base is rejected (no citation) but its content is right; hybrid is answered.
    client = FakeClient([_verdict(True), _verdict(True, unsupported=True)])
    generators = {"base": ScriptedGenerator("Express takes one to two business days."),
                  "hybrid": ScriptedGenerator("One to two business days. [shipping]", "hybrid")}
    result = evaluate(pipeline, [EXPRESS, WEATHER], generators, taught={}, cases_file="test",
                      judge=GroqJudge("judge-model", client=client),
                      policies={"shipping": "Express shipping takes one to two business days."})

    assert len(client.requests) == 2  # unsupported cases are never judged
    assert "[shipping] Express shipping" in client.requests[0]["messages"][1]["content"]
    rows = {(r.id, r.system): r for r in result.rows}
    base, hybrid = rows["t-express", "base"], rows["t-express", "hybrid"]
    assert (base.judge_correct_raw, base.judge_correct) == (True, False)
    assert (hybrid.judge_correct, hybrid.judge_unsupported_raw) == (True, True)
    assert rows["t-weather", "base"].judge_correct is None

    summary = {(s.system, s.subset): s for s in result.summaries}["hybrid", "all"]
    assert (summary.n_judged, summary.judge_correct, summary.judge_unsupported_raw) == (
        1, 1.0, 1.0)
    assert result.judge_model == "judge-model"


def test_evaluate_without_judge_has_no_judge_fields(pipeline):
    result = evaluate(pipeline, [EXPRESS], {"base": ScriptedGenerator("x [shipping]")},
                      taught={}, cases_file="test")
    assert result.judge_model is None
    assert result.rows[0].judge_correct is None and result.summaries[0].n_judged == 0
