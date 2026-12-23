import pytest
from pydantic import ValidationError

from northstar_hybrid.models import Answer, EvalCase, TrainingExample


def test_training_example_requires_all_fields():
    with pytest.raises(ValidationError):
        TrainingExample(id="t1", reference_ids=[], context="c", question="q", answer="a")
    with pytest.raises(ValidationError):
        TrainingExample(id="t1", reference_ids=["refunds"], context="", question="q", answer="a")


def test_eval_case_defaults_forbidden_terms():
    case = EvalCase(id="e1", question="q?", expected_sources=[], should_abstain=True)

    assert case.forbidden_terms == []


def test_answer_status_is_restricted():
    with pytest.raises(ValidationError):
        Answer(question="q", system="base", answer="a", status="invalid_citations")
