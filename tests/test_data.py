"""Data contracts for the knowledge base, training examples and evaluation cases."""

import json

import pytest
from click.testing import CliRunner

from northstar_hybrid.cli import cli
from northstar_hybrid.config import Settings
from northstar_hybrid.datasets import (
    check_separation,
    inspect_data,
    knowledge_base_texts,
    load_cases,
    load_training,
    parse_context,
    validate_cases,
    validate_training,
)
from northstar_hybrid.models import EvalCase, TrainingExample

KB = {"refunds": "Refunds take 30 days.", "response-style": "Be concise. Cite claims."}


def example(**overrides) -> TrainingExample:
    record = {
        "id": "t1",
        "reference_ids": ["refunds"],
        "context": "[refunds] Refunds take 30 days.",
        "question": "How long do refunds take?",
        "answer": "Refunds take 30 days. [refunds]",
    }
    return TrainingExample(**(record | overrides))


def case(**overrides) -> EvalCase:
    record = {
        "id": "e1",
        "question": "What is the refund window?",
        "expected_sources": ["refunds"],
        "required_terms": ["30 days"],
        "should_abstain": False,
    }
    return EvalCase(**(record | overrides))


def errors(issues) -> list[str]:
    return [i.message for i in issues if i.level == "error"]


# --- the supplied data -------------------------------------------------------


@pytest.fixture(scope="module")
def report():
    return inspect_data(Settings.from_env())


def test_supplied_data_has_no_errors(report):
    assert report.ok, [i for i in report.issues if i.level == "error"]
    assert report.counts == {
        "knowledge_base_documents": 6,
        "training_examples": 16,
        "evaluation_cases": 14,
        "evaluation_supported": 10,
        "evaluation_unsupported": 4,
        "calibration_cases": 22,
    }


def test_supplied_data_flags_known_scenario_overlap(report):
    # train-subscription-02 already teaches both required terms of eval-annual-refund.
    flagged = {(i.record_id, i.message) for i in report.issues if i.level == "warning"}
    assert any(rid == "eval-annual-refund" and "train-subscription-02" in msg
               for rid, msg in flagged)


def test_knowledge_base_ids_are_file_stems():
    texts = knowledge_base_texts(Settings.from_env().knowledge_base_dir)

    assert set(texts) == {
        "account-security", "incidents", "refunds", "response-style", "shipping",
        "subscriptions",
    }


# --- loaders ----------------------------------------------------------------


def test_load_training_reports_line_number(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(example().model_dump()) + "\n{\"id\": \"t2\"}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="line 2"):
        load_training(path)


def test_load_training_skips_blank_lines(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text("\n" + json.dumps(example().model_dump()) + "\n\n", encoding="utf-8")

    assert [e.id for e in load_training(path)] == ["t1"]


def test_load_cases_rejects_missing_field(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([{"id": "e1", "question": "q?"}]), encoding="utf-8")

    with pytest.raises(ValueError, match="e1"):
        load_cases(path)


# --- training rules ------------------------------------------------------------


def test_parse_context_splits_tagged_lines():
    assert parse_context("[refunds] A. B.\n[response-style] C.") == [
        ("refunds", "A. B."), ("response-style", "C."),
    ]


def test_valid_training_example_passes():
    assert errors(validate_training([example()], KB)) == []


def test_duplicate_training_ids_rejected():
    assert errors(validate_training([example(), example()], KB))


def test_unknown_reference_id_rejected():
    assert errors(validate_training([example(reference_ids=["refunds", "warranty"])], KB))


def test_context_tag_must_be_declared_in_reference_ids():
    bad = example(context="[refunds] Refunds take 30 days.\n[response-style] Be concise.")
    assert errors(validate_training([bad], KB))


def test_untagged_context_line_rejected():
    assert errors(validate_training([example(context="Refunds take 30 days.")], KB))


def test_answer_may_only_cite_context_sources():
    bad = example(reference_ids=["refunds", "response-style"],
                  answer="Refunds take 30 days. [response-style]")
    assert errors(validate_training([bad], KB))


def test_uncited_answer_is_a_warning_not_an_error():
    issues = validate_training([example(answer="Escalate for manual review.")], KB)

    assert errors(issues) == []
    assert any(i.level == "warning" for i in issues)


def test_paraphrased_context_is_reported_as_info():
    issues = validate_training([example(context="[refunds] Refunds need a month.")], KB)

    assert errors(issues) == []
    assert any(i.level == "info" for i in issues)


# --- evaluation rules ---------------------------------------------------------


def test_valid_cases_pass():
    unsupported = case(id="e2", expected_sources=[], required_terms=[], should_abstain=True)
    assert errors(validate_cases([case(), unsupported], set(KB))) == []


def test_duplicate_case_ids_rejected():
    assert errors(validate_cases([case(), case()], set(KB)))


def test_unknown_expected_source_rejected():
    assert errors(validate_cases([case(expected_sources=["warranty"])], set(KB)))


def test_abstain_case_must_not_expect_sources():
    assert errors(validate_cases([case(should_abstain=True)], set(KB)))


def test_supported_case_needs_sources_and_terms():
    assert errors(validate_cases([case(expected_sources=[])], set(KB)))
    assert errors(validate_cases([case(required_terms=[])], set(KB)))


# --- separation -----------------------------------------------------------------


def test_shared_id_between_sets_rejected():
    assert errors(check_separation([example(id="x")], [case(id="x")]))


def test_exact_question_leak_rejected_after_normalisation():
    leaked = case(question="how long do REFUNDS take")
    assert errors(check_separation([example()], [leaked]))


def test_near_duplicate_question_is_a_warning():
    near = case(question="How long do refunds usually take?")
    issues = check_separation([example()], [near])

    assert errors(issues) == []
    assert any("near-duplicate" in i.message for i in issues)


def test_taught_required_terms_are_a_warning():
    issues = check_separation([example()], [case(question="Refund window length?")])

    assert any(i.level == "warning" and "t1" in i.message for i in issues)


# --- CLI --------------------------------------------------------------------------


def test_inspect_data_command_succeeds_on_supplied_data():
    result = CliRunner().invoke(cli, ["inspect-data"])

    assert result.exit_code == 0, result.output
    assert "0 errors" in result.output
