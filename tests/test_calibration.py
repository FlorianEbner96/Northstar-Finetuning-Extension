from click.testing import CliRunner

from northstar_hybrid.calibration import CalibrationRow, run_grid, score_cell, select
from northstar_hybrid.cli import cli
from northstar_hybrid.config import Settings
from northstar_hybrid.datasets import load_cases
from northstar_hybrid.models import EvalCase, Hit


def _row(dense, bm25, false_answers=0, false_abstentions=0, wrong_evidence=0):
    return CalibrationRow(
        min_dense=dense, min_bm25=bm25, false_answers=false_answers,
        false_abstentions=false_abstentions, wrong_evidence=wrong_evidence,
        accepted_precision=None,
    )  # fmt: skip


def _hit(doc: str, dense: float, bm25: float) -> Hit:
    return Hit(
        chunk_id=f"{doc}-0", document_id=doc, title=doc, position=0, text="x", word_count=1,
        source_path=f"data/knowledge_base/{doc}.md", content_sha256="0" * 64,
        dense_score=dense, bm25_score=bm25,
    )  # fmt: skip


SUPPORTED = EvalCase(id="s", question="q?", expected_sources=["refunds"],
                     required_terms=["x"], should_abstain=False)
UNSUPPORTED = EvalCase(id="u", question="q?", expected_sources=[], should_abstain=True)


def test_calibration_set_is_balanced_and_separate():
    settings = Settings.from_env()
    cases = load_cases(settings.calibration_file)
    eval_ids = {c.id for c in load_cases(settings.cases_file)}

    assert len(cases) == 22
    assert sum(c.should_abstain for c in cases) == 10
    assert not {c.id for c in cases} & eval_ids


def test_errors_weight_false_answers_double():
    assert _row(0.3, 0.0, false_answers=1).errors == 2
    assert _row(0.3, 0.0, false_abstentions=1).errors == 1
    assert _row(0.3, 0.0, wrong_evidence=1).errors == 1


def test_score_cell_counts_each_error_kind():
    hits = {"s": [_hit("shipping", 0.6, 2.0)], "u": [_hit("refunds", 0.6, 2.0)]}

    row = score_cell([SUPPORTED, UNSUPPORTED], hits, min_dense=0.5, min_bm25=0.0)
    assert (row.false_answers, row.false_abstentions, row.wrong_evidence) == (1, 0, 1)
    assert row.accepted_precision == 0.0

    strict = score_cell([SUPPORTED, UNSUPPORTED], hits, min_dense=0.7, min_bm25=0.0)
    assert (strict.false_answers, strict.false_abstentions, strict.wrong_evidence) == (0, 1, 0)
    assert strict.accepted_precision is None


def test_run_grid_covers_every_cell():
    hits = {"s": [_hit("refunds", 0.6, 2.0)], "u": []}

    rows = run_grid([SUPPORTED, UNSUPPORTED], hits, dense_grid=[0.3, 0.7], bm25_grid=[0.0, 3.0])

    assert [(r.min_dense, r.min_bm25, r.errors) for r in rows] == [
        (0.3, 0.0, 0), (0.3, 3.0, 1), (0.7, 0.0, 1), (0.7, 3.0, 1),
    ]


def test_select_prefers_fewer_false_answers():
    confident_wrong = _row(0.30, 0.0, false_answers=1)
    too_careful = _row(0.40, 0.0, false_abstentions=1)

    assert select([confident_wrong, too_careful]) == too_careful


def test_select_tie_breaks_to_smallest_bm25_then_middle_dense():
    rows = [
        _row(0.30, 0.0), _row(0.35, 0.5), _row(0.35, 0.0), _row(0.40, 0.0),
        _row(0.25, 0.0, false_answers=1),  # worse, must be ignored
    ]  # fmt: skip

    chosen = select(rows)

    assert (chosen.min_dense, chosen.min_bm25) == (0.35, 0.0)


def test_calibrate_refuses_held_out_cases():
    result = CliRunner().invoke(cli, ["calibrate", "--cases", "data/evaluation/cases.json",
                                      "--smoke"])

    assert result.exit_code != 0
    assert "Refusing" in result.output


def test_calibrate_smoke_runs_without_writing(tmp_path, monkeypatch):
    result = CliRunner().invoke(cli, ["calibrate", "--smoke"])

    assert result.exit_code == 0, result.output
    assert "Selected: MIN_DENSE_SCORE=" in result.output
    assert "Wrote" not in result.output
