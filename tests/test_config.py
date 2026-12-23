import json

import pytest
from click.testing import CliRunner

from northstar_hybrid.cli import cli
from northstar_hybrid.config import (
    DEFAULT_BASE_MODEL,
    DEFAULT_BASE_MODEL_REVISION,
    DEFAULT_EMBEDDING_REVISION,
    Settings,
)


def test_defaults_are_relative_to_root(tmp_path):
    settings = Settings.from_env(tmp_path)

    assert settings.knowledge_base_dir == tmp_path / "data" / "knowledge_base"
    assert settings.training_file == tmp_path / "data" / "training" / "instruction_examples.jsonl"
    assert settings.calibration_file == tmp_path / "data" / "calibration" / "calibration.json"
    assert settings.cases_file == tmp_path / "data" / "evaluation" / "cases.json"
    assert settings.adapter_path == tmp_path / "artifacts" / "support-lora-adapter"
    assert settings.storage_path is None


def test_default_models_are_pinned(tmp_path):
    settings = Settings.from_env(tmp_path)

    assert settings.base_model == DEFAULT_BASE_MODEL
    assert settings.base_model_revision == DEFAULT_BASE_MODEL_REVISION
    assert settings.embedding_revision == DEFAULT_EMBEDDING_REVISION


def test_frozen_gate_thresholds(tmp_path):
    # Chosen on data/calibration/calibration.json (reports/calibration.json); changing
    # them requires re-running calibration, never tuning on cases.json.
    settings = Settings.from_env(tmp_path)

    assert (settings.min_dense_score, settings.min_bm25_score) == (0.50, 0.0)


def test_other_model_drops_pinned_revision(monkeypatch, tmp_path):
    monkeypatch.setenv("BASE_MODEL", "HuggingFaceTB/SmolLM2-360M-Instruct")

    assert Settings.from_env(tmp_path).base_model_revision is None


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("TOP_K", "5")
    monkeypatch.setenv("MIN_DENSE_SCORE", "0.4")
    monkeypatch.setenv("LEARNING_RATE", "0.002")
    monkeypatch.setenv("VECTOR_STORAGE_PATH", "storage/qdrant")

    settings = Settings.from_env(tmp_path)

    assert settings.top_k == 5
    assert settings.min_dense_score == 0.4
    assert settings.learning_rate == 0.002
    assert settings.storage_path == tmp_path / "storage" / "qdrant"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("TOP_K", "0"),
        ("MIN_DENSE_SCORE", "1.5"),
        ("MIN_BM25_SCORE", "-1"),
        ("LEARNING_RATE", "0"),
        ("LORA_DROPOUT", "1"),
        ("MAX_SEQUENCE_LENGTH", "8"),
    ],
)
def test_invalid_values_rejected(monkeypatch, tmp_path, name, value):
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError):
        Settings.from_env(tmp_path)


def test_config_command_prints_json():
    result = CliRunner().invoke(cli, ["config"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["base_model"] == DEFAULT_BASE_MODEL
