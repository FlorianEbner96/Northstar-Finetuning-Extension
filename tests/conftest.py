"""Shared test fixtures."""

import pytest

ENV_VARS = (
    "BASE_MODEL",
    "BASE_MODEL_REVISION",
    "ADAPTER_PATH",
    "EMBEDDING_MODEL",
    "EMBEDDING_REVISION",
    "TOP_K",
    "CANDIDATE_K",
    "RRF_K",
    "MIN_DENSE_SCORE",
    "MIN_BM25_SCORE",
    "MAX_SEQUENCE_LENGTH",
    "MAX_NEW_TOKENS",
    "TRAIN_EPOCHS",
    "LEARNING_RATE",
    "RANDOM_SEED",
    "LORA_R",
    "LORA_ALPHA",
    "LORA_DROPOUT",
    "VECTOR_STORAGE_PATH",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Keep a developer's shell or .env values out of every test."""

    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
