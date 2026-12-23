"""Shared test fixtures: isolated environment, offline encoders, real corpus."""

from pathlib import Path

import pytest

from northstar_hybrid.encoders import BM25SparseEncoder, HashDenseEncoder
from northstar_hybrid.ingestion import chunk_documents, embed_text, load_documents
from northstar_hybrid.store import VectorStore

ROOT = Path(__file__).resolve().parents[1]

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
    "JUDGE_MODEL",
    "GROQ_API_KEY",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Keep a developer's shell or .env values out of every test."""

    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def corpus_chunks():
    """The real knowledge base, chunked (16 chunks)."""

    return chunk_documents(load_documents(ROOT / "data" / "knowledge_base", ROOT))


@pytest.fixture(scope="session")
def hash_encoder():
    return HashDenseEncoder()


@pytest.fixture(scope="session")
def sparse_encoder(corpus_chunks):
    encoder = BM25SparseEncoder()
    encoder.fit([embed_text(c) for c in corpus_chunks])
    return encoder


@pytest.fixture
def indexed_store(corpus_chunks, hash_encoder, sparse_encoder):
    """In-memory Qdrant holding the real corpus, built with offline encoders."""

    texts = [embed_text(c) for c in corpus_chunks]
    store = VectorStore(hash_encoder.dimension)
    store.replace(corpus_chunks, hash_encoder.encode(texts), sparse_encoder.encode_documents(texts))
    yield store
    store.close()
