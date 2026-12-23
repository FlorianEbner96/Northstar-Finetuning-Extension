import numpy as np
import pytest

from northstar_hybrid.encoders import (
    STOPWORDS,
    BM25SparseEncoder,
    HashDenseEncoder,
    SentenceTransformerEncoder,
    term_index,
    tokenize,
)


def test_tokenize_keeps_negations_and_codes():
    tokens = tokenize("Never send tokens; it does not expire. HTTP 429 multi-factor status")

    for expected in ("never", "not", "does", "429", "multi-factor", "token", "status"):
        assert expected in tokens
    assert "it" not in tokens
    assert not {"never", "not", "no", "does", "without"} & STOPWORDS


def test_query_vector_unique_terms_value_one():
    encoder = BM25SparseEncoder()
    encoder.fit(["refund invoice"])

    indices, values = encoder.encode_query("refund refund invoice")

    assert len(indices) == 2
    assert values == [1.0, 1.0]
    assert indices == sorted(indices)
    assert set(indices) == {term_index("refund"), term_index("invoice")}


def test_bm25_saturation_and_length_norm():
    encoder = BM25SparseEncoder(k1=1.2, b=0.75)
    encoder.fit(["refund alpha", "beta gamma"])  # average length = 2 tokens

    def refund_weight(text: str) -> float:
        indices, values = encoder.encode_documents([text])[0]
        return dict(zip(indices, values, strict=True))[term_index("refund")]

    # Same length (2 tokens): saying "refund" twice must weigh less than double.
    assert refund_weight("refund refund") < 2 * refund_weight("refund alpha")
    # Same count (once): a longer document is normalized down.
    assert refund_weight("refund alpha beta gamma delta") < refund_weight("refund alpha")


def test_encode_before_fit_raises():
    with pytest.raises(RuntimeError):
        BM25SparseEncoder().encode_documents(["refund"])


def test_hash_dense_is_normalized():
    encoder = HashDenseEncoder()

    vectors = encoder.encode(["refund invoice", "refund invoice"])

    assert vectors.shape == (2, 512)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.array_equal(vectors[0], vectors[1])
    assert "test only" in encoder.name


@pytest.mark.model
def test_minilm_dimension():
    from northstar_hybrid.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_EMBEDDING_REVISION

    encoder = SentenceTransformerEncoder(DEFAULT_EMBEDDING_MODEL, DEFAULT_EMBEDDING_REVISION)

    assert encoder.dimension == 384
    assert np.allclose(np.linalg.norm(encoder.encode(["refund"]), axis=1), 1.0)
