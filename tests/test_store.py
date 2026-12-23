import numpy as np
import pytest

from northstar_hybrid.ingestion import embed_text


def _query(question, hash_encoder, sparse_encoder):
    return hash_encoder.encode([question])[0], sparse_encoder.encode_query(question)


def test_replace_indexes_all_chunks(indexed_store, corpus_chunks):
    assert indexed_store.count() == len(corpus_chunks) == 16


def test_payload_round_trip(indexed_store, corpus_chunks, hash_encoder, sparse_encoder):
    original = next(c for c in corpus_chunks if c.chunk_id == "account-security-1")
    dense, _ = _query(embed_text(original), hash_encoder, sparse_encoder)

    chunk, score = indexed_store.search_dense(dense, limit=1)[0]

    assert chunk == original
    assert score == pytest.approx(1.0, abs=1e-5)


def test_replace_is_idempotent(indexed_store, corpus_chunks, hash_encoder, sparse_encoder):
    texts = [embed_text(c) for c in corpus_chunks]

    indexed_store.replace(
        corpus_chunks, hash_encoder.encode(texts), sparse_encoder.encode_documents(texts)
    )

    assert indexed_store.count() == len(corpus_chunks)


def test_invalid_replace_keeps_old_collection(indexed_store, corpus_chunks, sparse_encoder):
    texts = [embed_text(c) for c in corpus_chunks]
    wrong_shape = np.zeros((len(corpus_chunks), 7), dtype=np.float32)

    with pytest.raises(ValueError):
        indexed_store.replace(corpus_chunks, wrong_shape, sparse_encoder.encode_documents(texts))

    assert indexed_store.count() == len(corpus_chunks)


def test_sparse_returns_only_overlapping_chunks(indexed_store, sparse_encoder):
    hits = indexed_store.search_sparse(sparse_encoder.encode_query("carrier tracking"), 25)

    assert hits
    assert {chunk.document_id for chunk, _ in hits} == {"shipping"}
    assert all(score > 0 for _, score in hits)


def test_hybrid_rrf_score_formula(indexed_store, hash_encoder, sparse_encoder):
    dense, sparse = _query("duplicate payment invoice number", hash_encoder, sparse_encoder)
    dense_first = indexed_store.search_dense(dense, 25)[0][0].chunk_id
    sparse_first = indexed_store.search_sparse(sparse, 25)[0][0].chunk_id
    assert dense_first == sparse_first  # precondition for the exact score below

    hits = indexed_store.search_hybrid(dense, sparse, prefetch_limit=25, limit=3, rrf_k=60)

    chunk, score = hits[0]
    assert chunk.chunk_id == dense_first
    assert score == pytest.approx(2 / 60, rel=1e-4)  # Qdrant ranks from 0: 1/(60+0) twice


def test_stopword_only_query_falls_back_to_dense(indexed_store, hash_encoder, sparse_encoder):
    dense, sparse = _query("what is it", hash_encoder, sparse_encoder)

    assert sparse == ([], [])
    assert indexed_store.search_sparse(sparse, 25) == []
    assert len(indexed_store.search_hybrid(dense, sparse, 25, 3, 60)) == 3


def test_collection_info(indexed_store):
    info = indexed_store.collection_info()

    assert info["collection"] == "northstar_policies"
    assert info["location"] == "memory"
    assert info["dense"] == {"size": 512, "distance": "Cosine"}
    assert info["bm25"] == {"modifier": "idf"}
    assert info["points"] == 16
