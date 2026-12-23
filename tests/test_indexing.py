from click.testing import CliRunner

from northstar_hybrid.cli import cli
from northstar_hybrid.config import Settings
from northstar_hybrid.encoders import HashDenseEncoder
from northstar_hybrid.indexing import build_index


def test_build_index_returns_fitted_store():
    store, chunks, sparse = build_index(Settings.from_env(), HashDenseEncoder())
    try:
        assert store.count() == len(chunks) == 16
        assert sparse.avg_len is not None
    finally:
        store.close()


def test_metadata_survives_vector_storage(corpus_chunks):
    # Required metadata: document ID, title, chunk position, source text.
    store, _, _ = build_index(Settings.from_env(), HashDenseEncoder())
    try:
        points, _ = store.client.scroll("northstar_policies", limit=100, with_payload=True)
        payloads = {p.payload["chunk_id"]: p.payload for p in points}
        for chunk in corpus_chunks:
            stored = payloads[chunk.chunk_id]
            for key in ("document_id", "title", "position", "text", "source_path"):
                assert stored[key] == getattr(chunk, key)
    finally:
        store.close()


def test_index_smoke():
    result = CliRunner().invoke(cli, ["index", "--smoke"])

    assert result.exit_code == 0, result.output
    assert "Total chunks: 16" in result.output
    assert '"chunk_id": "account-security-0"' in result.output
