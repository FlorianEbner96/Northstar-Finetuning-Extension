"""Build the Qdrant index from the unchanged source documents.

Every call rebuilds the collection from scratch, so the index can always be
reproduced from `data/knowledge_base/` alone.
"""

from .config import Settings
from .encoders import BM25SparseEncoder, DenseEncoder
from .ingestion import chunk_documents, embed_text, load_documents
from .models import Chunk
from .store import VectorStore


def build_index(
    settings: Settings, dense: DenseEncoder
) -> tuple[VectorStore, list[Chunk], BM25SparseEncoder]:
    """Load, chunk, encode (dense + BM25) and (re)create the collection."""

    chunks = chunk_documents(load_documents(settings.knowledge_base_dir, settings.project_root))
    texts = [embed_text(chunk) for chunk in chunks]
    sparse = BM25SparseEncoder()
    sparse.fit(texts)
    store = VectorStore(dense.dimension, path=settings.storage_path)
    try:
        store.replace(chunks, dense.encode(texts), sparse.encode_documents(texts))
    except Exception:
        store.close()
        raise
    return store, chunks, sparse
