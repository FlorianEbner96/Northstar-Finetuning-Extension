"""Qdrant collection with a dense and a sparse (BM25) vector per chunk.

Hybrid search runs inside Qdrant: two prefetch legs (dense, bm25) fused with
Reciprocal Rank Fusion. Qdrant ranks from 0, so a chunk ranked first in both
legs scores 2 / rrf_k.
"""

from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models

from .encoders import SparseVec
from .models import Chunk

COLLECTION = "northstar_policies"
DENSE = "dense"
SPARSE = "bm25"


class VectorStore:
    """Owns one Qdrant client in local mode: a folder on disk, or in-memory."""

    def __init__(self, dense_dim: int, *, path: Path | None = None):
        self.dense_dim = dense_dim
        if path is not None:
            self.client = QdrantClient(path=str(path))
            self.location = path.as_posix()
        else:
            self.client = QdrantClient(":memory:")
            self.location = "memory"

    def replace(self, chunks: list[Chunk], dense: np.ndarray, sparse: list[SparseVec]) -> None:
        """Rebuild the collection from scratch; validate first so a bad call changes nothing."""

        if not chunks or len(sparse) != len(chunks):
            raise ValueError("Provide one sparse vector per chunk, and at least one chunk.")
        if dense.shape != (len(chunks), self.dense_dim) or not np.isfinite(dense).all():
            raise ValueError(
                f"Dense vectors must be finite, shape ({len(chunks)}, {self.dense_dim})."
            )
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise ValueError("Chunk IDs must be unique.")

        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self.client.create_collection(
            COLLECTION,
            vectors_config={
                DENSE: models.VectorParams(size=self.dense_dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        self.client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, chunk.chunk_id)),
                    vector={
                        DENSE: vector.tolist(),
                        SPARSE: models.SparseVector(indices=indices, values=values),
                    },
                    payload=chunk.model_dump(mode="json"),
                )
                for chunk, vector, (indices, values) in zip(chunks, dense, sparse, strict=True)
            ],
        )

    @staticmethod
    def _results(response: models.QueryResponse) -> list[tuple[Chunk, float]]:
        return [(Chunk.model_validate(p.payload), float(p.score)) for p in response.points]

    def search_dense(self, vector: np.ndarray, limit: int) -> list[tuple[Chunk, float]]:
        """Semantic search: cosine similarity on the dense vectors."""

        response = self.client.query_points(
            COLLECTION, query=vector.tolist(), using=DENSE, limit=limit, with_payload=True
        )
        return self._results(response)

    def search_sparse(self, vector: SparseVec, limit: int) -> list[tuple[Chunk, float]]:
        """Keyword search: BM25 (Qdrant applies the IDF part)."""

        indices, values = vector
        response = self.client.query_points(
            COLLECTION,
            query=models.SparseVector(indices=indices, values=values),
            using=SPARSE,
            limit=limit,
            with_payload=True,
        )
        return self._results(response)

    def search_hybrid(
        self, dense: np.ndarray, sparse: SparseVec, prefetch_limit: int, limit: int, rrf_k: int
    ) -> list[tuple[Chunk, float]]:
        """Both searches inside Qdrant, merged by Reciprocal Rank Fusion."""

        response = self.client.query_points(
            COLLECTION,
            prefetch=[
                models.Prefetch(query=dense.tolist(), using=DENSE, limit=prefetch_limit),
                models.Prefetch(
                    query=models.SparseVector(indices=sparse[0], values=sparse[1]),
                    using=SPARSE,
                    limit=prefetch_limit,
                ),
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=rrf_k)),
            limit=limit,
            with_payload=True,
        )
        return self._results(response)

    def count(self) -> int:
        return self.client.count(COLLECTION, exact=True).count

    def collection_info(self) -> dict:
        """Configuration summary for the index command and the report."""

        info = self.client.get_collection(COLLECTION)
        dense = info.config.params.vectors[DENSE]
        sparse = info.config.params.sparse_vectors[SPARSE]
        return {
            "collection": COLLECTION,
            "location": self.location,
            DENSE: {"size": dense.size, "distance": dense.distance.value},
            SPARSE: {"modifier": sparse.modifier.value},
            "points": self.count(),
        }

    def close(self) -> None:
        self.client.close()
