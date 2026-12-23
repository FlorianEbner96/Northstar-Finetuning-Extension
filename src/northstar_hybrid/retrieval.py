"""Retrieval: dense, BM25 or hybrid ordering, per-leg evidence, evidence gate.

RRF decides the ORDER of hits, but an RRF score is not a similarity: it only
reflects rank positions, so it cannot say whether anything relevant was found.
The gate therefore uses the two raw leg scores instead: a chunk is accepted as
evidence only if it is semantically close (dense cosine) AND shares at least one
real keyword with the question (BM25 > threshold). A question with no accepted
hit must abstain instead of answering from the nearest weak match.

Baseline RAG and hybrid RAG + LoRA share one Retriever, so both systems always
see identical evidence.
"""

from typing import Literal

from .config import Settings
from .encoders import BM25SparseEncoder, DenseEncoder
from .models import Chunk, Hit
from .store import VectorStore

Mode = Literal["hybrid", "dense", "bm25"]


def passes_gate(hit: Hit, min_dense: float, min_bm25: float) -> bool:
    """Semantic closeness AND lexical overlap (strict, so 0.0 means 'any shared term')."""

    return hit.dense_score >= min_dense and hit.bm25_score > min_bm25


def accepted_hits(hits: list[Hit]) -> list[Hit]:
    return [hit for hit in hits if hit.accepted]


class Retriever:
    """Runs both retrieval legs and returns explained, gated hits."""

    def __init__(
        self,
        store: VectorStore,
        dense: DenseEncoder,
        sparse: BM25SparseEncoder,
        settings: Settings,
    ) -> None:
        self.store = store
        self.dense = dense
        self.sparse = sparse
        self.settings = settings

    def retrieve(
        self,
        question: str,
        mode: Mode = "hybrid",
        *,
        min_dense_score: float | None = None,
        min_bm25_score: float | None = None,
    ) -> list[Hit]:
        """Return the top-k hits with leg ranks/scores and gate flags."""

        if mode not in ("hybrid", "dense", "bm25"):
            raise ValueError(f"Unknown retrieval mode: {mode!r}")
        s = self.settings
        dense_vec = self.dense.encode([question])[0]
        sparse_vec = self.sparse.encode_query(question)

        # Both legs over the whole candidate pool: rank (1-based) and raw score per chunk.
        dense_leg = self.store.search_dense(dense_vec, s.candidate_k)
        bm25_leg = self.store.search_sparse(sparse_vec, s.candidate_k)
        dense_by_id = {c.chunk_id: (rank, score) for rank, (c, score) in enumerate(dense_leg, 1)}
        bm25_by_id = {c.chunk_id: (rank, score) for rank, (c, score) in enumerate(bm25_leg, 1)}

        ordered: list[tuple[Chunk, float]]
        if mode == "hybrid":
            ordered = self.store.search_hybrid(dense_vec, sparse_vec, s.candidate_k, s.top_k, s.rrf_k)
        else:
            leg = dense_leg if mode == "dense" else bm25_leg
            ordered = [(chunk, 0.0) for chunk, _ in leg[: s.top_k]]

        min_dense = s.min_dense_score if min_dense_score is None else min_dense_score
        min_bm25 = s.min_bm25_score if min_bm25_score is None else min_bm25_score
        hits = []
        for chunk, rrf_score in ordered:
            dense_rank, dense_score = dense_by_id.get(chunk.chunk_id, (None, 0.0))
            bm25_rank, bm25_score = bm25_by_id.get(chunk.chunk_id, (None, 0.0))
            hit = Hit(
                **chunk.model_dump(),
                rrf_score=rrf_score,
                dense_score=dense_score,
                dense_rank=dense_rank,
                bm25_score=bm25_score,
                bm25_rank=bm25_rank,
            )
            hit.accepted = passes_gate(hit, min_dense, min_bm25)
            hits.append(hit)
        return hits
