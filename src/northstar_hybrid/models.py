"""Typed records shared by data validation, retrieval, training, generation and evaluation."""

from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["answered", "abstained", "rejected"]
System = Literal["base", "hybrid", "no-rag"]


class Chunk(BaseModel):
    """One independently retrievable passage with its citation metadata."""

    chunk_id: str
    document_id: str
    title: str
    section: str | None = None
    position: int
    text: str
    word_count: int
    source_path: str
    content_sha256: str


class Hit(Chunk):
    """A retrieved chunk with the evidence from both retrieval legs."""

    rrf_score: float = 0.0
    dense_score: float = 0.0
    dense_rank: int | None = None
    bm25_score: float = 0.0
    bm25_rank: int | None = None
    accepted: bool = False


class TrainingExample(BaseModel):
    """One supervised context-following reply for LoRA training."""

    id: str = Field(min_length=1)
    reference_ids: list[str] = Field(min_length=1)
    context: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class EvalCase(BaseModel):
    """One labelled question from the calibration or held-out evaluation set."""

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_sources: list[str]
    required_terms: list[str] = Field(default_factory=list)
    forbidden_terms: list[str] = Field(default_factory=list)
    should_abstain: bool


class Answer(BaseModel):
    """The answer contract shared by the CLI and the evaluation."""

    question: str
    system: System
    answer: str
    status: Status
    reason: str | None = None
    citations: list[str] = Field(default_factory=list)
    hits: list[Hit] = Field(default_factory=list)
    raw_output: str = ""  # the model's own text, kept even when the answer is rejected
    truncated: bool = False
    latency_ms: float = 0.0
