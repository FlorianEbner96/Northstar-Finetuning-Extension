"""One answer path for every system: gate -> generate -> validate citations -> status.

Order of checks for every question:
1. empty question                          -> abstained (empty_question)
2. retrieve; no accepted evidence          -> abstained (no_accepted_evidence), no generation
3. generate from the accepted evidence + the response-style line
4. the model replies with the abstention   -> abstained (model_abstained)
5. empty output                            -> rejected  (empty_output)
6. a citation that is not in the context   -> rejected  (unretrieved_citation)
7. no citation at all                      -> rejected  (missing_citation)
8. otherwise                               -> answered

Allowed citations are the document IDs of the accepted hits plus `response-style`,
because the response-style guidance is part of every prompt (and the training data
teaches citing it for style-only replies, see train-style-01).

`base` and `hybrid` run exactly this path on the same hits; only the generator's
adapter differs. `no-rag` (bonus baseline) skips retrieval and the gate and sends the
question alone: there is nothing it may cite, so any citation is rejected as
invented, and an uncited reply counts as answered.

A rejected reply is never shown as the answer: the user sees the abstention
sentence, while `raw_output` keeps the model text for the evaluation.

`latency_ms` covers this call; with `hits` passed in, the shared retrieval is not
counted, so it measures the system-specific part (generation and validation).
"""

import time
from typing import Protocol

from .config import Settings
from .encoders import DenseEncoder
from .generation import Generation, citations_in, is_insufficient
from .indexing import build_index
from .models import Answer, Chunk, Hit, System
from .prompts import INSUFFICIENT_TEXT, STYLE_SOURCE_ID, format_context, style_guidance
from .retrieval import Retriever, accepted_hits

SYSTEMS: tuple[System, ...] = ("base", "hybrid", "no-rag")


class Generator(Protocol):
    name: str  # "base" or "hybrid": which model weights answer

    def generate(self, context: str, question: str) -> Generation: ...


def model_for(system: System) -> str:
    """The generator a system needs: only `hybrid` loads the adapter."""

    return "hybrid" if system == "hybrid" else "base"


def check_output(text: str, allowed: set[str], *, require_citation: bool) -> tuple[str, str | None]:
    """(status, reason) for a generated reply, given the citable source IDs."""

    if is_insufficient(text):
        return "abstained", "model_abstained"
    if not text.strip():
        return "rejected", "empty_output"
    unknown = [c for c in citations_in(text) if c not in allowed]
    if unknown:
        return "rejected", "unretrieved_citation: " + ", ".join(unknown)
    if require_citation and not citations_in(text):
        return "rejected", "missing_citation"
    return "answered", None


class Pipeline:
    """Shared retrieval and validation; generators are passed in per call."""

    def __init__(self, retriever: Retriever, chunks: list[Chunk]) -> None:
        self.retriever = retriever
        self.style_text = style_guidance(chunks)

    @classmethod
    def build(cls, settings: Settings, dense: DenseEncoder) -> "Pipeline":
        store, chunks, sparse = build_index(settings, dense)
        return cls(Retriever(store, dense, sparse, settings), chunks)

    def close(self) -> None:
        self.retriever.store.close()

    def retrieve(self, question: str) -> list[Hit]:
        return self.retriever.retrieve(question)

    def answer(
        self,
        question: str,
        system: System,
        generator: Generator,
        *,
        hits: list[Hit] | None = None,
    ) -> Answer:
        """Answer, abstain or reject. Pass `hits` to reuse one retrieval across systems."""

        if system not in SYSTEMS:
            raise ValueError(f"Unknown system: {system!r}")
        if generator.name != model_for(system):
            raise ValueError(f"System {system!r} needs the {model_for(system)!r} generator, "
                             f"got {generator.name!r}.")
        started = time.perf_counter()

        def result(status, reason, *, generation=None, citations=(), shown=None) -> Answer:
            return Answer(
                question=question,
                system=system,
                answer=INSUFFICIENT_TEXT if shown is None else shown,
                status=status,
                reason=reason,
                citations=list(citations),
                hits=hits or [],
                raw_output=generation.text if generation else "",
                truncated=generation.truncated if generation else False,
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
            )

        if not question.strip():
            hits = []
            return result("abstained", "empty_question")

        if system == "no-rag":
            hits, context, allowed = [], "", set()
        else:
            if hits is None:
                hits = self.retrieve(question)
            accepted = accepted_hits(hits)
            if not accepted:
                return result("abstained", "no_accepted_evidence")
            context = format_context(accepted, self.style_text)
            allowed = {h.document_id for h in accepted} | {STYLE_SOURCE_ID}

        generation = generator.generate(context, question)
        status, reason = check_output(generation.text, allowed,
                                      require_citation=system != "no-rag")
        if status == "answered":
            return result(status, reason, generation=generation,
                          citations=citations_in(generation.text), shown=generation.text)
        return result(status, reason, generation=generation)
