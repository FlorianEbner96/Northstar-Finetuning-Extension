"""One prompt format for LoRA training, baseline RAG and hybrid RAG + LoRA.

The training contexts are lines of `[source-id] text`, always ending with a
`[response-style]` line. Inference renders evidence the same way:

    [<document_id>] <accepted chunk text>      (one line per accepted chunk, RRF order)
    [response-style] <full response-style document>

The response-style guidance is appended for every question and both systems, so the
adapter sees the same layout it was trained on. Accepted response-style chunks are
not repeated in the evidence lines because the full guidance is already there.

Messages go through the model's native chat template. The prompt ends with the
assistant-turn marker; a training target is exactly the text after that prefix.
"""

from typing import Any

from .models import Chunk, TrainingExample

STYLE_SOURCE_ID = "response-style"
INSUFFICIENT_TEXT = "The approved material is insufficient. Escalate for manual review."
SYSTEM_PROMPT = (
    "You are a Northstar support assistant. Answer only from the context. "
    "Cite each policy claim with its source ID in square brackets, for example [refunds]. "
    f"If the context does not answer the question, reply: {INSUFFICIENT_TEXT}"
)
# Recorded in training_summary.json; generation refuses an adapter trained on another format.
PROMPT_FORMAT = "native-chat/context-question/v1"

Messages = list[dict[str, str]]


def style_guidance(chunks: list[Chunk]) -> str:
    """The full response-style document, rebuilt from its chunks in position order."""

    parts = sorted((c for c in chunks if c.document_id == STYLE_SOURCE_ID),
                   key=lambda c: c.position)
    if not parts:
        raise ValueError(f"The knowledge base has no {STYLE_SOURCE_ID!r} document.")
    return " ".join(c.text for c in parts)


def format_context(evidence: list[Chunk], style_text: str) -> str:
    """Evidence lines in retrieval order, then the response-style line."""

    lines = [f"[{c.document_id}] {c.text}" for c in evidence if c.document_id != STYLE_SOURCE_ID]
    lines.append(f"[{STYLE_SOURCE_ID}] {style_text}")
    return "\n".join(lines)


def user_content(context: str, question: str) -> str:
    # An empty context is the optional no-retrieval baseline: the question alone.
    if not context:
        return f"Question: {question}"
    return f"Context:\n{context}\n\nQuestion: {question}"


def build_messages(context: str, question: str) -> Messages:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content(context, question)},
    ]


def _render(tokenizer: Any, messages: Messages, *, generation_prompt: bool) -> str:
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=generation_prompt
    )
    if not isinstance(text, str):
        raise TypeError("Expected the chat template to render text.")
    return text


def render_prompt(tokenizer: Any, context: str, question: str) -> str:
    """Inference prompt, ending with the assistant-turn marker."""

    return _render(tokenizer, build_messages(context, question), generation_prompt=True)


def render_training_pair(tokenizer: Any, example: TrainingExample) -> tuple[str, str]:
    """(prompt, target) for one training example; prompt == the inference prompt."""

    prompt = render_prompt(tokenizer, example.context, example.question)
    messages = build_messages(example.context, example.question)
    messages.append({"role": "assistant", "content": example.answer})
    full = _render(tokenizer, messages, generation_prompt=False)
    if not full.startswith(prompt):
        raise ValueError("The chat template does not preserve the inference prefix.")
    # The target keeps the template's end-of-turn marker, so the model learns to stop.
    return prompt, full[len(prompt):]
