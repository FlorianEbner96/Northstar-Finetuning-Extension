import pytest

from northstar_hybrid.config import Settings
from northstar_hybrid.datasets import load_training, parse_context
from northstar_hybrid.prompts import (
    INSUFFICIENT_TEXT,
    SYSTEM_PROMPT,
    build_messages,
    format_context,
    render_prompt,
    render_training_pair,
    style_guidance,
)


class ChatMLTokenizer:
    """Offline stand-in for SmolLM2's ChatML chat template."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")


@pytest.fixture(scope="module")
def style(corpus_chunks):
    return style_guidance(corpus_chunks)


def test_style_guidance_is_the_full_document_in_order(style):
    assert style.startswith("Start with the direct answer.")
    assert "Cite every policy claim" in style
    assert style.endswith("escalate for manual review.")


def test_context_matches_training_layout(corpus_chunks, style):
    evidence = [c for c in corpus_chunks if c.chunk_id in ("shipping-0", "shipping-1")]

    context = format_context(evidence, style)

    # Same `[id] text` lines as the training contexts, response-style last.
    assert [source for source, _ in parse_context(context)] == [
        "shipping", "shipping", "response-style",
    ]
    assert context.splitlines()[0] == f"[shipping] {evidence[0].text}"


def test_retrieved_style_chunks_are_not_duplicated(corpus_chunks, style):
    evidence = [c for c in corpus_chunks if c.document_id in ("refunds", "response-style")]

    context = format_context(evidence, style)

    assert context.count("[response-style]") == 1


def test_training_contexts_parse_like_inference_contexts():
    for example in load_training(Settings.from_env().training_file):
        sources = [source for source, _ in parse_context(example.context)]
        assert sources[-1] == "response-style"


def test_messages_carry_system_prompt_context_and_question():
    messages = build_messages("[refunds] A.", "Can I get a refund?")

    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert messages[1]["content"] == "Context:\n[refunds] A.\n\nQuestion: Can I get a refund?"
    assert INSUFFICIENT_TEXT in SYSTEM_PROMPT


def test_empty_context_is_question_only():
    assert build_messages("", "Hi?")[1]["content"] == "Question: Hi?"


def test_training_pair_prompt_equals_inference_prompt():
    tokenizer = ChatMLTokenizer()
    example = load_training(Settings.from_env().training_file)[0]

    prompt, target = render_training_pair(tokenizer, example)

    assert prompt == render_prompt(tokenizer, example.context, example.question)
    assert prompt.endswith("<|im_start|>assistant\n")
    assert target == example.answer + "<|im_end|>\n"


def test_template_that_changes_prefix_is_rejected():
    class Broken(ChatMLTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            text = super().apply_chat_template(messages, tokenize, add_generation_prompt)
            return text if add_generation_prompt else text.upper()

    example = load_training(Settings.from_env().training_file)[0]
    with pytest.raises(ValueError, match="prefix"):
        render_training_pair(Broken(), example)


@pytest.mark.model
def test_real_tokenizer_keeps_prompt_answer_boundary():
    from transformers import AutoTokenizer

    settings = Settings.from_env()
    tokenizer = AutoTokenizer.from_pretrained(
        settings.base_model, revision=settings.base_model_revision
    )
    for example in load_training(settings.training_file):
        prompt, target = render_training_pair(tokenizer, example)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        full_ids = tokenizer.encode(prompt + target, add_special_tokens=False)
        assert full_ids[: len(prompt_ids)] == prompt_ids
        assert len(full_ids) <= settings.max_sequence_length
        assert SYSTEM_PROMPT in prompt  # our system prompt replaces the template default
        assert target.strip().endswith("<|im_end|>")
