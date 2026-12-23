import dataclasses

import pytest
import torch

from northstar_hybrid.config import Settings
from northstar_hybrid.generation import (
    LocalGenerator,
    answer_text,
    citations_in,
    is_insufficient,
)
from northstar_hybrid.prompts import INSUFFICIENT_TEXT

EOS = 2


class CharChatTokenizer:
    """Offline stand-in: ChatML template, one token per character, EOS id 2."""

    eos_token_id = EOS

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        ids = torch.tensor([[ord(c) % 200 + 3 for c in text]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(int(i)) for i in ids if not (skip_special_tokens and int(i) == EOS))


def tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=256, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
                         max_position_embeddings=1024, eos_token_id=EOS, pad_token_id=EOS)
    return LlamaForCausalLM(config).eval()


@pytest.fixture
def settings(tmp_path):
    return dataclasses.replace(Settings.from_env(tmp_path), max_sequence_length=600,
                               max_new_tokens=5)


def generator(settings, with_adapter=False):
    return LocalGenerator(settings, with_adapter=with_adapter,
                          tokenizer=CharChatTokenizer(), model=tiny_model())


# --- citation helpers ----------------------------------------------------------


def test_citations_in_splits_groups_and_keeps_order():
    assert citations_in("A [shipping]. B [refunds, shipping]. C [shipping]") == [
        "shipping", "refunds",
    ]


def test_answer_text_drops_brackets():
    assert answer_text("Takes two days. [shipping]") == "Takes two days."
    assert answer_text("[shipping]") == ""


@pytest.mark.parametrize(
    "text",
    [
        INSUFFICIENT_TEXT,
        "the approved material is insufficient.",
        "The approved material is insufficient [response-style]. Please escalate.",
    ],
)
def test_abstention_reply_is_recognised(text):
    assert is_insufficient(text)


def test_ordinary_answer_is_not_an_abstention():
    assert not is_insufficient("Express shipping takes one to two business days. [shipping]")


def test_echoed_style_guidance_is_not_an_abstention():
    echo = ("Start with the direct answer. If the retrieved evidence does not answer the "
            "question, say that the approved material is insufficient and escalate.")
    assert not is_insufficient(echo)


# --- generator ----------------------------------------------------------------------


def test_generator_names_follow_the_adapter_flag(settings):
    assert generator(settings).name == "base"
    assert generator(settings, with_adapter=True).name == "hybrid"


def test_generator_requires_tokenizer_and_model_together(settings):
    with pytest.raises(ValueError):
        LocalGenerator(settings, with_adapter=False, tokenizer=CharChatTokenizer())


def test_generation_is_greedy_and_deterministic(settings):
    first = generator(settings).generate("[shipping] Two days.", "How fast?")
    second = generator(settings).generate("[shipping] Two days.", "How fast?")

    assert first.text == second.text
    assert first.prompt_tokens > 0 and first.latency_ms >= 0


def test_budget_exhaustion_is_flagged_as_truncated(settings):
    result = generator(settings).generate("[shipping] Two days.", "How fast?")

    # The random tiny model never emits EOS within 5 tokens.
    assert result.new_tokens == 5
    assert result.truncated


def test_overlong_prompt_fails_instead_of_truncating(settings):
    tight = dataclasses.replace(settings, max_sequence_length=50)

    with pytest.raises(ValueError, match="MAX_SEQUENCE_LENGTH"):
        generator(tight).generate("[shipping] " + "x" * 100, "How fast?")


@pytest.mark.model
def test_real_base_and_hybrid_answer_the_same_prompt():
    real = Settings.from_env()
    context = "[shipping] Express shipping usually takes one to two business days."
    results = [LocalGenerator(real, with_adapter=flag).generate(context, "How fast is express?")
               for flag in (False, True)]

    assert all(r.text and r.prompt_tokens == results[0].prompt_tokens for r in results)
