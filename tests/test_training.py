import pytest
import torch

from northstar_hybrid.config import Settings
from northstar_hybrid.training import (
    IGNORE_INDEX,
    collate,
    encode_example,
    lora_config,
    parameter_summary,
    train_loop,
)


class CharTokenizer:
    """Offline stand-in: one token per character."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 250 + 1 for c in text]


def test_encode_masks_prompt_and_keeps_answer():
    encoded = encode_example(CharTokenizer(), "t1", "ab", "cd", max_length=10)

    assert encoded.input_ids == [ord("a") % 250 + 1, ord("b") % 250 + 1,
                                 ord("c") % 250 + 1, ord("d") % 250 + 1]
    assert encoded.labels == [IGNORE_INDEX, IGNORE_INDEX, *encoded.input_ids[2:]]


def test_encode_rejects_overlong_instead_of_truncating():
    with pytest.raises(ValueError, match="MAX_SEQUENCE_LENGTH"):
        encode_example(CharTokenizer(), "t1", "abcd", "efgh", max_length=6)


def test_encode_rejects_empty_target():
    with pytest.raises(ValueError, match="empty"):
        encode_example(CharTokenizer(), "t1", "abcd", "", max_length=10)


def test_encode_rejects_boundary_change():
    class Merging(CharTokenizer):
        def encode(self, text, add_special_tokens=False):
            return [999] if text == "abcd" else super().encode(text)

    with pytest.raises(ValueError, match="boundary"):
        encode_example(Merging(), "t1", "ab", "cd", max_length=10)


def test_collate_pads_by_position_not_token_value():
    tok = CharTokenizer()
    short = encode_example(tok, "a", "p", "x", 10)
    long = encode_example(tok, "b", "pp", "xyz", 10)
    pad_id = short.input_ids[-1]  # pad ID equal to a real answer token, like EOS

    batch = collate([short, long], pad_id=pad_id)

    assert batch["input_ids"].shape == (2, 5)
    assert batch["attention_mask"][0].tolist() == [1, 1, 0, 0, 0]
    # The genuine final answer token stays supervised although it equals the pad ID.
    assert batch["labels"][0].tolist() == [IGNORE_INDEX, pad_id, IGNORE_INDEX, IGNORE_INDEX,
                                           IGNORE_INDEX]


@pytest.fixture
def tiny_lora_model(tmp_path):
    from peft import get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=256, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                         max_position_embeddings=64)
    return get_peft_model(LlamaForCausalLM(config), lora_config(Settings.from_env(tmp_path)))


def test_only_lora_parameters_are_trainable(tiny_lora_model):
    trainable = [n for n, p in tiny_lora_model.named_parameters() if p.requires_grad]

    assert trainable and all("lora_" in n for n in trainable)
    assert any("q_proj" in n for n in trainable) and any("v_proj" in n for n in trainable)
    summary = parameter_summary(tiny_lora_model)
    assert 0 < summary["trainable"] < summary["total"]


def test_train_loop_runs_real_optimisation(tiny_lora_model):
    tok = CharTokenizer()
    examples = [encode_example(tok, f"t{i}", "question ", f"answer {i}", 64) for i in range(4)]
    frozen = {n: p.detach().clone() for n, p in tiny_lora_model.named_parameters()
              if not p.requires_grad}
    lora_before = {n: p.detach().clone() for n, p in tiny_lora_model.named_parameters()
                   if p.requires_grad}

    epoch_losses, step_losses = train_loop(
        tiny_lora_model, examples, epochs=15, learning_rate=1e-2, pad_id=0, seed=0
    )

    assert len(epoch_losses) == 15 and len(step_losses) == 30
    assert epoch_losses[-1] < epoch_losses[0]
    params = dict(tiny_lora_model.named_parameters())
    assert all(torch.equal(params[n], v) for n, v in frozen.items())  # base stays frozen
    assert any(not torch.equal(params[n], v) for n, v in lora_before.items())


def test_train_loop_is_reproducible(tmp_path):
    from peft import get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    def run():
        torch.manual_seed(0)
        config = LlamaConfig(vocab_size=256, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=4,
                             num_key_value_heads=4, max_position_embeddings=64)
        model = get_peft_model(LlamaForCausalLM(config),
                               lora_config(Settings.from_env(tmp_path)))
        examples = [encode_example(CharTokenizer(), f"t{i}", "q ", f"a{i}", 64)
                    for i in range(4)]
        return train_loop(model, examples, epochs=2, learning_rate=1e-2, pad_id=0, seed=3)

    assert run() == run()


def test_train_loop_requires_trainable_parameters():
    model = torch.nn.Linear(2, 2)
    for p in model.parameters():
        p.requires_grad = False

    with pytest.raises(ValueError, match="trainable"):
        train_loop(model, [], epochs=1, learning_rate=1e-3, pad_id=0, seed=0)
