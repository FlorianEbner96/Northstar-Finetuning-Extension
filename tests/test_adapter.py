import dataclasses
import json

import pytest
import torch

from northstar_hybrid.adapter import (
    AdapterProvenanceError,
    attach_adapter,
    provenance_problems,
    read_summary,
    verify_adapter,
)
from northstar_hybrid.config import Settings
from northstar_hybrid.prompts import PROMPT_FORMAT, SYSTEM_PROMPT
from northstar_hybrid.training import SUMMARY_FILE, file_sha256, lora_config


@pytest.fixture
def settings(tmp_path):
    real = Settings.from_env()
    return dataclasses.replace(real, adapter_path=tmp_path / "adapter")


def matching_summary(settings: Settings) -> dict:
    return {
        "base_model": settings.base_model,
        "base_model_revision": settings.base_model_revision,
        "training_sha256": file_sha256(settings.training_file),
        "prompt_format": PROMPT_FORMAT,
        "system_prompt": SYSTEM_PROMPT,
    }


def write_adapter(settings: Settings, summary: dict) -> None:
    settings.adapter_path.mkdir(parents=True)
    (settings.adapter_path / "adapter_model.safetensors").write_bytes(b"weights")
    (settings.adapter_path / SUMMARY_FILE).write_text(json.dumps(summary), encoding="utf-8")


def test_matching_summary_has_no_problems(settings):
    assert provenance_problems(matching_summary(settings), settings) == []


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("base_model", "HuggingFaceTB/SmolLM2-360M-Instruct"),
        ("base_model_revision", "main"),
        ("training_sha256", "0" * 64),
        ("prompt_format", "completion/v0"),
        ("system_prompt", "You are helpful."),
    ],
)
def test_each_mismatch_is_reported(settings, key, value):
    summary = matching_summary(settings) | {key: value}

    problems = provenance_problems(summary, settings)

    assert len(problems) == 1 and problems[0].startswith(key)


def test_legacy_summary_without_fields_is_rejected(settings):
    assert len(provenance_problems({}, settings)) == 5


def test_missing_adapter_asks_for_training(settings):
    with pytest.raises(AdapterProvenanceError, match="run `train`"):
        read_summary(settings.adapter_path)


def test_verify_adapter_accepts_match_and_rejects_changed_data(settings):
    write_adapter(settings, matching_summary(settings))
    assert verify_adapter(settings)["prompt_format"] == PROMPT_FORMAT

    stale = dataclasses.replace(settings, adapter_path=settings.adapter_path.parent / "stale")
    write_adapter(stale, matching_summary(settings) | {"training_sha256": "f" * 64})
    with pytest.raises(AdapterProvenanceError, match="training_sha256"):
        verify_adapter(stale)


def _tiny_base():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
                         max_position_embeddings=32)
    return LlamaForCausalLM(config).eval()


def test_attach_adapter_restores_trained_weights_frozen(tmp_path, settings):
    from peft import get_peft_model

    trained = get_peft_model(_tiny_base(), lora_config(settings))
    with torch.no_grad():  # LoRA B starts at zero; give it a visible update
        for name, param in trained.named_parameters():
            if "lora_B" in name:
                param.add_(0.5)
    trained.eval()
    trained.save_pretrained(str(tmp_path / "tiny"))
    ids = torch.tensor([[1, 2, 3, 4]])

    reloaded = attach_adapter(_tiny_base(), tmp_path / "tiny")

    with torch.no_grad():
        assert torch.allclose(reloaded(ids).logits, trained(ids).logits, atol=1e-6)
        assert not torch.allclose(reloaded(ids).logits, _tiny_base()(ids).logits)
    assert not any(p.requires_grad for p in reloaded.parameters())


@pytest.mark.model
def test_real_adapter_reloads_and_changes_logits():
    from northstar_hybrid.adapter import load_for_inference

    real = Settings.from_env()
    if not (real.adapter_path / SUMMARY_FILE).exists():
        pytest.skip("No trained adapter; run `train` first.")
    tokenizer, base = load_for_inference(real, with_adapter=False)
    _, hybrid = load_for_inference(real, with_adapter=True)
    ids = tokenizer("Standard shipping takes", return_tensors="pt")

    with torch.no_grad():
        assert not torch.allclose(base(**ids).logits, hybrid(**ids).logits)
