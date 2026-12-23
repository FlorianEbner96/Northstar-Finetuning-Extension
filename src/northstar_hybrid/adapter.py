"""Load the base model with or without the trained LoRA adapter, for inference.

Both systems load the same pinned base checkpoint and the same base tokenizer; the
hybrid system additionally loads the adapter weights. Before that, the adapter's
`training_summary.json` must match the current setup (provenance check), otherwise
results could silently come from an adapter trained on other data, another base
model or another prompt format. Rerun `train` when the check fails.
"""

import json
from pathlib import Path
from typing import Any

import torch

from .config import Settings
from .prompts import PROMPT_FORMAT, SYSTEM_PROMPT
from .training import SUMMARY_FILE, file_sha256, load_base


class AdapterProvenanceError(RuntimeError):
    """The saved adapter does not match the current data, base model or prompt format."""


def read_summary(adapter_path: Path) -> dict:
    path = adapter_path / SUMMARY_FILE
    if not (adapter_path / "adapter_model.safetensors").exists() or not path.exists():
        raise AdapterProvenanceError(
            f"No trained adapter with {SUMMARY_FILE} at {adapter_path}; run `train` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def provenance_problems(summary: dict, settings: Settings) -> list[str]:
    """Every mismatch between the adapter's training record and the current setup."""

    expected = {
        "base_model": settings.base_model,
        "base_model_revision": settings.base_model_revision,
        "training_sha256": file_sha256(settings.training_file),
        "prompt_format": PROMPT_FORMAT,
        "system_prompt": SYSTEM_PROMPT,
    }
    return [
        f"{key}: adapter has {summary.get(key)!r}, current setup has {value!r}"
        for key, value in expected.items()
        if summary.get(key) != value
    ]


def verify_adapter(settings: Settings) -> dict:
    """Return the training summary, or raise if the adapter must be retrained."""

    summary = read_summary(settings.adapter_path)
    problems = provenance_problems(summary, settings)
    if problems:
        raise AdapterProvenanceError(
            "Adapter does not match the current setup; rerun `train`.\n  "
            + "\n  ".join(problems)
        )
    return summary


def attach_adapter(base: torch.nn.Module, adapter_path: Path) -> torch.nn.Module:
    """Wrap a base model with saved LoRA weights, frozen for inference."""

    from peft import PeftModel

    model = PeftModel.from_pretrained(base, str(adapter_path), is_trainable=False)
    model.eval()
    return model


def load_for_inference(settings: Settings, *, with_adapter: bool) -> tuple[Any, torch.nn.Module]:
    """(tokenizer, model): the unchanged base model, or base + verified adapter."""

    if with_adapter:
        verify_adapter(settings)  # fail before loading anything heavy
    tokenizer, model = load_base(settings)
    model.config.use_cache = True  # training disables the KV cache; generation wants it
    if with_adapter:
        model = attach_adapter(model, settings.adapter_path)
    model.eval()
    return tokenizer, model
