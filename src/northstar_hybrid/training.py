"""Real local LoRA training with Hugging Face PEFT and a hand-written PyTorch loop.

- Prompt serialisation: `prompts.render_training_pair` (native chat template, the same
  prompt the inference paths use; the target is the answer plus the end-of-turn token).
- Response-only loss: prompt and padding positions get label -100, so cross-entropy
  only optimises the answer tokens.
- Only the LoRA matrices on the attention query/value projections are trainable; the
  base model stays frozen and the adapter is saved separately from it.
- Every run writes `training_summary.json` next to the adapter (and a copy to
  `reports/`) with the full configuration, parameter counts, loss history and the
  SHA-256 of the training bytes.

The training loss only shows that the adapter fits 16 examples; whether it helps is
decided on the held-out cases, not here.
"""

import hashlib
import json
import platform
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import Settings
from .datasets import load_training
from .prompts import PROMPT_FORMAT, SYSTEM_PROMPT, render_training_pair

TARGET_MODULES = ("q_proj", "v_proj")
BATCH_SIZE = 2
IGNORE_INDEX = -100  # ignored by PyTorch cross-entropy
SUMMARY_FILE = "training_summary.json"


@dataclass(frozen=True)
class EncodedExample:
    example_id: str
    input_ids: list[int]
    labels: list[int]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def display_path(path: Path, root: Path) -> str:
    """Project-relative POSIX path when possible (an ADAPTER_PATH may point elsewhere)."""

    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def encode_example(
    tokenizer: Any, example_id: str, prompt: str, target: str, max_length: int
) -> EncodedExample:
    """Tokenise prompt + target and mask the prompt; fail loudly instead of truncating."""

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    input_ids = tokenizer.encode(prompt + target, add_special_tokens=False)
    if input_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(f"{example_id}: tokenisation changed the prompt/answer boundary.")
    if len(input_ids) <= len(prompt_ids):
        raise ValueError(f"{example_id}: empty training target.")
    if len(input_ids) > max_length:
        raise ValueError(
            f"{example_id}: {len(input_ids)} tokens exceed MAX_SEQUENCE_LENGTH={max_length}; "
            "shorten the example or raise the limit instead of truncating."
        )
    labels = [IGNORE_INDEX] * len(prompt_ids) + input_ids[len(prompt_ids):]
    return EncodedExample(example_id, input_ids, labels)


def collate(batch: list[EncodedExample], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-pad to the longest example in the batch; padding is masked out of the loss.

    The pad ID may equal the end-of-turn ID, so padding is identified by position
    (attention mask), never by token value: the genuine end token stays supervised.
    """

    width = max(len(e.input_ids) for e in batch)
    input_ids, attention, labels = [], [], []
    for e in batch:
        padding = width - len(e.input_ids)
        input_ids.append(e.input_ids + [pad_id] * padding)
        attention.append([1] * len(e.input_ids) + [0] * padding)
        labels.append(e.labels + [IGNORE_INDEX] * padding)
    return {
        "input_ids": torch.tensor(input_ids),
        "attention_mask": torch.tensor(attention),
        "labels": torch.tensor(labels),
    }


def lora_config(settings: Settings):
    from peft import LoraConfig, TaskType

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=settings.lora_r,
        lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout,
        target_modules=list(TARGET_MODULES),
        bias="none",
    )


def parameter_summary(model: torch.nn.Module) -> dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "trainable": trainable,
        "total": total,
        "trainable_percent": round(100 * trainable / total, 4),
    }


def train_loop(
    model: torch.nn.Module,
    examples: list[EncodedExample],
    *,
    epochs: int,
    learning_rate: float,
    pad_id: int,
    seed: int,
    batch_size: int = BATCH_SIZE,
) -> tuple[list[float], list[float]]:
    """Optimise the trainable (LoRA) parameters; return (epoch mean losses, step losses)."""

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("The model has no trainable parameters; attach the adapter first.")
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    order = torch.Generator().manual_seed(seed)  # reproducible shuffling
    model.train()
    epoch_losses: list[float] = []
    step_losses: list[float] = []
    for epoch in range(epochs):
        current: list[float] = []
        permutation = torch.randperm(len(examples), generator=order).tolist()
        for start in range(0, len(examples), batch_size):
            batch = collate([examples[i] for i in permutation[start:start + batch_size]], pad_id)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in epoch {epoch + 1}; inspect the labels.")
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            current.append(float(loss.detach()))
        step_losses.extend(round(v, 4) for v in current)
        epoch_losses.append(round(sum(current) / len(current), 4))
    model.eval()
    return epoch_losses, step_losses


def load_base(settings: Settings):
    """Tokenizer and frozen float32 base model on CPU (bf16 is slow on laptop CPUs)."""

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        settings.base_model, revision=settings.base_model_revision
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        settings.base_model, revision=settings.base_model_revision, dtype=torch.float32
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    return tokenizer, model


def train_adapter(settings: Settings, *, log=print) -> dict:
    """Train, save the adapter plus training_summary.json, and return the summary."""

    import peft
    import transformers
    from peft import get_peft_model

    set_seed(settings.random_seed)
    tokenizer, base = load_base(settings)
    examples = load_training(settings.training_file)
    encoded = [
        encode_example(tokenizer, e.id, *render_training_pair(tokenizer, e),
                       settings.max_sequence_length)
        for e in examples
    ]  # every example is checked before the first optimisation step
    model = get_peft_model(base, lora_config(settings))
    params = parameter_summary(model)
    non_lora = [n for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    if non_lora:
        raise RuntimeError(f"Non-LoRA parameters are trainable: {non_lora[:3]}")
    log(f"Trainable parameters: {params['trainable']:,} of {params['total']:,} "
        f"({params['trainable_percent']}%)")

    started = time.perf_counter()
    epoch_losses, step_losses = train_loop(
        model, encoded, epochs=settings.train_epochs, learning_rate=settings.learning_rate,
        pad_id=tokenizer.pad_token_id, seed=settings.random_seed,
    )
    seconds = round(time.perf_counter() - started, 1)
    for number, loss in enumerate(epoch_losses, start=1):
        log(f"Epoch {number}/{settings.train_epochs}: mean loss {loss:.4f}")

    out = settings.adapter_path
    out.mkdir(parents=True, exist_ok=True)
    model.peft_config["default"].revision = settings.base_model_revision
    model.save_pretrained(str(out), save_embedding_layers=False)
    tokenizer.save_pretrained(str(out))
    lengths = [len(e.input_ids) for e in encoded]
    supervised = [sum(label != IGNORE_INDEX for label in e.labels) for e in encoded]
    summary = {
        "base_model": settings.base_model,
        "base_model_revision": settings.base_model_revision,
        "training_file": display_path(settings.training_file, settings.project_root),
        "training_sha256": file_sha256(settings.training_file),
        "training_examples": len(encoded),
        "prompt_format": PROMPT_FORMAT,
        "system_prompt": SYSTEM_PROMPT,
        "loss": "response-only (prompt and padding labels = -100)",
        "lora": {
            "target_modules": list(TARGET_MODULES),
            "r": settings.lora_r,
            "alpha": settings.lora_alpha,
            "dropout": settings.lora_dropout,
            "bias": "none",
        },
        "max_sequence_length": settings.max_sequence_length,
        "sequence_tokens": {"min": min(lengths), "max": max(lengths)},
        "supervised_tokens": {"min": min(supervised), "max": max(supervised),
                              "total": sum(supervised)},
        "epochs": settings.train_epochs,
        "batch_size": BATCH_SIZE,
        "optimizer": "AdamW",
        "learning_rate": settings.learning_rate,
        "random_seed": settings.random_seed,
        "parameters": params,
        "epoch_losses": epoch_losses,
        "step_losses": step_losses,
        "train_seconds": seconds,
        "device": "cpu",
        "dtype": "float32",
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "adapter_path": display_path(out, settings.project_root),
        "adapter_bytes": (out / "adapter_model.safetensors").stat().st_size,
    }
    text = json.dumps(summary, indent=2) + "\n"
    (out / SUMMARY_FILE).write_text(text, encoding="utf-8")
    # The adapter folder is git-ignored; this copy keeps the run's evidence in the repo.
    settings.reports_dir.mkdir(exist_ok=True)
    (settings.reports_dir / SUMMARY_FILE).write_text(text, encoding="utf-8")
    log(f"Saved adapter to {summary['adapter_path']} ({summary['adapter_bytes']:,} bytes) "
        f"in {seconds}s")
    return summary
