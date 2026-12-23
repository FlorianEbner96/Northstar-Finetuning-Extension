"""Local generation for both systems, plus the citation helpers that check its output.

`LocalGenerator(with_adapter=False)` is the baseline RAG generator (unchanged base
model); `LocalGenerator(with_adapter=True)` is the hybrid generator (base + verified
LoRA adapter). Everything else is identical: tokenizer, prompt (`prompts.py`), greedy
decoding and token budget, so the adapter is the only intended model difference.

Whatever the model writes is untrusted output: the pipeline checks the citations
before an answer is accepted.
"""

import re
import time
from dataclasses import dataclass
from typing import Any

import torch

from .config import Settings
from .prompts import render_prompt

CITATION_PATTERN = re.compile(r"\[([^\[\]]*)\]")
# The start of the instructed abstention sentence; the escalation tail is optional
# because a small model may drop or rephrase it.
_INSUFFICIENT_CORE = "the approved material is insufficient"


def citations_in(text: str) -> list[str]:
    """Ordered unique source IDs; grouped citations like [a, b] are split."""

    return list(
        dict.fromkeys(
            part.strip() for group in CITATION_PATTERN.findall(text) for part in group.split(",")
        )
    )


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", CITATION_PATTERN.sub("", text).lower()))


def is_insufficient(text: str) -> bool:
    """Recognise the instructed abstention reply despite case, punctuation or citations.

    The reply must START with it: the response-style guidance itself contains the
    phrase ("say that the approved material is insufficient"), so a model that echoes
    the guidance has not abstained.
    """

    return _normalize(text).startswith(_normalize(_INSUFFICIENT_CORE))


def answer_text(text: str) -> str:
    """The answer without its citation brackets."""

    return CITATION_PATTERN.sub("", text).strip()


@dataclass(frozen=True)
class Generation:
    text: str
    truncated: bool  # the token budget ran out before the end-of-turn token
    prompt_tokens: int
    new_tokens: int
    latency_ms: float


class LocalGenerator:
    """Greedy generation with the base model, optionally with the LoRA adapter."""

    def __init__(
        self,
        settings: Settings,
        *,
        with_adapter: bool,
        tokenizer: Any | None = None,
        model: torch.nn.Module | None = None,
    ) -> None:
        if (tokenizer is None) != (model is None):
            raise ValueError("Inject both tokenizer and model, or neither.")
        if tokenizer is None:
            from .adapter import load_for_inference  # heavy imports only when needed

            tokenizer, model = load_for_inference(settings, with_adapter=with_adapter)
        self.settings = settings
        self.with_adapter = with_adapter
        self.name = "hybrid" if with_adapter else "base"
        self.tokenizer = tokenizer
        self.model = model

    def generate(self, context: str, question: str) -> Generation:
        s = self.settings
        prompt = render_prompt(self.tokenizer, context, question)
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        prompt_tokens = int(encoded["input_ids"].shape[1])
        if prompt_tokens + s.max_new_tokens > s.max_sequence_length:
            raise ValueError(
                f"Prompt of {prompt_tokens} tokens + MAX_NEW_TOKENS={s.max_new_tokens} exceeds "
                f"MAX_SEQUENCE_LENGTH={s.max_sequence_length}; shorten the evidence or raise "
                "the limit instead of truncating."
            )
        eos_id = self.tokenizer.eos_token_id
        started = time.perf_counter()
        with torch.no_grad():
            output = self.model.generate(
                **encoded,
                max_new_tokens=s.max_new_tokens,
                do_sample=False,
                pad_token_id=eos_id,
                eos_token_id=eos_id,
            )
        latency_ms = (time.perf_counter() - started) * 1000
        new = output[0, prompt_tokens:]
        truncated = len(new) >= s.max_new_tokens and int(new[-1]) != eos_id
        text = self.tokenizer.decode(new, skip_special_tokens=True).strip()
        return Generation(text, truncated, prompt_tokens, len(new), round(latency_ms, 1))
