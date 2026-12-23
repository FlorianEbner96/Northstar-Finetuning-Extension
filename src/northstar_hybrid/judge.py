"""Optional LLM judge, reported as a separate metric next to the deterministic rubric.

The judge reads the FULL approved policy documents of a case's `expected_sources`
(not the retrieved chunks), the question and one model reply, and answers two yes/no
questions:

- correct: the reply addresses the question and agrees with the policy;
- unsupported_claim: the reply states something the policy does not say or contradicts.

Only supported cases with model output are judged, once per (case, system), on the raw
output. The delivered verdict is that verdict for an answered row and "not correct" for
an abstained or rejected one. That mirrors coverage vs raw coverage in `evaluation.py`.

Every verdict is an opinion of another model: it is not deterministic across model
versions, so the deterministic rubric stays the primary evidence. Without
GROQ_API_KEY the evaluation runs unchanged (`evaluate` without `--judge`).
"""

import json
import os
from typing import Any

from pydantic import BaseModel, ValidationError

JUDGE_PROMPT_VERSION = "judge/v1"
JUDGE_SYSTEM_PROMPT = (
    "You grade replies of a customer-support assistant against the company's approved "
    "policy text. Ignore citation brackets such as [refunds], style and length. "
    'Reply with JSON only: {"correct": true|false, "unsupported_claim": true|false, '
    '"reason": "<one short sentence>"}. '
    "correct: the reply answers the question, and everything it says about the question "
    "agrees with the policy text. "
    "unsupported_claim: the reply states anything that the policy text does not say, or "
    "that contradicts it."
)


class Verdict(BaseModel):
    correct: bool
    unsupported_claim: bool
    reason: str = ""


def judge_messages(policy: str, question: str, reply: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user",
         "content": f"Policy text:\n{policy}\n\nQuestion: {question}\n\nReply: {reply}"},
    ]


def parse_verdict(text: str) -> Verdict | None:
    """The verdict, or None if the judge did not return the requested JSON."""

    try:
        return Verdict.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError, TypeError):
        return None


class GroqJudge:
    """Groq chat completion at temperature 0 with JSON output."""

    def __init__(self, model: str, *, api_key: str | None = None, client: Any = None) -> None:
        if client is None:
            api_key = api_key or os.getenv("GROQ_API_KEY", "").strip()
            if not api_key:
                raise ValueError("The LLM judge needs GROQ_API_KEY (see .env.example).")
            from groq import Groq

            client = Groq(api_key=api_key)
        self.model = model
        self.client = client

    def grade(self, policy: str, question: str, reply: str) -> Verdict | None:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=judge_messages(policy, question, reply),
            temperature=0,
            response_format={"type": "json_object"},
        )
        return parse_verdict(response.choices[0].message.content or "")
