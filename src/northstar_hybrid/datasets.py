"""Load and validate the three data layers before anything is indexed or trained.

Levels:
- error:   breaks a contract from the project description; training must not start.
- warning: legal, but weakens a conclusion (uncited target, overlap with held-out cases).
- info:    worth knowing when reading results (e.g. paraphrased training context).
"""

import difflib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from .config import Settings
from .models import EvalCase, TrainingExample

CITATION_RE = re.compile(r"\[([a-z0-9][a-z0-9-]*)\]")
CONTEXT_LINE_RE = re.compile(r"^\[([a-z0-9][a-z0-9-]*)\]\s+(.+)$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
# Normalised question similarity (difflib ratio) from which two questions count as
# near-duplicates. The closest supplied train/eval pair scores 0.64.
NEAR_DUPLICATE_RATIO = 0.8

Level = Literal["error", "warning", "info"]


@dataclass(frozen=True)
class Issue:
    level: Level
    record_id: str
    message: str


@dataclass
class DataReport:
    counts: dict[str, int]
    issues: list[Issue] = field(default_factory=list)
    closest_pairs: list[tuple[float, str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(i.level == "error" for i in self.issues)


# --- loading -------------------------------------------------------------------


def knowledge_base_texts(directory: Path) -> dict[str, str]:
    """Map each document ID (the file stem) to its whitespace-normalised text."""

    texts = {p.stem: " ".join(p.read_text(encoding="utf-8").split())
             for p in sorted(directory.glob("*.md"))}
    if not texts:
        raise ValueError(f"No Markdown sources found in {directory}.")
    return texts


def load_training(path: Path) -> list[TrainingExample]:
    examples = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            examples.append(TrainingExample.model_validate_json(line))
        except ValidationError as error:
            raise ValueError(f"{path.name} line {number}: {error}") from error
    return examples


def load_cases(path: Path) -> list[EvalCase]:
    records = json.loads(path.read_text(encoding="utf-8"))
    cases = []
    for record in records:
        try:
            cases.append(EvalCase.model_validate(record))
        except ValidationError as error:
            raise ValueError(f"{path.name} case {record.get('id', '?')}: {error}") from error
    return cases


# --- helpers -----------------------------------------------------------------------


def parse_context(context: str) -> list[tuple[str, str]]:
    """Split a training context into `(source_id, text)` pairs, one per `[id] text` line.

    Untagged lines come back with an empty source ID so the validator can report them.
    """

    pairs = []
    for line in context.splitlines():
        if not line.strip():
            continue
        match = CONTEXT_LINE_RE.match(line.strip())
        pairs.append(match.groups() if match else ("", line.strip()))
    return pairs


def normalize_question(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s-]", " ", text.lower()).split())


def question_similarity(left: str, right: str) -> float:
    return difflib.SequenceMatcher(None, normalize_question(left), normalize_question(right)).ratio()


def _duplicates(ids: list[str]) -> list[str]:
    return [i for i, n in Counter(ids).items() if n > 1]


# --- rules ---------------------------------------------------------------------------


def validate_training(examples: list[TrainingExample], kb: dict[str, str]) -> list[Issue]:
    issues = [Issue("error", d, "duplicate training ID") for d in
              _duplicates([e.id for e in examples])]
    for ex in examples:
        unknown = set(ex.reference_ids) - set(kb)
        if unknown:
            issues.append(Issue("error", ex.id, f"reference_ids not in knowledge base: {sorted(unknown)}"))

        segments = parse_context(ex.context)
        context_ids = {source for source, _ in segments}
        if "" in context_ids:
            issues.append(Issue("error", ex.id, "context line without a [source-id] tag"))
        undeclared = context_ids - set(ex.reference_ids) - {""}
        if undeclared:
            issues.append(Issue("error", ex.id, f"context sources missing from reference_ids: {sorted(undeclared)}"))

        cited = set(CITATION_RE.findall(ex.answer))
        if cited - set(kb):
            issues.append(Issue("error", ex.id, f"answer cites unknown sources: {sorted(cited - set(kb))}"))
        if cited - context_ids:
            issues.append(Issue("error", ex.id, f"answer cites sources absent from its context: {sorted(cited - context_ids)}"))
        if not cited:
            issues.append(Issue("warning", ex.id, "answer has no [source-id] citation"))

        for source, text in segments:
            for sentence in SENTENCE_SPLIT_RE.split(text):
                if source in kb and sentence and sentence not in kb[source]:
                    issues.append(Issue("info", ex.id, f"context paraphrases [{source}]: {sentence!r}"))
    return issues


def validate_cases(cases: list[EvalCase], kb_ids: set[str]) -> list[Issue]:
    issues = [Issue("error", d, "duplicate case ID") for d in _duplicates([c.id for c in cases])]
    for c in cases:
        unknown = set(c.expected_sources) - kb_ids
        if unknown:
            issues.append(Issue("error", c.id, f"expected_sources not in knowledge base: {sorted(unknown)}"))
        if c.should_abstain and (c.expected_sources or c.required_terms):
            issues.append(Issue("error", c.id, "abstain case must not expect sources or terms"))
        if not c.should_abstain and not (c.expected_sources and c.required_terms):
            issues.append(Issue("error", c.id, "supported case needs expected_sources and required_terms"))
    return issues


def question_overlap(
    left: list[tuple[str, str]], right: list[tuple[str, str]], left_name: str
) -> tuple[list[Issue], list[tuple[float, str, str]]]:
    """Compare `(id, question)` lists: shared IDs and exact questions are errors,
    near-duplicates warnings. Also returns every pair sorted by similarity."""

    issues = []
    shared = {i for i, _ in left} & {i for i, _ in right}
    issues += [Issue("error", i, f"ID used in both {left_name} and evaluation") for i in sorted(shared)]
    pairs = []
    for right_id, right_q in right:
        for left_id, left_q in left:
            ratio = question_similarity(left_q, right_q)
            pairs.append((round(ratio, 3), right_id, left_id))
            if normalize_question(left_q) == normalize_question(right_q):
                issues.append(Issue("error", right_id, f"question copied from {left_name} {left_id}"))
            elif ratio >= NEAR_DUPLICATE_RATIO:
                issues.append(Issue("warning", right_id,
                                    f"near-duplicate of {left_name} {left_id} (ratio {ratio:.2f})"))
    return issues, sorted(pairs, reverse=True)


def taught_cases(examples: list[TrainingExample], cases: list[EvalCase]) -> dict[str, list[str]]:
    """Evaluation cases whose required terms a training answer on the same source already
    contains: a correct held-out answer may be recall rather than evidence use."""

    taught: dict[str, list[str]] = {}
    for c in cases:
        for ex in examples:
            answer = ex.answer.lower()
            if (set(c.expected_sources) & set(ex.reference_ids) and c.required_terms
                    and all(t.lower() in answer for t in c.required_terms)):
                taught.setdefault(c.id, []).append(ex.id)
    return taught


def check_separation(examples: list[TrainingExample], cases: list[EvalCase]) -> list[Issue]:
    issues, _ = question_overlap([(e.id, e.question) for e in examples],
                                 [(c.id, c.question) for c in cases], "training")
    for case_id, train_ids in taught_cases(examples, cases).items():
        issues += [Issue("warning", case_id, f"training answer {t} already contains all "
                         "required terms") for t in train_ids]
    return issues


# --- entry point ------------------------------------------------------------------------


def inspect_data(settings: Settings) -> DataReport:
    """Validate knowledge base, training data, evaluation cases and (if present) calibration."""

    kb = knowledge_base_texts(settings.knowledge_base_dir)
    training = load_training(settings.training_file)
    cases = load_cases(settings.cases_file)

    issues = validate_training(training, kb) + validate_cases(cases, set(kb))
    issues += check_separation(training, cases)
    _, closest = question_overlap([(e.id, e.question) for e in training],
                                  [(c.id, c.question) for c in cases], "training")
    counts = {
        "knowledge_base_documents": len(kb),
        "training_examples": len(training),
        "evaluation_cases": len(cases),
        "evaluation_supported": sum(not c.should_abstain for c in cases),
        "evaluation_unsupported": sum(c.should_abstain for c in cases),
    }

    if settings.calibration_file.exists():
        calibration = load_cases(settings.calibration_file)
        counts["calibration_cases"] = len(calibration)
        issues += [Issue(i.level, i.record_id, f"calibration: {i.message}")
                   for i in validate_cases(calibration, set(kb))]
        # Calibration must not copy evaluation questions, or the frozen threshold leaks.
        cal_issues, _ = question_overlap([(c.id, c.question) for c in calibration],
                                         [(c.id, c.question) for c in cases], "calibration")
        issues += cal_issues
    return DataReport(counts=counts, issues=issues, closest_pairs=closest)
