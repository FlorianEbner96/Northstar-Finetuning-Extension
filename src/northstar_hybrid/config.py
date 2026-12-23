"""Settings loaded from `.env` and the environment.

Every path is derived from the project root, so the same code runs from any checkout.
Real environment variables win over `.env`.
"""

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_BASE_MODEL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@dataclass(frozen=True)
class Settings:
    """All configurable inputs of retrieval, training and generation."""

    project_root: Path
    knowledge_base_dir: Path
    training_file: Path
    calibration_file: Path
    cases_file: Path
    reports_dir: Path
    adapter_path: Path
    storage_path: Path | None
    base_model: str
    base_model_revision: str | None
    embedding_model: str
    embedding_revision: str | None
    # Retrieval
    top_k: int = 3
    candidate_k: int = 25
    rrf_k: int = 60
    # Evidence gate, frozen after calibration on data/calibration/calibration.json
    # (reports/calibration.json, docs/threshold-calibration.md). Never tune on cases.json.
    min_dense_score: float = 0.50
    min_bm25_score: float = 0.0
    # Hard cap on tokens: training example, or inference prompt + MAX_NEW_TOKENS.
    # The worst-case inference prompt (3 longest chunks + style line) is 300 tokens.
    max_sequence_length: int = 384
    max_new_tokens: int = 80
    # LoRA training
    train_epochs: int = 8
    learning_rate: float = 2e-4
    random_seed: int = 42
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    # Optional LLM judge (Groq); the API key is read from GROQ_API_KEY, never stored here.
    judge_model: str = "openai/gpt-oss-20b"

    def __post_init__(self) -> None:
        if self.top_k < 1 or self.candidate_k < self.top_k or self.rrf_k < 1:
            raise ValueError("Use TOP_K >= 1, CANDIDATE_K >= TOP_K and RRF_K >= 1.")
        if not (math.isfinite(self.min_dense_score) and 0 <= self.min_dense_score <= 1):
            raise ValueError("MIN_DENSE_SCORE must be between 0 and 1.")
        if not (math.isfinite(self.min_bm25_score) and self.min_bm25_score >= 0):
            raise ValueError("MIN_BM25_SCORE must be a finite number >= 0.")
        if self.max_sequence_length < 32 or self.max_new_tokens < 1:
            raise ValueError("Use MAX_SEQUENCE_LENGTH >= 32 and MAX_NEW_TOKENS >= 1.")
        if self.train_epochs < 1 or not (0 < self.learning_rate < 1):
            raise ValueError("Use TRAIN_EPOCHS >= 1 and 0 < LEARNING_RATE < 1.")
        if self.lora_r < 1 or self.lora_alpha < 1 or not (0 <= self.lora_dropout < 1):
            raise ValueError("Use LORA_R >= 1, LORA_ALPHA >= 1 and 0 <= LORA_DROPOUT < 1.")

    def as_dict(self) -> dict:
        """JSON-friendly view for reports and `config` output."""

        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}

    @classmethod
    def from_env(cls, root: Path | None = None) -> "Settings":
        """Read `<root>/.env` (without overriding real env vars) and build settings."""

        root = (root or PROJECT_ROOT).resolve()
        load_dotenv(root / ".env", override=False)

        def env(name: str) -> str:
            return os.getenv(name, "").strip()

        def pinned(model: str, default_model: str, revision: str, default_rev: str):
            # A pinned default revision only applies to the default model.
            return revision or (default_rev if model == default_model else None)

        base_model = env("BASE_MODEL") or DEFAULT_BASE_MODEL
        embedding_model = env("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
        storage = env("VECTOR_STORAGE_PATH")
        return cls(
            project_root=root,
            knowledge_base_dir=root / "data" / "knowledge_base",
            training_file=root / "data" / "training" / "instruction_examples.jsonl",
            calibration_file=root / "data" / "calibration" / "calibration.json",
            cases_file=root / "data" / "evaluation" / "cases.json",
            reports_dir=root / "reports",
            adapter_path=root / (env("ADAPTER_PATH") or "artifacts/support-lora-adapter"),
            storage_path=root / storage if storage else None,
            base_model=base_model,
            base_model_revision=pinned(
                base_model, DEFAULT_BASE_MODEL, env("BASE_MODEL_REVISION"),
                DEFAULT_BASE_MODEL_REVISION,
            ),
            embedding_model=embedding_model,
            embedding_revision=pinned(
                embedding_model, DEFAULT_EMBEDDING_MODEL, env("EMBEDDING_REVISION"),
                DEFAULT_EMBEDDING_REVISION,
            ),
            top_k=int(env("TOP_K") or 3),
            candidate_k=int(env("CANDIDATE_K") or 25),
            rrf_k=int(env("RRF_K") or 60),
            min_dense_score=float(env("MIN_DENSE_SCORE") or 0.50),
            min_bm25_score=float(env("MIN_BM25_SCORE") or 0.0),
            max_sequence_length=int(env("MAX_SEQUENCE_LENGTH") or 384),
            max_new_tokens=int(env("MAX_NEW_TOKENS") or 80),
            train_epochs=int(env("TRAIN_EPOCHS") or 8),
            learning_rate=float(env("LEARNING_RATE") or 2e-4),
            random_seed=int(env("RANDOM_SEED") or 42),
            lora_r=int(env("LORA_R") or 8),
            lora_alpha=int(env("LORA_ALPHA") or 16),
            lora_dropout=float(env("LORA_DROPOUT") or 0.05),
            judge_model=env("JUDGE_MODEL") or "openai/gpt-oss-20b",
        )
