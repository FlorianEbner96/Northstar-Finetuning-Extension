# Project Plan: Northstar Hybrid RAG + LoRA

Step-by-step plan for the assignment brief (`project-description.md`, removed in step 15;
the five submission questions are answered in the [README](../README.md)).
Work happens directly on `main` (no feature branches or pull requests).

## Sources We Build On

| Source | What we take |
|---|---|
| `../Northstar-RAG-Pipeline` (own project) | Paragraph chunking with metadata, MiniLM dense + BM25 sparse encoders, Qdrant hybrid search with RRF, evidence gate, citation validation, recall@k / MRR / term coverage / faithfulness, report generator, Click CLI, offline test setup (hash encoder, in-memory Qdrant). |
| `../fine-tuning-small-models` | SmolLM2-135M-Instruct (pinned revision), native chat template, response-only loss (`-100` masking), LoRA `r=8, alpha=16, dropout=0.05` on `q_proj`/`v_proj`, hand-written AdamW loop, `training_summary.json` with data SHA-256, adapter provenance check on load, greedy decoding with a `truncated` flag. |
| `../finetuning-rag-strategy` | Keep retrieval fixed so only the behaviour component differs; status taxonomy; training examples must show the exact target behaviour including citations; decision criteria (freshness, auditability, behaviour consistency, latency, cost, maintenance); treat the hybrid as a hypothesis to measure. |

The template's `solution/` folder was not used, not even as guidance, and was deleted
in step 15.

## Decisions

- **Retrieval:** reuse the dense + BM25 hybrid from the RAG project.
- **Threshold:** calibrated on our own `data/calibration/calibration.json` and frozen
  before `data/evaluation/cases.json` is ever run.
- **Prompt format:** evidence is rendered exactly like the training contexts
  (`[doc_id] text`, one line per chunk) inside the native chat template. One shared
  `prompts.py` is used by training, baseline RAG and hybrid RAG.
- **Response style in the prompt:** the full `response-style` document is appended as
  the last `[response-style]` context line for every question and both systems,
  mirroring the training contexts (retrieved style chunks are not repeated).
- **Sequence length:** `MAX_SEQUENCE_LENGTH=384` caps a training example or an
  inference prompt plus `MAX_NEW_TOKENS` (worst-case prompt measured at 300 tokens).
- **Learning rate:** 2e-4 (8 epochs, batch 2, seed 42), fixed from the training signal
  alone before any held-out run: the loss falls smoothly from 1.61 to 0.82 without
  memorising the 16 examples (the lesson's 2e-3 reached 0.27). A higher learning rate
  is a candidate follow-up experiment, never a choice made on `cases.json`.
- **Answer status:** `answered`, `abstained`, `rejected` (citations not in the
  retrieved evidence), plus a `truncated` flag.
- **Scoring:** a `rejected` answer is a wrong decision for supported and unsupported
  cases alike. Required-term coverage is scored on the delivered answer (0 when
  rejected) and, separately, on the raw model output, to tell content failures from
  format failures. The cases whose required terms the training data already teaches
  (`taught_cases`) are reported both included and excluded. The full rubric is in the
  `evaluation.py` docstring.
- **No-RAG baseline:** the base model with the question alone (`--system no-rag`),
  scored with the same rubric. It has nothing to cite, so citation correctness does not
  apply and faithfulness is 0 by construction.
- **LLM judge (optional):** Groq `openai/gpt-oss-20b` at temperature 0 with JSON output,
  opt-in with `evaluate --judge` and `GROQ_API_KEY` (kept in the git-ignored `.env`).
  It grades the raw output of supported cases against the full expected policy
  documents (`correct`, `unsupported_claim`). It is reported in separate columns and
  never feeds the rubric or any threshold.

## Risks To Watch

1. Threshold leakage into the held-out set (mitigated by the calibration file).
2. A 135M model is weak: expect gains mostly in format and citation behaviour, not
   facts. The decision must rest on held-out behaviour, not training loss.
3. Sequence length: top-k chunks + question must fit `MAX_SEQUENCE_LENGTH`; check
   token counts explicitly and fail loudly.
4. `response-style` is itself a knowledge-base document; the way it reaches the prompt
   must be identical for both systems.
5. The training hyperparameters in `.env.example` (LR 2e-4, 8 epochs, 256 tokens)
   differ from the lesson (LR 2e-3, 6 epochs, 128 tokens). Start with 2e-4, inspect
   the loss, document the choice.

## Milestones

### M0 Setup

1. [x] Package `src/northstar_hybrid/` with build backend, ruff, `config.py`
   (settings from `.env`), `models.py` (Chunk, Hit, TrainingExample, EvalCase,
   Answer), CLI skeleton, offline tests.

### M1 Auditable Data And Retrieval

2. [x] `datasets.py`: schemas, source IDs exist in the knowledge base, unique IDs,
   training/evaluation overlap check (exact and near-duplicate). CLI `inspect-data`.
3. [x] Port ingestion, encoders (MiniLM + BM25) and the Qdrant store. CLI `index`
   with a sample chunk.
4. [x] Retriever with RRF, top-k and gate (dense >= x and BM25 > 0).
5. [x] Write `data/calibration/calibration.json` (rephrased supported questions,
   off-topic and near-domain unsupported ones), run the threshold grid, **freeze**
   the threshold and document the hypothesis.

### M2 Adapter Training

6. [x] `prompts.py`: one system prompt, evidence as `[doc_id] text`, native chat
   template.
7. [x] `training.py`: response-only masking, LoRA, optimisation loop, loss history,
   trainable/total parameters, adapter + `training_summary.json` (SHA-256, revision,
   hyperparameters). CLI `train`.
8. [x] Adapter reload with provenance check; tokenisation/boundary tests.

### M3 Comparable Systems

9. [x] `generation.py`: `LocalGenerator(adapter=None | path)`, greedy, `truncated`
   flag.
10. [x] `pipeline.py`: gate -> generate -> validate citations -> status. CLI
    `ask --system base|hybrid|no-rag`.
11. [x] Milestone evidence: base vs hybrid on the same evidence, one abstention, one
    rejected answer.

### M4 Benchmark And Decision

12. [x] Retrieval metrics once (recall@k, MRR). Per system: required-term coverage,
    forbidden terms, citation faithfulness, style compliance, decision accuracy,
    latency.
13. [x] Bonus: no-RAG baseline; optional LLM judge as a separate metric with a no-key
    path.
14. [x] `reports/evaluation_report.md`: configuration, aggregate table, per-case
    evidence, at least two failure analyses, threshold evidence, cost, and a
    recommendation along the decision criteria.

### M5 Wrap-Up

15. [x] Rewrite the README (architecture, commands, results, answers to the five
    questions), CI workflow, delete `solution/` and `project-description.md` (and
    update links that point to them, e.g. in this plan).
