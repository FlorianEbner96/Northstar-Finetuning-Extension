# Northstar Hybrid RAG + LoRA

A support assistant for the fictional Northstar customer-support team. It retrieves
approved policy evidence and answers with source citations, or abstains. It compares
two systems on the same held-out questions:

- **Baseline RAG:** shared retrieval + the unchanged base model (SmolLM2-135M-Instruct).
- **Hybrid RAG + LoRA:** the same retrieval and prompt + a LoRA adapter trained locally
  on 16 support replies.

The adapter is the only difference between the two, and the benchmark decides whether it
earns its cost.

**Result:** **revise**: keep the adapter, but don't use the design as it is
([full report](reports/evaluation_report.md)). The adapter turns a baseline that never
cites, and therefore never gets an answer delivered, into one that delivers 9 of 10
supported answers. But it also answers both near-domain unsupported questions with
credible citations.

| Held-out (14 cases) | base | hybrid | no-RAG |
|---|---|---|---|
| Decision accuracy | 0.14 | **0.79** | 0.71 |
| Required-term coverage (delivered) | 0.00 | **0.75** | 0.05 |
| Faithfulness (answered) | n/a | 0.55 | 0.00 |
| Judge: unsupported claim in reply | 0.6 | **0.1** | 0.6 |
| Mean latency per answer (CPU) | 826 ms | 1219 ms | 906 ms |

Retrieval is shared: recall@3 = 1.00, MRR = 1.00, gate accuracy = 0.86.

## Architecture

```mermaid
flowchart LR
    KB["data/knowledge_base<br/>6 policies"] --> IDX["Chunk + embed<br/>MiniLM dense + BM25"]
    IDX --> Q[("Qdrant local<br/>16 chunks")]
    TR["data/training<br/>16 examples"] --> LORA["LoRA training<br/>q_proj, v_proj, r=8"]
    QU["Question"] --> RET["Hybrid retrieval<br/>RRF, top-3"]
    Q --> RET
    RET --> GATE{"Evidence gate<br/>dense >= 0.50 and BM25 > 0"}
    GATE -- "no chunk" --> AB["abstained"]
    GATE -- "accepted chunks" --> P["One prompt<br/>[doc_id] text + [response-style]"]
    P --> BASE["Base model"]
    P --> HYB["Base model + adapter"]
    LORA --> HYB
    BASE --> VAL["Validate reply<br/>abstention, citations"]
    HYB --> VAL
    VAL --> OUT["answered / abstained / rejected"]
    OUT --> EV["Evaluation + report"]
```

- **Retrieval:** paragraph chunks keep `document_id`, section, position and SHA-256.
  Dense (MiniLM) and BM25 sparse vectors go into one Qdrant collection and are fused
  with RRF.
- **Evidence gate:** the RRF score only reflects rank positions, so the gate uses both
  raw leg scores instead. The threshold was calibrated on a separate set and frozen
  before the held-out run
  ([docs/threshold-calibration.md](docs/threshold-calibration.md)).
- **Same path for both systems:** one retrieval, one prompt, greedy decoding.
- **Reply validation:**
  - The abstention reply means `abstained`.
  - An empty reply, a citation of a source that wasn't accepted, or no citation at all
    means `rejected`, and the user sees "The approved material is insufficient.
    Escalate for manual review."
  - Anything else is `answered`.
- **Training:** response-only loss (prompt tokens masked with `-100`) on the native chat
  template. The adapter is saved separately with `training_summary.json` (data SHA-256,
  base revision, hyperparameters, loss history). Reloading refuses an adapter whose
  provenance doesn't match.

| Module (`src/northstar_hybrid/`) | Responsibility |
|---|---|
| `config.py`, `models.py` | Settings from `.env`; typed records (Chunk, Hit, TrainingExample, EvalCase, Answer) |
| `datasets.py` | Validation of policies, training and evaluation data; overlap and leakage checks |
| `ingestion.py`, `encoders.py`, `store.py`, `indexing.py` | Chunking, MiniLM + BM25 encoders, Qdrant store, index build |
| `retrieval.py`, `calibration.py` | Hybrid retrieval with per-leg scores and gate; threshold grid |
| `prompts.py` | The single prompt format for training and inference |
| `training.py`, `adapter.py` | LoRA training loop; adapter reload with provenance check |
| `generation.py`, `pipeline.py` | Greedy local generation; gate → generate → validate → status |
| `evaluation.py`, `judge.py` | Deterministic rubric; optional Groq LLM judge |
| `cli.py` | Click commands below |

## Setup

Requirements: [uv](https://docs.astral.sh/uv/) 0.13.5 or newer, and Python 3.13
(`.python-version`, installed by uv).

```bash
uv sync
cp .env.example .env
```

Everything runs locally on CPU. The first runs download the pinned public models from
the Hugging Face Hub: SmolLM2-135M-Instruct (about 260 MB) and all-MiniLM-L6-v2. The
optional LLM judge needs `GROQ_API_KEY` in `.env`
([console.groq.com/keys](https://console.groq.com/keys)). `.env` is git-ignored: never
commit it.

## Commands

All commands run as `uv run python -m northstar_hybrid <command>`. They are listed in
workflow order:

| Command | What it does |
|---|---|
| `config` | Print the effective settings |
| `inspect-data [--show-info]` | Validate the knowledge base, training, evaluation and calibration data |
| `index` | Build the index and show chunk counts and a sample chunk with metadata |
| `retrieve "QUESTION" [--mode hybrid\|dense\|bm25]` | Top-3 evidence with both leg scores and the gate decision |
| `calibrate` | Threshold grid on `data/calibration/calibration.json`, written to `reports/calibration.json` (refuses `cases.json`) |
| `train` | Train the LoRA adapter (about 40 s on CPU) into `artifacts/support-lora-adapter/` |
| `check-adapter` | Verify provenance, reload the adapter frozen and show that it changes the model's logits |
| `ask "QUESTION" --system base --system hybrid [--json]` | Answer one question with one or more systems on a shared retrieval |
| `evaluate [--system ...] [--judge]` | Held-out benchmark, written to `reports/evaluation.json` |

Reproduce the reported results:

```bash
uv run python -m northstar_hybrid train
uv run python -m northstar_hybrid evaluate --system base --system hybrid --system no-rag --judge
```

Drop `--judge` for the deterministic, no-key evaluation. Base and hybrid outputs are
identical across runs (greedy decoding); judge verdicts may vary slightly.

## Tests

```bash
uv run ruff check src tests
uv run pytest -q          # offline: hash encoder, in-memory Qdrant, tiny random models
uv run pytest -q -m ""    # also the `model` tests (downloaded models + trained adapter)
```

The tests cover data contracts, chunk metadata through the vector store, the gate and
unsupported questions, citation validation, tokenisation and loss masking, adapter
provenance, the evaluation rubric and the judge (with a stand-in client).
[CI](.github/workflows/ci.yml) runs lint, data validation and the offline tests on every
push to `main`.

## Repository

| Path | Content |
|---|---|
| [data/knowledge_base/](data/knowledge_base/) | Approved policies, the only source the assistant may cite |
| [data/training/](data/training/) | 16 training replies for the adapter |
| [data/calibration/](data/calibration/) | 22 own cases for choosing the gate threshold |
| [data/evaluation/](data/evaluation/) | 14 held-out benchmark cases, used only by `evaluate` |
| [reports/](reports/) | [Evaluation report](reports/evaluation_report.md), `evaluation.json`, `calibration.json`, `training_summary.json`, `milestone3_examples.json` |
| [docs/](docs/) | [Plan and decisions](docs/plan.md), [data quality](docs/data-quality.md), [threshold calibration](docs/threshold-calibration.md), [milestone 3 evidence](docs/milestone-3-evidence.md) |
| `artifacts/` | Trained adapter (git-ignored, recreated by `train`) |

## Answers To The Five Questions

**1. Which held-out behaviors changed after loading the adapter?**

**Format changed most.** The base model never cites, so all 10 of its supported replies
are rejected. The hybrid cites in 11 of 12 replies, answers directly, and 9 of 10
supported answers are delivered (decision accuracy 0.14 → 0.79). **Content improved
too:**
- raw required-term coverage went from 0.45 to 0.85;
- judged-correct raw output went from 0.3 to 0.7;
- unsupported claims fell from 0.6 to 0.1.

These gains hold without the two taught cases. **New failure modes appeared:**
- copying the prompt or style guide (3 of 12 replies);
- a content-free answer ("The correct answer is: [shipping]");
- a citation loop that hit the token limit;
- confident, cited answers to both near-domain unsupported questions, where the base
  output was rejected only for lacking a citation.

The gate's abstentions on off-topic questions didn't change, since the gate is shared.

**2. Did the adapter improve evidence use, style, both, or neither?**

**Both, but style much more reliably.** Citation and directness are the clear gain
(style compliance 0.00 → 0.58). Evidence use improved by the raw-coverage and judge
numbers, but it isn't dependable:
- faithfulness is 0.55;
- citation correctness is 0.67;
- only 4 of 10 supported answers pass every check.

With 10 supported cases, the content gain isn't yet larger than noise.

**3. Which retrieval errors limit both systems regardless of fine-tuning?**

Ranking is not the problem: recall@3 and MRR are both 1.00. **The gate is.** Dense
similarity measures topic, not answerability, so both near-domain unsupported questions
pass it: bank chargeback at 0.662 and shipping compensation at 0.549. No threshold
separates them from the supported cases, half of which score below 0.70. The gate also
accepts a related chunk from another document (a `refunds` chunk for the annual-plan
question), which led to a wrong citation. On the calibration set, supported and
unsupported scores overlapped between 0.43 and 0.50, and two supported questions
falsely abstained. A gate error is the same for both systems, whatever the adapter does.

**4. Does the measured improvement justify adapter training and maintenance?**

**The cost does, but the measured behaviour doesn't yet.** Training takes 38 s on a CPU.
The adapter is 1.86 MB and adds about 0.4–0.5 s per answer. Policy updates still need
only re-indexing. But the clear gain is format, which a prompt-level change might also
deliver. Meanwhile the adapter makes false answers on near-domain questions look
credible. That justifies continuing with the changes in the report (abstention training
examples, rejecting empty and copied replies), not deploying.

**5. What experiment would most reduce uncertainty in that decision?**

A **prompt-only baseline on a larger held-out set**. Run the base model with a
citation-enforcing prompt (one worked example, or attaching the top source ID to
uncited answers) against the hybrid, retrained with near-domain abstention examples.
Use 50 or more cases, about a third of them near-domain unsupported. If the prompt-only
baseline closes the format gap, the adapter's value comes down to the still-unproven
content gain. If it doesn't, the adapter is justified, and the remaining question is
abstention.

## License

See [LICENSE](LICENSE).
