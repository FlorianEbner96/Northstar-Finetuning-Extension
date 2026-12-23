# Data Quality Decisions

Output of `uv run python -m northstar_hybrid inspect-data` on the supplied data:
**0 errors, 4 warnings, 19 info.** The supplied files are used **unchanged**.

## Checks

| Layer | Rule | Level |
|---|---|---|
| Knowledge base | Document ID = file stem; at least one Markdown source | error |
| Training | `id`, `reference_ids`, `context`, `question`, `answer` present and non-empty | error |
| Training | Unique IDs | error |
| Training | `reference_ids`, context tags and answer citations exist in the knowledge base | error |
| Training | Every context line is tagged `[source-id] text`; its tag is declared in `reference_ids` | error |
| Training | The answer cites only sources that appear in its own context | error |
| Training | The answer carries at least one `[source-id]` citation | warning |
| Training | Context sentences appear verbatim in the cited source | info |
| Evaluation | Unique IDs; `expected_sources` exist | error |
| Evaluation | Abstain cases expect no sources or terms; supported cases expect both | error |
| Separation | No shared IDs and no identical (normalised) questions between training and evaluation | error |
| Separation | Question similarity (difflib ratio) >= 0.8 counts as a near-duplicate | warning |
| Separation | A training answer on the same source already contains all required terms of a case | warning |
| Calibration | Same evaluation rules; no shared IDs, copies or near-duplicates with `cases.json` | error / warning |

## Findings And Decisions

1. **`train-style-02` has no citation.** Its answer is the escalation reply
   ("The approved material is insufficient. Escalate for manual review."). It makes no
   policy claim, so there is nothing to cite. **Kept**: it is the only example that
   teaches the insufficient-evidence reply.

2. **Scenario overlap with held-out cases.** No question is copied or near-duplicated
   (the highest ratio is 0.64, `eval-authenticator` vs `train-security-02`). Three
   training answers already contain every required term of a held-out case:

   | Evaluation case | Training example |
   |---|---|
   | `eval-standard-shipping` | `train-shipping-01`, `train-style-03` |
   | `eval-annual-refund` | `train-subscription-02` |

   **Kept**: the description forbids moving evaluation cases into training, but does
   not ask us to remove training examples, and these examples are the only ones for
   their topics. The consequence is that a correct hybrid answer on these two cases
   may come from memorisation rather than evidence use. The evaluation report must
   show these two cases separately and must not count them as evidence that the
   adapter improved retrieval use.

3. **Training contexts are paraphrased.** 19 context sentences are not verbatim in the
   knowledge base (list: `inspect-data --show-info`). 15 are short style instructions
   such as "Keep the reply concise."; 4 are shortened policy facts (e.g. the password
   list in `train-security-01` omits recovery codes and card numbers). None contradicts
   its source. **Kept**: at inference, the model sees the real retrieved chunks instead,
   which are longer and contain more than one rule. That train/inference difference
   is a risk we track when analysing failures.

4. **Calibration data** lives in `data/calibration/calibration.json`, separate from
   both training and evaluation. `inspect-data` checks it against `cases.json` once
   it exists.
