# Evidence Threshold Calibration

The evidence gate decides whether a question is answered or abstains **before** any
model runs, so it is shared by baseline RAG and hybrid RAG + LoRA. It was calibrated
on our own [calibration set](../data/calibration/calibration.json) and **frozen before
`data/evaluation/cases.json` was ever retrieved**. Raw output:
[reports/calibration.json](../reports/calibration.json); reproduce with
`uv run python -m northstar_hybrid calibrate`.

## Gate

A retrieved top-k chunk (k = 3, RRF order) is accepted as evidence when

```text
dense cosine >= MIN_DENSE_SCORE   AND   BM25 score > MIN_BM25_SCORE
```

A question with no accepted chunk abstains. The RRF score is not used: it only reflects
rank positions, so even the nearest chunk to an off-topic question gets a high RRF score.

## Calibration Set

22 hand-written cases, kept apart from training and evaluation (`inspect-data` checks
it: no shared IDs, no copied or near-duplicate questions; the closest calibration/eval
pair has a similarity ratio of 0.54):

| Group | Cases | Purpose |
|---|---|---|
| Supported | 12 (2 per policy document) | Paraphrased questions about facts *other* than the evaluation cases |
| Near-domain unsupported | 6 | Policy vocabulary, but no answer in the sources (annual price, ticket transfer, upload size, ...) |
| Off-topic | 4 | Football, recipes, office hours, job applications |

## Selection Rule (Fixed Before The Run)

Grid: dense 0.20 to 0.60 (step 0.05) x BM25 0.0 to 3.0 (step 0.5).

`errors = 2 x false answers + false abstentions + wrong evidence`

- A false answer (unsupported case keeps an accepted chunk) counts double: a confident
  wrong policy is worse than "the approved material is insufficient".
- Wrong evidence: a supported case keeps chunks, none from an expected source.
- Ties go to the smallest BM25 floor, then to the middle dense value.

## Result

**Frozen: `MIN_DENSE_SCORE = 0.50`, `MIN_BM25_SCORE = 0.0`.** On the calibration set:
0 false answers, 2 false abstentions, 0 wrong evidence, accepted-chunk precision 1.00.

```text
  dense \ bm25    0.0   0.5   1.0   1.5   2.0   2.5   3.0
          0.20      8     8     8     8     7     7     8
          0.25      8     8     8     8     7     7     8
          0.30      4     4     4     4     5     5     6
          0.35      4     4     4     4     5     5     6
          0.40      4     4     4     4     5     3     4
          0.45      3     3     3     3     4     4     5
          0.50      2     2     2     2     3     3     4
          0.55      3     3     3     3     4     4     5
          0.60      4     4     4     4     5     5     6
```

**No threshold reaches zero errors.** Top dense scores of supported and unsupported cases
overlap between 0.43 and 0.50:

| Case | Expected | Top dense | At 0.50 |
|---|---|---|---|
| `cal-annual-price` | abstain | 0.429 | abstain (correct) |
| `cal-card-number` | answer | 0.436 | abstain (**false abstention**) |
| `cal-refund-order-id` | answer | 0.485 | abstain (**false abstention**) |
| `cal-ticket-transfer` | abstain | 0.496 | abstain (correct, margin 0.004) |

The lowest correctly answered supported case scores 0.503 (`cal-duplicate-reviewer`). The
BM25 floor never helps: near-domain questions share policy keywords by construction
(e.g. `cal-upload-size` scores BM25 7.26), so the BM25 condition only rejects questions
with no keyword overlap at all.

Side effect: at 0.30, `How long does express shipping take?` also accepted the
address-change chunk (dense 0.33). At 0.50, every accepted chunk comes from an expected
source.

## Threshold Hypothesis

> Dense similarity >= 0.50 with at least one shared keyword separates answerable from
> unanswerable questions on clearly on-topic and clearly off-topic inputs. Inside the
> overlap zone (about 0.43 to 0.50), similarity does not indicate answerability.

Expected consequences on the held-out set, to be checked in the evaluation report:

1. Off-topic unsupported questions abstain at the gate.
2. Near-domain unsupported questions are the main risk. If one scores >= 0.50, the gate
   passes it and only the generator's instructed "approved material is insufficient" reply
   can still abstain. That second line of defence is part of what the adapter is meant to
   improve, so it is measured per system.
3. Short or loosely phrased supported questions can score below 0.50 and falsely abstain.
   A false abstention limits both systems equally, whatever the adapter does.
4. With 22 cases, the 0.50 cut-off rests on a 0.004 margin (`cal-ticket-transfer`). The
   evaluation report must treat the threshold as fragile, not as a tuned optimum.
