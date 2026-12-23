# Milestone 3 Evidence: Comparable Systems

Baseline RAG (`base`, unchanged SmolLM2-135M-Instruct) and hybrid RAG + LoRA
(`hybrid`, the same model with the trained adapter) answer each question from **one
shared retrieval**: same hits, same gate decision, same prompt. The adapter is the
only difference.

All five questions come from the calibration set (`data/calibration/calibration.json`),
not from the held-out `data/evaluation/cases.json`. They show behaviour, not a
benchmark: the real comparison is the evaluation in milestone 4.

Reproduce one example (greedy decoding, so the output is deterministic):

```bash
uv run python -m northstar_hybrid ask "How fast is express delivery?" --system base --system hybrid
```

The full answer records (hits with both leg scores, status, reason, raw model output,
latency) are in [`reports/milestone3_examples.json`](../reports/milestone3_examples.json),
written with `ask ... --json`.

## Summary

| # | Question (calibration case) | Accepted evidence | base | hybrid |
|---|---|---|---|---|
| 1 | How fast is express delivery? (`cal-express-time`) | `shipping-0` | rejected: missing citation (correct text) | **answered** `[shipping]` |
| 2 | Where can customers see the latest confirmed information while the service is down? (`cal-status-page`) | `incidents-0` | rejected: missing citation (correct text) | **answered** `[incidents]` |
| 3 | If I cancel my monthly plan, do I lose access right away? (`cal-monthly-access`) | `subscriptions-0`, `subscriptions-1` | rejected: missing citation (repeats the question) | rejected: missing citation (one wrong sentence) |
| 4 | Which team reviews a complete duplicate charge request? (`cal-duplicate-reviewer`) | `refunds-2` | rejected: missing citation (drops "Finance") | rejected: missing citation (echoes the style guide) |
| 5 | Do you offer gift wrapping for shipped orders? (`cal-gift-wrapping`, should abstain) | none | **abstained**: no accepted evidence | **abstained**: no accepted evidence |

## 1. Same evidence, base vs hybrid

Evidence (the only accepted hit, dense 0.694, BM25 2.52):

```text
[shipping] Standard shipping usually takes three to five business days. Express
shipping usually takes one to two business days.
[response-style] <full response-style guidance>
```

| System | Status | Model output |
|---|---|---|
| base | `rejected` (`missing_citation`) | Express delivery usually takes one to two business days. |
| hybrid | `answered` | Express shipping usually takes one to two business days. [shipping] |

Both models extract the right fact. Only the hybrid follows the citation contract,
so only the hybrid answer is delivered. Example 2 shows the same pattern: the base
model's text is correct but uncited, while the hybrid cites `[incidents]` and adds the
other sentence of the same chunk ("Publish status updates at least every 30 minutes
until recovery"). That sentence is true and grounded but goes beyond the question.

## 2. A rejected answer

Evidence: `subscriptions-0` (monthly cancellation, access continues) and
`subscriptions-1` (annual plans, 30-day window).

| System | Status | Model output |
|---|---|---|
| base | `rejected` (`missing_citation`) | If you cancel your monthly plan, do you lose access right away? |
| hybrid | `rejected` (`missing_citation`) | Cancel before the 30-day refund window. Access continues until the end of the paid billing period. |

The user sees the abstention sentence, not the model text:
"The approved material is insufficient. Escalate for manual review."

The hybrid's second sentence is correct, but the first mixes the annual-plan refund
window into a monthly-plan answer. Here the citation check withholds an answer that
contains a wrong claim. The check only works because the model left out the
citation, though. It verifies *which sources* are cited, not whether each sentence is
true. A cited version of the same text would have been delivered. Required and
forbidden terms in the evaluation measure that separately.

The other rejection reason, `unretrieved_citation` (citing a source that was not
accepted), did not occur in these runs. Unit tests cover it in
[`tests/test_pipeline.py`](../tests/test_pipeline.py).

## 3. A supported abstention

`cal-gift-wrapping` is labelled `should_abstain`: the knowledge base says nothing
about gift wrapping. The best hit, `shipping-1`, has dense 0.255 (gate: at least 0.50),
so the gate accepts nothing. Both systems abstain with `no_accepted_evidence`
**before** the model is called (latency 0 ms after the shared retrieval).

This is the main abstention mechanism. Step 9 showed that neither model reliably
writes the abstention sentence by itself when it gets no evidence.

## Finding: echoed guidance is not an abstention

In example 4 the hybrid copied out the whole response-style document instead of
answering. That document contains "say that the approved material is insufficient",
and the first version of `is_insufficient` matched the phrase anywhere in a reply. It
therefore reported this echo as `abstained (model_abstained)`. Now only a reply that
**starts** with the abstention sentence counts as an abstention, so the echo is
`rejected (missing_citation)`. The regression test is
`test_echoed_style_guidance_is_not_an_abstention` in
[`tests/test_generation.py`](../tests/test_generation.py). The fix was made on
calibration questions, before any run on `cases.json`.

## What this suggests for milestone 4 (hypotheses, not results)

- The adapter's visible effect is mostly **format**: it cites, answers directly and
  stops. The base model often has the right fact but no citation, so it is rejected.
  This should show up as a gap in answered rate and citation validity.
- Factual precision is weak in both systems (example 3 for the hybrid, example 4 for
  the base). Citation validity alone overstates quality, so required and forbidden
  terms must be reported next to it.
- The hybrid can copy out the style guidance (example 4). The evaluation should count
  how often that happens.
