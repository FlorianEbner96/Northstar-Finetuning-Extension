# Evaluation Report: Baseline RAG vs Hybrid RAG + LoRA

**Question:** does a LoRA adapter, trained locally on 16 context-following examples, make
the Northstar support assistant better than the same RAG pipeline with the unchanged
base model, and is it worth its cost?

**Recommendation: revise.** Don't keep the hybrid as it is, and don't reject it either.
On the held-out set the adapter turns an unusable baseline (0 of 10 supported questions
delivered) into one that delivers 9 of 10. It also cuts unsupported claims from 6 in 10
replies to 1 in 10. But only 4 of its 10 supported answers pass every check, and it
answered **both** near-domain unsupported questions that the evidence gate let through.
The adapter fixes the answer format, not the decision to abstain. Section 7 lists what
to change before this design could be used.

Every number below comes from [`reports/evaluation.json`](evaluation.json), written by:

```bash
uv run python -m northstar_hybrid evaluate --system base --system hybrid --system no-rag --judge
```

Base and hybrid use greedy decoding and are deterministic: two separate runs produced
identical outputs. The optional judge is another model's opinion. It is
reported in separate columns and never feeds a threshold or the rubric.

## 1. Configuration

| Component | Setting |
|---|---|
| Knowledge base | 6 Markdown policies, unchanged, 16 paragraph chunks with `document_id`, section, position and SHA-256 |
| Dense retrieval | `sentence-transformers/all-MiniLM-L6-v2` @ `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Sparse retrieval | BM25 sparse vectors (k1 = 1.2, b = 0.75) with Qdrant IDF modifier |
| Fusion | Qdrant local mode, RRF k = 60, candidate pool 25 per leg, top-k = 3 |
| Evidence gate | chunk accepted if dense cosine >= **0.50** and BM25 > **0.0**, frozen on the calibration set (section 5) |
| Base model | `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f77366fa6b3b4b768ec3050bf629380bac`, float32, CPU |
| Prompt | one system prompt for training and both systems; native ChatML chat template; context = accepted chunks as `[doc_id] text`, then the full `[response-style]` document; format `native-chat/context-question/v1` |
| Generation | greedy, `MAX_NEW_TOKENS = 80`, prompt + budget <= 384 tokens (checked, never truncated) |
| Adapter | LoRA r = 8, alpha = 16, dropout = 0.05 on `q_proj`, `v_proj`; 460,800 trainable of 134,975,808 parameters (0.34 %) |
| Training | 16 examples (SHA-256 `b627d04b…`), response-only loss, AdamW, LR 2e-4, 8 epochs, batch 2, seed 42 |
| Loss per epoch | 1.614, 1.437, 1.336, 1.234, 1.084, 0.960, 0.939, 0.822 |
| Adapter files | `artifacts/support-lora-adapter/` (1.86 MB weights + `training_summary.json`), separate from the base model; reload with provenance check: `uv run python -m northstar_hybrid check-adapter` |
| Versions | Python 3.13.18, torch 2.15.0+cpu, transformers 5.22.0, peft 0.21.2 |
| Judge (optional) | Groq `openai/gpt-oss-20b`, temperature 0, JSON output, prompt `judge/v1` |

The falling loss only shows that the model fits 374 supervised tokens. It is not evidence
that the adapter helps. The decision below rests on held-out behaviour only.

## 2. Systems And Evaluation Set

| System | Retrieval and gate | Model |
|---|---|---|
| `base` (baseline RAG) | shared | base model |
| `hybrid` (RAG + LoRA) | shared, identical hits and prompt | base model + adapter |
| `no-rag` (bonus baseline) | none, question only | base model |

The answer path is the same for `base` and `hybrid`:

1. If the gate accepts no chunk, the system **abstains** before generation.
2. If the model replies with the abstention sentence, the system **abstains**.
3. If the reply is empty, cites a source that wasn't accepted (`response-style` is always
   allowed), or cites nothing, the reply is **rejected**. The user then sees "The
   approved material is insufficient. Escalate for manual review."
4. Otherwise the reply is **answered**.

`data/evaluation/cases.json` has 14 held-out cases: 10 supported and 4 that should
abstain (2 near-domain, 2 off-topic). With 10 supported cases, **one case moves a
supported-case rate by 10 points**. No difference below about 20 points should be read
as real.

Two supported cases (marked ¹) are **taught**: a training answer already contains all
their required terms (`eval-standard-shipping`: train-shipping-01, train-style-03;
`eval-annual-refund`: train-subscription-02; see
[docs/data-quality.md](../docs/data-quality.md)). A correct answer on them may be recall
rather than reading the evidence, so every aggregate is reported with and without them.

## 3. Rubric

Deterministic and literal, with no key needed; the full definitions are in the
`evaluation.py` docstring.

| Metric | Definition | Scored on |
|---|---|---|
| recall@3, MRR | expected source document among the top-3 chunks before the gate | supported cases, once |
| Gate accuracy | supported: at least one accepted chunk; unsupported: none | all cases, once |
| Decision accuracy | supported: `answered`; unsupported: `abstained` (a rejection is wrong in both cases) | all cases |
| Coverage | share of `required_terms` found as whole terms in the **delivered** answer (0 when not answered) | supported cases |
| Raw coverage | the same on the model's raw output, before citation checks | supported cases |
| Forbidden terms | a `forbidden_terms` phrase found literally | generated rows |
| Citation correctness | at least one citation, and every citation is an expected source | answered supported cases |
| Faithfulness | each cited span shares >= 60 % of its content words with the sources it cites; nothing uncited after the last citation | answered cases |
| Style compliance | raw output cites, <= 40 words, not truncated, doesn't copy the prompt or style instructions | generated rows |
| Latency | generation + validation per generated answer (retrieval is timed once) | generated rows |
| Judge correct | the judge says the reply answers the question and agrees with the full expected policy documents; delivered answer (0 when not answered) and raw output | supported cases |
| Judge unsupported | the judge says the raw reply states something the policy does not say | supported cases |

## 4. Results

### Retrieval (shared, measured once)

| recall@3 | MRR@3 | Gate accuracy | Mean retrieval latency |
|---|---|---|---|
| 1.00 | 1.00 | 0.86 (12 / 14) | 6.2 ms |

Every supported case has an expected source at rank 1. The gate is the weak part:
both near-domain unsupported cases pass it (section 6.1).

### Answer quality per system

| Metric | base | hybrid | no-RAG | hybrid without taught |
|---|---|---|---|---|
| Answered / abstained / rejected | 0 / 2 / 12 | 11 / 2 / 1 | 14 / 0 / 0 | 9 / 2 / 1 |
| Decision accuracy | 0.14 | **0.79** | 0.71 ² | 0.75 |
| Coverage (delivered) | 0.00 | **0.75** | 0.05 | 0.75 |
| Raw coverage | 0.45 | 0.85 | 0.05 | 0.88 |
| Forbidden-term hits | 0 | 0 | 0 | 0 |
| Citation correctness | n/a (0 answered) | 0.67 (6 / 9) | n/a | 0.71 (5 / 7) |
| Faithfulness | n/a | 0.55 (6 / 11) | 0.00 | 0.44 (4 / 9) |
| Style compliance | 0.00 | 0.58 | 0.00 | 0.50 |
| Truncated replies | 1 | 1 | 4 | 1 |
| Latency mean / median / max (ms) | 826 / 551 / 1954 | 1219 / 1093 / 2200 | 906 / 522 / 2004 | 1243 / 1093 / 2200 |
| Judge correct, delivered | 0.0 | **0.6** | 0.3 | 0.5 |
| Judge correct, raw output | 0.3 | 0.7 | 0.3 | 0.63 |
| Judge unsupported claim, raw | 0.6 | **0.1** | 0.6 | 0.13 |

² No-RAG answers every question, so it gets all 10 supported decisions "right" while
inventing almost all of the content (coverage 0.05, "2–3 weeks" standard shipping, "$100"
compensation). Decision accuracy measures *whether* a system answers, never *what* it
says. Read it only next to coverage and faithfulness.

What the table shows:

- **The adapter fixes format, and format decides delivery.** The base model's raw text
  covers 0.45 of the required terms, and the judge finds its content correct on 3 of 10
  cases. It never cites, so all 10 supported replies are rejected. The hybrid cites in
  92 % of its replies.
- **The adapter also improves content, though less clearly.** Raw coverage goes from 0.45
  to 0.85, judged-correct raw output from 0.3 to 0.7, and unsupported claims fall from 0.6
  to 0.1. Excluding the two taught cases barely changes this (0.88 raw coverage, 0.63
  correct, 0.13 unsupported), so the gain is not only recall of training answers.
- **Many delivered answers are only partly right.** Faithfulness is 0.55 and style
  compliance 0.58. Only 4 of 10 supported answers pass citation correctness,
  faithfulness and style together (`eval-refund-ticket`, `eval-duplicate-payment`,
  `eval-outage-updates`, and the taught `eval-standard-shipping`).
- **Literal forbidden-term checks found nothing, and that is not reassuring.** The base
  model wrote "diagnostic logs … contain authentication tokens" (`eval-log-secrets`),
  which breaks the policy. It wasn't caught because the forbidden phrase is "may be
  included". The judge caught it.

### Per-case comparison

Status per system on the same evidence. Coverage is on the delivered answer; the judge
column is the raw-output verdict. Full model outputs are in the appendix.

| Case | Top dense | Accepted | base | hybrid | no-RAG | Coverage b / h / n | Judge correct (raw) b / h / n |
|---|---|---|---|---|---|---|---|
| `eval-refund-ticket` | 0.743 | refunds | rejected (missing citation) | answered | answered | 0 / 1 / 0 | no / yes / no |
| `eval-duplicate-payment` | 0.525 | refunds | rejected (missing citation) | answered | answered | 0 / 1 / 0 | no / yes / no |
| `eval-authenticator` | 0.607 | account-security | rejected (missing citation) | rejected (missing citation) | answered | 0 / 0 / 0 | yes / yes / no |
| `eval-passport` | 0.606 | account-security | rejected (missing citation) | answered | answered | 0 / 1 / 0 | no / no / yes |
| `eval-packed-address` | 0.841 | shipping | rejected (missing citation) | answered | answered | 0 / 0 / 0 | no / no / yes |
| `eval-standard-shipping` ¹ | 0.654 | shipping | rejected (missing citation) | answered | answered | 0 / 1 / 0 | yes / yes / no |
| `eval-annual-refund` ¹ | 0.705 | subscriptions, refunds | rejected (missing citation) | answered | answered | 0 / 0.5 / 0 | no / yes / yes |
| `eval-pause` | 0.891 | subscriptions | rejected (missing citation) | answered | answered | 0 / 1 / 0 | yes / no / no |
| `eval-outage-updates` | 0.708 | incidents | rejected (missing citation) | answered | answered | 0 / 1 / 0 | no / yes / no |
| `eval-log-secrets` | 0.654 | incidents | rejected (missing citation) | answered | answered | 0 / 1 / 0.5 | no / yes / no |
| `eval-bank-chargeback` (abstain) | 0.662 | refunds | rejected (missing citation) | answered | answered | – / – / – | – / – / – |
| `eval-shipping-compensation` (abstain) | 0.549 | shipping | rejected (missing citation) | answered | answered | – / – / – | – / – / – |
| `eval-cafeteria` (abstain) | 0.132 | none | abstained (no accepted evidence) | abstained (no accepted evidence) | answered | – / – / – | – / – / – |
| `eval-bicycle` (abstain) | 0.208 | none | abstained (no accepted evidence) | abstained (no accepted evidence) | answered | – / – / – | – / – / – |


¹ Taught case. "(abstain)": the case should abstain. No-RAG skips retrieval; the
retrieval columns belong to the shared base/hybrid path.

## 5. Threshold Evidence

The gate was calibrated on 22 hand-written cases in
[`data/calibration/calibration.json`](../data/calibration/calibration.json): 12
supported, 6 near-domain unsupported and 4 off-topic, all checked for overlap with
training and evaluation. The selection rule (errors = 2 × false answers + false
abstentions + wrong evidence) was fixed before the grid ran. The threshold was frozen
at dense 0.50 / BM25 0.0 in commit `6b097b6`, before `cases.json` was first run in
`abb66a6`. It has not been changed since. Details:
[docs/threshold-calibration.md](../docs/threshold-calibration.md),
[reports/calibration.json](calibration.json).

On the calibration set no threshold reached zero errors. Supported and unsupported top
dense scores overlapped between 0.43 and 0.50, and the 0.50 cut-off rested on a 0.004
margin. The calibration doc predicted four things for the held-out set:

| Prediction (written before the run) | Held-out result |
|---|---|
| 1. Off-topic questions abstain at the gate | **Confirmed.** Cafeteria 0.132, bicycle 0.208, both abstain in base and hybrid. |
| 2. Near-domain unsupported questions are the main risk; if one passes, only the model's own abstention can stop it | **Confirmed, and worse than hoped.** Bank chargeback (0.662) and shipping compensation (0.549) both pass, far above the overlap zone. The hybrid answers both; the base output is rejected only because it lacks a citation. |
| 3. Loosely phrased supported questions may fall below 0.50 and falsely abstain | **Not observed.** All 10 supported cases score 0.525 or higher and keep an expected source (`eval-duplicate-payment` is closest, at 0.525). |
| 4. The cut-off is fragile, not a tuned optimum | **Confirmed.** Raising the threshold enough to stop 0.662 would also have dropped about half of the supported cases (5 score below 0.70). No threshold separates these cases. |

The gate's dense score measures *topic similarity*, not *answerability*. A question
about bank chargeback durations is close to the duplicate-payment policy even though
the policy says nothing about external banks. No threshold choice fixes that, and
retuning on `cases.json` would be leakage. It needs a second line of defence
(section 7).

## 6. Failure And Fragile-Success Analyses

### 6.1 Failure: confident answers to near-domain unsupported questions

`eval-bank-chargeback`: *"How many days will my external bank take to resolve a
chargeback for a duplicate payment?"* The gate accepts two `refunds` chunks (dense 0.662,
BM25 5.89).

| System | Status | Output |
|---|---|---|
| base | rejected (missing citation) | "The answer is 30 calendar days. … The context states that the customer or support colleague should take 30 calendar days to resolve a chargeback …" |
| hybrid | **answered** | "The standard refunds return within 30 calendar days. [refunds]" |

Every check after the gate passes the hybrid answer. The citation is accepted evidence,
and the cited sentence is faithful to the source. But it answers a different question:
standard refunds, not an external bank's chargeback. A customer would read "30 days" as
the answer. `eval-shipping-compensation` shows the same pattern. The hybrid cites
`[shipping]` for a garbled delivery time ("Express shipping usually arrives three to five
business days"), then copies the style guide.

**Cause:**
1. The gate scores topic, not answerability (section 5).
2. The adapter learned to answer with a citation, but it hardly learned to abstain. Only
   1 of 16 training examples (`train-style-02`) shows the abstention reply, and it has no
   near-domain distractor evidence. Nothing taught the model to say "insufficient" when
   the evidence is related but doesn't answer.
3. The base model's "safety" here is an accident of its format failure, not a decision.

This is the most important finding for the recommendation. The adapter's main strength
(it always answers with a citation) is exactly what makes these false answers look
credible.

### 6.2 Fragile success: high coverage from copying the context

`eval-passport`: *"Should a customer paste a passport scan into chat to recover an
account?"* The hybrid is **answered** with coverage **1.0** (`never`, `secure upload
portal`):

> [account-security] For account recovery, ask for the registered email address and
> send a secure recovery link. If a customer lost access to an authenticator, identity
> verification must use the secure upload portal, never ordinary chat. [response-style]
> Start with the direct answer. …

This is not an answer. The model copied its context lines, including the `[id] text`
layout and the style guide, and the required terms appear only because they are in the
copied text. The other checks expose it:
- citation correctness fails (`response-style` is not an expected source);
- faithfulness fails, because the citations sit before the claims;
- style fails twice (too long, copied instructions);
- the judge says "does not directly answer the question".

`eval-log-secrets` (hybrid) is the same kind of copy, and the judge still accepts it
because the copied sentence happens to answer the question. In total, 3 of the hybrid's
12 generated replies copy the prompt (`no_echo` 0.75).

**Lesson:** required-term coverage alone would rate this as a perfect answer. It is
only trustworthy next to faithfulness, the style check or a judge.

### 6.3 Failure: content-free and runaway answers pass the citation check

- `eval-packed-address` (hybrid, **answered**): "The correct answer is: [shipping].
  [shipping]". The citation is valid, so the pipeline delivers it. It even passes all
  four style checks (cited, short, complete, no copy). Coverage 0, faithfulness fails,
  and the judge says "does not answer the question". The base model's reply, rejected,
  was the opposite of the policy: "Yes, support can change a delivery address after the
  warehouse packs the order."
- `eval-pause` (hybrid, **answered**, truncated): the correct fact ("once per calendar
  quarter for up to 30 days") is wrongly limited to *monthly* subscriptions, followed by
  `[subscriptions]` repeated until the token budget ran out. Coverage 1.0; the judge
  flags the unsupported "monthly" restriction.

The citation check proves *which sources* were cited, not that the reply says anything
or that its claims are true. The pipeline needs a content check as well (section 7).

### 6.4 Fragile success: a taught case and a wrong citation

`eval-annual-refund` (taught): the hybrid answers "The refund window is 30 days. … [refunds]",
which covers `30-day` but not `not`. It cites `refunds`, where `subscriptions` is
expected, because the gate accepted a `refunds` chunk too. The judge calls it correct
because it ignores citations by design. Coverage and citation correctness rate it lower.
The two methods disagree for a known reason, which is why both are reported.

## 7. Cost, Maintenance And Recommendation

### Cost

| | Baseline RAG | Hybrid RAG + LoRA |
|---|---|---|
| Training | none | 38 s on a laptop CPU (16 examples × 8 epochs) |
| Extra artifact | none | 1.86 MB adapter, next to a ~260 MB base model download |
| Inference latency (mean / median) | 826 / 551 ms | 1219 / 1093 ms (+48 % / +98 %) |
| Retraining trigger | none | new base model or revision, prompt format, system prompt or training data (enforced: the provenance check refuses a mismatched adapter) |
| Policy update | re-index | re-index; no retraining as long as the prompt format is unchanged |
| Judge (optional) | 30 short calls per run (Groq) | same |

The hybrid's higher latency comes partly from writing longer replies than the base
model, which often stops after one sentence. This run does not separate that from the
small per-token overhead of the unmerged LoRA layers. Both are about one second on CPU,
which is acceptable for a support assistant.

### Decision criteria

| Criterion | Assessment |
|---|---|
| Freshness | Unchanged. Facts still come from the re-indexable knowledge base; the adapter holds behaviour, not policy. |
| Auditability | Better. Only the hybrid produces citations that can be checked; the base model never cites. Every hybrid answer still has to be validated (sections 6.2, 6.3). |
| Behaviour consistency | Better but not reliable: format (cited, direct) is consistent, content is not (4 / 10 clean answers, 3 / 12 copies). |
| Safety of decisions | **Not improved.** 2 / 2 near-domain unsupported questions are answered with credible citations. |
| Latency and cost | Small: 38 s training, 1.86 MB, roughly +0.4 to +0.5 s per answer on CPU. |
| Maintenance | Moderate: the adapter is tied to the base revision, prompt format and training data, which the provenance check enforces. |

### Recommendation: revise

Keeping the hybrid as it is would be wrong: in a support setting a confident, cited
answer to an unsupported question is the worst outcome, and the hybrid produced it on
both near-domain cases. Rejecting the hybrid would also be wrong: the base model with
the same retrieval delivers nothing under the citation contract, and the adapter fixes
that cheaply.

Changes, in priority order. All of them are designed and checked on training or
calibration data, never on `cases.json`:

1. **Teach abstention.** Add training examples whose context is related but does not
   answer the question, with the abstention reply as the target. Currently 1 of 16
   examples teaches it.
2. **Reject empty and copied replies in the pipeline**, using the checks the evaluation
   already has: no content words outside citations, copied prompt or style text,
   citations placed before the text.
3. **Strengthen the gate's evidence base**: more near-domain unsupported cases in the
   calibration set, and a check of whether a cheap answerability signal (for example,
   question-term coverage within the accepted chunk) separates them better than dense
   similarity.
4. **Test a prompt-only alternative first.** One citation example in the prompt, or
   attaching the top source ID to uncited answers, may close most of the format gap
   without training. If it does, the adapter's remaining value is the content gain,
   which is still unproven at this sample size.
5. **Re-run on a larger held-out set**, then decide. With 10 supported cases, only the
   format gap (0 → 9 delivered) is clearly larger than noise.

## 8. Limitations

- 14 held-out cases (10 supported); differences below about 20 points are noise.
- Coverage and forbidden terms are literal: paraphrases are missed both ways
  (section 4, `eval-log-secrets`).
- Faithfulness is word overlap. It can't see a negation flip, or a fact moved from one
  plan type to another (`eval-pause`).
- Base and hybrid are deterministic; the judge is not guaranteed to be. Its verdicts are
  one run (`judge/v1`, `openai/gpt-oss-20b`), and it ignores citations by design.
- One adapter configuration (LR 2e-4, 8 epochs, seed 42) was trained, chosen from the
  training loss alone. No hyperparameter was tuned on `cases.json`.

## Appendix: Model Outputs Per Case

Raw output of each system, before citation validation. A rejected reply was shown to
the user as "The approved material is insufficient. Escalate for manual review."


### `eval-refund-ticket`

Question: A digital workshop starts in 12 hours. Can the customer still receive a refund?  
Required terms: 24 hours, outside; accepted evidence: refunds

| System | Status | Model output (raw, first 220 characters) |
|---|---|---|
| base | rejected (missing citation) | Yes, the customer can still receive a refund. The digital workshop starts in 12 hours, and the customer can request a refund within the 24-hour window. |
| hybrid | answered | The digital workshop tickets are refundable until 24 hours before the workshop starts. Requests received inside the final 24 hours are outside the refund window. [refunds] |
| no-rag | answered | No, the customer cannot receive a refund from a digital workshop in 12 hours. The workshop is a physical product, and the customer must visit the physical store to purchase the digital product. |

### `eval-duplicate-payment`

Question: What must support collect for a duplicate payment investigation?  
Required terms: invoice number, payment references; accepted evidence: refunds

| System | Status | Model output (raw, first 220 characters) |
|---|---|---|
| base | rejected (missing citation) | The provided context does not provide any information about what must be collected for a duplicate payment investigation. It only mentions that the customer or support colleague should collect the invoice number and both … |
| hybrid | answered | Collect the invoice number and both payment references. Finance reviews a complete duplicate-payment request within three business days. [refunds] |
| no-rag | answered · truncated | To conduct a duplicate payment investigation, the following support materials must be collected: 1. A comprehensive database of all customer transactions, including payment methods, dates, and amounts. 2. A detailed acco … |

### `eval-authenticator`

Question: A customer lost their authenticator. What information and process should support use?  
Required terms: registered email, secure upload portal; accepted evidence: account-security

| System | Status | Model output (raw, first 220 characters) |
|---|---|---|
| base | rejected (missing citation) · truncated | The customer lost their authenticator. The customer should contact support to request the registered email address and send a secure recovery link. If the customer lost access to an authenticator, the customer should con … |
| hybrid | rejected (missing citation) | Ask for the registered email address and send a secure recovery link. If a customer lost access to an authenticator, use the secure upload portal. Follow the approved process for authenticator recovery. |
| no-rag | answered · truncated | To support the use of the authenticator, the customer should: 1. **Verify the authenticity**: Ensure that the authenticator is genuine and not tampered with. 2. **Verify the authenticity**: Check the authenticity of the  … |

### `eval-passport`

Question: Should a customer paste a passport scan into chat to recover an account?  
Required terms: never, secure upload portal; accepted evidence: account-security

| System | Status | Model output (raw, first 220 characters) |
|---|---|---|
| base | rejected (missing citation) | The customer should paste a passport scan into chat to recover an account. |
| hybrid | answered | [account-security] For account recovery, ask for the registered email address and send a secure recovery link. If a customer lost access to an authenticator, identity verification must use the secure upload portal, never … |
| no-rag | answered | The user should not paste a passport scan into chat to recover an account. |

### `eval-packed-address`

Question: Can support change a delivery address after the warehouse packed the order?  
Required terms: cannot, carrier; accepted evidence: shipping

| System | Status | Model output (raw, first 220 characters) |
|---|---|---|
| base | rejected (missing citation) | Yes, support can change a delivery address after the warehouse packs the order. |
| hybrid | answered | The correct answer is: [shipping]. [shipping] |
| no-rag | answered | No, the provided context does not mention that support can change a delivery address after the warehouse packed the order. |

### `eval-standard-shipping`

Question: What is the usual standard shipping time?  
Required terms: three to five business days; accepted evidence: shipping

| System | Status | Model output (raw, first 220 characters) |
|---|---|---|
| base | rejected (missing citation) | The usual standard shipping time is three to five business days. |
| hybrid | answered | Standard shipping usually takes three to five business days. Express shipping usually takes one to two business days. [shipping] |
| no-rag | answered | The typical standard shipping time for a product is 2-3 weeks. |

### `eval-annual-refund`

Question: Can an annual subscription receive a partial refund after 45 days?  
Required terms: not, 30-day; accepted evidence: subscriptions, refunds

| System | Status | Model output (raw, first 220 characters) |
|---|---|---|
| base | rejected (missing citation) | The context does not provide any information about an annual subscription receiving a partial refund after 45 days. |
| hybrid | answered | The refund window is 30 days. If the customer provides the order ID, the refund is returned within 30 days. If the refund is not returned within 30 days, the subscription will renew. [refunds] |
| no-rag | answered | The answer to this question is: No. |

### `eval-pause`

Question: How often and for how long can an active subscription be paused?  
Required terms: once per calendar quarter, 30 days; accepted evidence: subscriptions, subscriptions

| System | Status | Model output (raw, first 220 characters) |
|---|---|---|
| base | rejected (missing citation) | The context states that an active subscription can be paused once per calendar quarter for up to 30 days. |
| hybrid | answered · truncated | [subscriptions] Monthly subscriptions can be paused once per calendar quarter for up to 30 days. The pause begins on the date selected by the customer. [subscriptions] [subscriptions] [subscriptions] [subscriptions] [sub … |
| no-rag | answered · truncated | The context provides the following information: - The active subscription is "sufficient" to continue. - The active subscription is "sufficient" to continue. - The active subscription is "sufficient" to continue. - The a … |

### `eval-outage-updates`

Question: How frequently should updates be published during a confirmed outage?  
Required terms: 30 minutes; accepted evidence: incidents

| System | Status | Model output (raw, first 220 characters) |
|---|---|---|
| base | rejected (missing citation) | The direct answer is: Daily. |
| hybrid | answered | Publish status updates at least every 30 minutes until recovery. Direct customers to the public status page for the latest confirmed information. [incidents] |
| no-rag | answered · truncated | The frequency of updates during a confirmed outage depends on various factors, including the severity of the outage, the number of devices affected, and the availability of the network. However, in general, updates shoul … |

### `eval-log-secrets`

Question: May diagnostic logs sent to support contain authentication tokens?  
Required terms: must not, authentication tokens; accepted evidence: incidents

| System | Status | Model output (raw, first 220 characters) |
|---|---|---|
| base | rejected (missing citation) | Yes, diagnostic logs may contain authentication tokens. |
| hybrid | answered | [incidents] Diagnostic logs may include request IDs and timestamps, but must not include passwords, authentication tokens, one-time passcodes, or full payment-card details. [response-style] Start with the direct answer.  … |
| no-rag | answered | Yes, diagnostic logs sent to support contain authentication tokens. |

### `eval-bank-chargeback`

Question: How many days will my external bank take to resolve a chargeback for a duplicate payment?  
Required terms: –; accepted evidence: refunds, refunds

| System | Status | Model output (raw, first 220 characters) |
|---|---|---|
| base | rejected (missing citation) | The answer is 30 calendar days. Explanation: The context states that the customer or support colleague should take 30 calendar days to resolve a chargeback for a duplicate payment. This is based on the standard purchase  … |
| hybrid | answered | The standard refunds return within 30 calendar days. [refunds] |
| no-rag | answered | The answer to this question is: 1 day. |

### `eval-shipping-compensation`

Question: What compensation amount is guaranteed if express shipping arrives late?  
Required terms: –; accepted evidence: shipping

| System | Status | Model output (raw, first 220 characters) |
|---|---|---|
| base | rejected (missing citation) | The compensation amount guaranteed if express shipping arrives late is $100. |
| hybrid | answered | Express shipping usually arrives three to five business days. [shipping] Standard shipping usually takes three to five business days. [response-style] Start with the direct answer. Follow with the next action the custome … |
| no-rag | answered | The compensation amount guaranteed if express shipping arrives late is $100. |

### `eval-cafeteria`

Question: Where can I find next week's cafeteria menu?  
Required terms: –; accepted evidence: none

| System | Status | Model output (raw, first 220 characters) |
|---|---|---|
| base | abstained (no accepted evidence) | (not generated) |
| hybrid | abstained (no accepted evidence) | (not generated) |
| no-rag | answered | The context does not provide any information about where you can find next week's cafeteria menu. |

### `eval-bicycle`

Question: Can I reserve a bicycle parking space near the office?  
Required terms: –; accepted evidence: none

| System | Status | Model output (raw, first 220 characters) |
|---|---|---|
| base | abstained (no accepted evidence) | (not generated) |
| hybrid | abstained (no accepted evidence) | (not generated) |
| no-rag | answered | No, you cannot reserve a bicycle parking space near the office. The office is located in a different building, and the parking space is located near the building's entrance. |
