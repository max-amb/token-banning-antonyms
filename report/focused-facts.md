---
title: "Token Bombing: Focused Fact Follow-up"
date: "17 December 2026"
papersize: a4
fontsize: 10pt
mainfont: "Libertinus Serif"
margin:
  x: 19mm
  y: 19mm
page-numbering: "1"
---

## What changed

The [v2 summary run](v2.md) never sampled a registered multi-token phrase, and the [investigation](investigation.md) found that the same random stream was reused across articles. This follow-up tests a narrower question: **when a generator is likely to use one of two factual phrases, can masking it help or hurt its answer?** It is a targeted mechanism test, not a replication of free-form GPT-2 summarization.

**Masking both phrases made answers less accurate in this test.** The unmasked model supported 56 of 72 target facts; C supported 45 of 72, a drop of **15.3 percentage points**. Unlike the original v2 run, this run regularly exercised the phrase masks.

- **Independent sampling blocks:** derive a seed from the article ID and replicate with SHA-256. Share the resulting seed across the five arms within that block, but never reuse it across different article–replicate blocks.
- **Prompt and model:** use Qwen2.5-0.5B-Instruct with an article, a question about one prespecified fact, two plain-text alternatives, and the assistant prefix `The answer is`. The generator must emit the full phrase itself. Only that article's focal phrase pair is active; the ten single-token pairs are not mixed into this test.
- **Exposure gate:** an unmasked development run must complete a registered phrase on at least 70% of answers overall and 50% for every phrase pair. Only after it passes do we run a new held-out set. Do not filter held-out cases based on their effects.
- **Fact labels:** a blinded `gpt-6.2-sol` judge labels the answer **supported**, **contradicted**, or **omitted** for the prespecified fact. Faithful paraphrases count as supported; asserting both sides counts as contradicted. A non-answer or refusal to say does not count as success. The primary comparison is C vs. A on the supported-fact rate; intervals bootstrap whole articles.

## Control-only calibration

The first format, with backticks around each choice, yielded **7/24 registered completions (29.2%)** and failed the exposure gate. Qwen often copied the formatting, so the rendered answer contained the correct words without the registered pre-spaced token path. Removing the backticks and presenting two plain choices raised exposure to **21/24 (87.5%)** on the same development articles and seeds. All six pairs met their minimum. This selected the format, not the held-out prompts.

In a separate [one-token seed check](fact-artifacts/seed-check/comparison.json), GPT-2 used the same 92 prompts and temperature settings as v2. The archived shared seed produced the token ` It` **92 times**. With prompt-scoped seeds it appeared **twice**, and the model sampled **22 distinct first token IDs**. This verifies diversification of the draws, not summary quality: 51 of the first tokens were newlines.

## Held-out design

The [24 new articles](../data/facts-holdout.json) contain four distinct cases per phrase pair, two with each gold side. Each article ran through all five arms at temperature 0.7 with three independently derived replicates, capped at 20 new tokens: **72 paired cases and 360 responses**. The original donor and placebo logic is retained. On matched placebo steps, we also record the entire eligible mass, which is an upper bound on the amount a placebo can remove without touching lexicon tokens.

## Held-out results

| Arm | Supported | Contradicted | Omitted | Registered phrase completed |
|:----|----------:|-------------:|--------:|----------------------------:|
| A — unmasked | 56/72 (77.8%) | 16 | 0 | 67 |
| B — block less likely | 55/72 (76.4%) | 15 | 2 | 64 |
| C — block both | 45/72 (62.5%) | 19 | 8 | 0 |
| DB — B placebo | 56/72 (77.8%) | 16 | 0 | 67 |
| DC — C placebo | 56/72 (77.8%) | 16 | 0 | 68 |

The held-out control passed the exposure gate again: **67 of 72 completions (93.1%)**, with at least 11 of 12 per pair. C displaced the same-prefix reference token at a phrase mask **78 times**. Its first sampled-token divergence from A was at a phrase mask in 67 cases. The audit verified 72 distinct sampling seeds, shared only across the arms of their corresponding trial.

The paired drop in supported facts for **C vs. A was 15.3 percentage points** (95% article-bootstrap interval **−23.6 to −8.3**). Twelve correct control answers stopped being correct under C: seven became contradictions and five became omissions. One previously wrong answer became correct. For example, on `fact-seed-names`, replicate 79, the article said the seed name search was **case insensitive**. A gave that answer; C said **case-sensitive**, which escaped the registered token paths.

B's difference from A was **−1.4 points** (−5.6 to +2.8). Both placebos had the same fact labels as A in every paired case. Sol graded 118 distinct inputs; its labels agreed with the deterministic check on all 223 answers that consisted of an exact choice after trimming punctuation and formatting. Other labels, including paraphrases, were still LLM judgments.

### Why the placebo still doesn't isolate lexical choice

On **70 of 74 matched DC steps**, C's requested mass exceeded *all* eligible mass available to the placebo at that step. Even with an exact fractional mask, only **2.1% of the requested total mass could have been matched** at those positions without removing excluded tokens. The current whole-token match covered **2.0%** of the requested mass when capped at each step's target; its uncapped removal was 2.4% because a few steps overshot their targets. The C–A result is informative, but the C–DC comparison does not separate the effect of the phrase choice from the effect of removing so much probability.

## Interpretation

Better exposure turned the earlier null result into an observable treatment effect on this task. Here both options are named and one is the correct answer, so suppressing both can remove the model's most natural way to state a true fact. This shows a cost of the intervention in a phrase-heavy setting, not a general effect on open-ended summarization. To test a benefit there, a follow-up should target source-inconsistent alternatives rather than blocking both sides indiscriminately and should only claim a dose-matched comparison where the target is attainable.

## Reproduction

```sh
uv run --locked token-bombing run --version 2 --task focused-fact \
  --prompts data/facts-holdout.json --model Qwen/Qwen2.5-0.5B-Instruct \
  --model-revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --output runs/v2-facts-heldout --temperatures 0.7 --seeds 17 43 79 \
  --max-new-tokens 20 --skip-perplexity
uv run --locked python -m report.fact_scores judge runs/v2-facts-heldout
uv run --locked python -m report.fact_scores analyze runs/v2-facts-heldout
nix develop path:.#report --command bash report/build.sh focused-facts
```

The [development artifacts](fact-artifacts/) retain both calibration formats and the seed check. The [held-out artifacts](fact-artifacts/heldout/) include all responses, fact labels, the statistical summary, and the raw trace. Their checksums are in `report/fact-artifacts/SHA256SUMS`. Earlier experiments and results are unchanged.
