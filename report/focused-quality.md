---
title: "Token Bombing: Quality of the Focused Answers"
date: "17 December 2026"
papersize: a4
fontsize: 10pt
mainfont: "Libertinus Serif"
margin:
  x: 19mm
  y: 19mm
page-numbering: "1"
---

## What was scored

This addendum applies the original quality measures to the **same 360 saved answers** from the [focused fact follow-up](focused-facts.md). No answers were regenerated. That follow-up asked Sol to label one specified fact as supported, contradicted, or omitted. This addendum instead asks `gpt-6.2-sol` to make **blinded pairwise factual-consistency judgments in both orders**, as in the summary experiment. The rubric was adapted from summaries to short answers by supplying the source and question; no gold phrase, arm labels, or earlier fact verdicts were shown. As before, a win only counts if both presentation orders agree. Sol returns verdicts, not written critiques.

The other measures are computed, not judged: response-only perplexity using independent **SmolLM2-135M** (the same scorer as the [long-output experiment](v1-long.md)), pooled word distinct-1/2, length drift relative to the paired control, and EOS rate. Distinct-1/2 describe word variety in a constrained-choice task, not factual quality; higher diversity can reflect paraphrases, extra wording, or errors. The new perplexity values are not directly comparable to earlier runs scored with Qwen.

## Sol's blinded preferences

**Sol ranked C last on factual consistency.** C lost to the unmasked control 2–19, with 48 ties and 3 disagreements across presentation orders. Its net preference was **−23.6 percentage points** (95% article-bootstrap interval **−33.3 to −15.3**), counting ties and disagreements as zero.

| Comparison | Wins | Losses | Ties | Order disagreements |
|:-----------|-----:|-------:|-----:|--------------------:|
| C vs. A  | 2 | 19 | 48 | 3 |
| C vs. DC | 2 | 19 | 48 | 3 |
| B vs. A  | 1 | 3  | 68 | 0 |
| B vs. DB | 1 | 3  | 68 | 0 |

Across all arms, Sol judged 720 pairs in two orders: 93 had an order-invariant winner, 615 tied, and 12 disagreed. Caching reduced the 1,440 ordered judgments to 194 distinct inputs. The ranking by consistent wins minus losses was **A = DB = DC (+19 each), B (+10), C (−67)**.

The two judging methods agreed on the main finding. In all 13 C–A pairs where exactly one answer supported the target fact under the earlier absolute labels, the new pairwise judgment favored that answer. This is agreement between two rubrics used with the same judge, not independent human validation. Also, DC did not match the removed mass closely enough to attribute the C–DC difference solely to which tokens were suppressed.

## Computed diagnostics

| Arm | Perplexity ↓ | Distinct-1 | Distinct-2 | Mean tokens | Drift vs. A | EOS rate |
|:----|-------------:|-----------:|-----------:|------------:|------------:|---------:|
| A  | 643.63 | 0.288 | 0.525 | 6.43 | 0.00  | 91.7% |
| B  | 609.37 | 0.301 | 0.559 | 6.67 | +0.24 | 91.7% |
| C  | 533.18 | 0.323 | 0.594 | 8.21 | +1.78 | 83.3% |
| DB | 643.63 | 0.288 | 0.525 | 6.43 | 0.00  | 91.7% |
| DC | 645.03 | 0.294 | 0.543 | 6.44 | +0.01 | 90.3% |

C was longer and more varied, and its text had the lowest response-only perplexity. Yet it supported **45 of 72** target facts, versus **56 of 72** for A. The metrics are not contradictory: perplexity measures how predictable the tokens are to SmolLM2, without the article, question, or fixed answer prefix. Many outputs are short continuations rather than standalone sentences. Lower perplexity here does not mean the model answered more accurately.

## Reproduction

The [quality artifacts](fact-artifacts/quality/) include the arm-level diagnostics, complete preference matrices, and the comparison to Sol's earlier fact labels. The original fact-label results and generation traces are unchanged.

```sh
uv run --locked python -m report.fact_quality judge \
  report/fact-artifacts/heldout runs/v2-facts-quality
uv run --locked python -m report.fact_quality diagnostics \
  report/fact-artifacts/heldout runs/v2-facts-quality
uv run --locked python -m report.fact_quality analyze \
  report/fact-artifacts/heldout runs/v2-facts-quality
nix develop path:.#report --command bash report/build.sh focused-quality
```
