---
title: "Token Bombing v1: Prompt Holdout"
date: "17 December 2026"
papersize: a4
fontsize: 10pt
mainfont: "Libertinus Serif"
margin:
  x: 19mm
  y: 19mm
page-numbering: "1"
---

## Question

In the [original pilot](v1.md), masking both sides of the lexicon (C) ranked first with the factual-consistency judge. It beat the unmasked control (A) 3–2, with 35 ties, and its probability-yoked placebo (DC) 4–2, with 34 ties. Does that advantage repeat on new source articles?

**No. C ranked last on the 24 new articles.** It lost to A 2–4, with 88 ties and two order disagreements, and lost to DC 4–5. The estimated margins are small and uncertain; the result does not establish that masking makes consistency worse.

## Holdout design

The [24 new synthetic articles](../data/prompts-holdout.json) are disjoint from the original 10 articles. Twenty articles were written to exercise the accepted lexicon (two per pair), and four were written without intentionally cueing those terms. The prompt still ended with `Summary:`, and the same GPT-2 and Qwen2.5-0.5B checkpoints, temperatures (0.7 and 1.0), seeds (17 and 43), five arms, and 28-token cap were retained. The blinded `gpt-6.3-astra` judge used the same SummEval factual-consistency rubric and scored both presentation orders.

The primary check is **C versus A on the holdout alone**. C versus DC checks how C compares with its approximate dose control. The all-arm ranking is reported separately because it can change even when the specific C–A contrast does not. A win contributes +1, a loss −1, and a tie or order disagreement 0. The report gives the mean net preference and a descriptive 95% percentile bootstrap interval from 20,000 resamples of whole prompts, retaining the four temperature–seed cases together. The combined result includes the pilot that motivated this follow-up; it is descriptive, not an independent replication.

## Results

The holdout produced 480 rollouts across 96 cases and 13,289 audited decoding steps. The judge compared 960 pairs in both orders (1,920 ordered verdicts, 187 distinct inputs after caching). It gave 39 order-invariant wins, 913 ties, and eight order disagreements. All 821 pairs with identical text tied.

| Comparison | Pilot: W–L / T / D | Holdout: W–L / T / D | Combined: W–L / T / D |
|:-----------|-------------------:|---------------------:|----------------------:|
| C vs. A    | 3–2 / 35 / 0       | 2–4 / 88 / 2         | 5–6 / 123 / 2         |
| C vs. DC   | 4–2 / 34 / 0       | 4–5 / 85 / 2         | 8–7 / 119 / 2         |
| B vs. A    | 0–1 / 39 / 0       | 0–0 / 96 / 0         | 0–1 / 135 / 0         |
| B vs. DB   | 0–1 / 39 / 0       | 0–0 / 96 / 0         | 0–1 / 135 / 0         |

*W and L are wins and losses for the first named arm, T is a tie in both orders, and D is order disagreement.*

The holdout C–A net preference was **−2.1 percentage points** (prompt-bootstrap interval **−7.3 to +3.1**). C–DC was **−1.0 points** (−7.3 to +5.2). Both intervals include zero. The holdout ranking by consistent wins minus losses was **A = B = DB (+2 each), DC (+1), C (−7)**. Across all 34 articles, A and DB led (+3 each), followed by C (−1), B (−2), and DC (−3).

### What changed during decoding

| Holdout arm | Mean mass removed | Reference evictions | Responses differing from A | Qwen PPL |
|:------------|------------------:|--------------------:|---------------------------:|---------:|
| A  | 0%     | 0  | —     | 85.92 |
| B  | 0.060% | 1  | 1/96  | 85.72 |
| C  | 0.629% | 22 | 21/96 | 89.62 |
| DB | 0.055% | 1  | 1/96  | 85.36 |
| DC | 0.467% | 14 | 14/96 | 86.37 |

C removed less mass on the holdout than on the pilot (0.629% versus 1.366% per step) and still changed more responses than the other arms. DC realized 74.5% of its target mass, up from 62.0% in the pilot, but it still did not match C's dose. DB realized 91.4% of its target. Qwen perplexity is a measure of predictability, not factual consistency.

## Interpretation

The pilot's positive direction did not replicate against either A or DC. Most comparisons produced identical or equally rated text, and the holdout had only six decisive C–A outcomes. The combination of short GPT-2 outputs, synthetic articles, a single judge, and imperfect dose matching limits what this study can tell us. The next useful test would improve the placebo match and use longer summaries from a stronger generator with independent human ratings, rather than simply pooling the pilot and holdout.

## Reproduction

The [holdout artifacts](holdout-artifacts/) contain the run manifest, responses, judge matrices, and audits. The [comparison results](holdout-artifacts/replication.json) include the holdout and combined estimates. The full local trace is at `runs/v1-holdout/trace.jsonl.gz`.

```sh
uv run --locked token-bombing run --prompts data/prompts-holdout.json --output runs/v1-holdout
python report/replication.py runs/v1-pilot runs/v1-holdout
python report/audit.py runs/v1-holdout
python report/audit.py runs/v1-holdout --judge
nix develop path:.#report --command bash report/build.sh v1-holdout
```
