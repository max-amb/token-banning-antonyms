---
title: "Token Bombing v1: Longer Outputs and Qwen"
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

The 28-token cap truncated 663 of 680 GPT-2 outputs in the [pilot](v1.md) and [holdout](v1-holdout.md). Does giving the model more room change the factual-consistency comparison? And does the intervention behave similarly in a different generator?

**The longer run found no advantage for masking both sides (C).** GPT-2's C went 1–1 against its unmasked control, while Qwen's C went 1–8. Qwen emitted EOS more often than GPT-2, but over half of its responses still hit the new cap.

## Design

The [12 articles](../data/prompts-long.json) are every other article in the fixed holdout order: one for each of the ten accepted lexicon pairs, plus two articles without deliberate lexical cues. Each generator ran the same five arms at temperatures 0.7 and 1.0 and seed 17, with a 96-token cap. This gives 24 paired cases and 120 rollouts per generator. The 28-token reference is the same 24 GPT-2 cases from the archived holdout, not the full holdout. The prompt template, probability masks, placebo matching, and two-order `gpt-6.3-astra` factual-consistency judge were unchanged.

The new generators were GPT-2 and **Qwen2.5-0.5B base**, not a chat-tuned Qwen model. Both tokenizers accepted the same ten lexical pairs but encoded 44 and 47 eligible token IDs, respectively. The report includes word counts because token lengths are not directly comparable across tokenizers. Both use the same independent perplexity scorer, **SmolLM2-135M**, so the new perplexity numbers should not be compared with the earlier Qwen-scored values. Judge preferences compare arms within a generator, not absolute quality across generators. Net preference counts a win as +1, a loss as −1, and ties and order disagreements as zero. The descriptive 95% intervals resample articles, keeping both temperatures together.

## Response lengths

| Generator and cap | Responses | Mean generated tokens | Mean words | Hit cap | EOS |
|:------------------|----------:|----------------------:|-----------:|--------:|----:|
| GPT-2, 28 (archived subset) | 120 | 28.00 | 23.83 | 120 (100%) | 0 |
| GPT-2, 96                 | 120 | 92.64 | 75.44 | 110 (91.7%) | 10 |
| Qwen2.5-0.5B, 96          | 120 | 77.23 | 63.25 | 65 (54.2%) | 55 |

## GPT-2: what changed with a longer cap?

All 120 matched GPT-2 responses reproduced the archived first 28 token IDs exactly. Increasing the cap made the continuations more than three times as long on average, but the new cap still set the length in most cases.

On the matched cases, C's one-win advantage over A at 28 tokens became one win and one loss at 96 tokens, with 21 ties and one order disagreement. The paired change in net preference was **−4.2 percentage points** (prompt-bootstrap interval **−16.7 to +8.3**). Against DC, C went from 2–0 to 2–2, with 19 ties and one order disagreement at 96 tokens. B tied both A and DB on all 24 cases at either cap.

Longer continuations can also add claims no summary needs. For example, on `holdout-enrollment` at temperature 0.7, A reproduced the reported enrollment counts, although it included filler. C instead invented September dates and a university affiliation. This was the one longer GPT-2 case where A beat C in both orders.

## Qwen: what changed with a different generator?

| Comparison within Qwen | Wins | Losses | Ties | Order disagreements |
|:-----------------------|-----:|-------:|-----:|--------------------:|
| C vs. A  | 1 | 8 | 15 | 0 |
| C vs. DC | 2 | 9 | 13 | 0 |
| B vs. A  | 1 | 1 | 22 | 0 |
| B vs. DB | 1 | 2 | 21 | 0 |

C ranked last on Qwen: DB (+11), A and DC (+6 each), B (+5), C (−28). Its net preference was **−29.2 percentage points** against A (prompt-bootstrap interval **−54.2 to −4.2**) and also −29.2 against DC (−50.0 to −8.3). Six of the twelve articles had a net C loss against A across their two temperatures, one had a net win, and five had no net preference. This is a negative result for this setup, not evidence that all Qwen models or prompts behave the same way.

On `holdout-roof` at temperature 0.7, the article said the board **approved** funding for a roof and rejected a second entrance. At the first point of divergence, C removed 92.6% of the next-token mass, including the unmasked sample ` approved`. It sampled ` killed` instead and went on to say the entrance proposal prevailed. The judge preferred the unmasked response in both orders.

## Interpretation

Giving GPT-2 more tokens did not reveal a consistency benefit. The Qwen run showed a clearer downside for C than the longer GPT-2 run, under this template and on these articles. C removed **1.246%** of mass per step on Qwen versus **0.692%** on GPT-2. The DC placebo realized only **67.9%** of its matched target mass on Qwen and **77.9%** on GPT-2, so C–DC does not cleanly separate the choice of words from the amount of mass removed. The experiment used base models, one seed, one LLM judge, and a small set of synthetic articles. Neither experiment measured across-model factual quality directly.

## Reproduction

The [comparison data](long-artifacts/comparison.json), [GPT-2 artifacts](long-artifacts/gpt2/), and [Qwen artifacts](long-artifacts/qwen/) include response lengths, judge matrices, token-mask metrics, and audit results. The local runs contain the compressed traces.

```sh
uv run --locked token-bombing run --prompts data/prompts-long.json --output runs/v1-long-gpt2 \
  --seeds 17 --max-new-tokens 96 --ppl-model HuggingFaceTB/SmolLM2-135M \
  --ppl-revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --threads 2
uv run --locked token-bombing run --prompts data/prompts-long.json --output runs/v1-long-qwen \
  --model Qwen/Qwen2.5-0.5B --seeds 17 --max-new-tokens 96 \
  --ppl-model HuggingFaceTB/SmolLM2-135M \
  --ppl-revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --threads 2
python -m report.long_run runs/v1-holdout runs/v1-long-gpt2 runs/v1-long-qwen --check-prefixes
nix develop path:.#report --command bash report/build.sh v1-long
```
