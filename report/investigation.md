---
title: "Why Token Bombing Hasn't Shown a Clear Effect"
date: "17 December 2026"
papersize: a4
fontsize: 10pt
mainfont: "Libertinus Serif"
margin:
  x: 19mm
  y: 19mm
page-numbering: "1"
---

## Bottom line

**Adding articles did not fix the two biggest problems: the new phrase masks never changed a sampled token, and the experiment reused the same sampling stream across different articles.** Arm C's v2 comparison with the control was 14 wins to 10 losses, but 68 of 92 cases supplied no order-invariant preference. The results do not establish equivalence or a reliable benefit.

This is a retrospective analysis of the [v2 run](v2.md), archived v1 responses and verdicts, and the recorded decoding traces. No new model calls were made.

## 1. Most new masks had nothing to stop

GPT-2 did not emit any of the 12 canonical phrase spellings in the 92 unmasked responses, even when looking at the decoded text rather than only the registered token paths. The new logic masked a phrase ending on seven B steps and 17 C steps without changing the sample on any of them. On C's phrase-mask steps, the median mass removed for those phrases was **0.000026%**; the largest was **0.125%**. Mentioning a phrase in the source did not make the base model likely to repeat it.

The older single-token rules did change C's responses, but an antonym pair is not itself a factual contradiction. A source can correctly say one facility is open and another is closed. Common words such as `like` and `public` also appear in unrelated constructions. Masking these tokens can change the continuation without targeting a factual error.

## 2. The added articles did not get independent sampling streams

The [sampling code](../src/token_bombing/model.py) reinitializes its generator with the same seed for every rollout. Sharing a random stream **within** a case makes the arms comparable. Reusing that stream **across articles** means the same per-position random draws compete against every article's token probabilities.

- All **92 of 92** v2 control responses, using seed 17, began with “It.” In the earlier pilot and holdout controls, **68 of 68** at seed 17 also began with “It”; **67 of 68** at seed 43 began with “The.”
- Of the 57 v2 C responses that first diverged from the control, **18** first removed `like` at generated token 31, and **12** first removed `public` at token 5. Those two combinations accounted for over half of all first divergences.

This does not prove the shared stream caused every repeated opening or every effect. It shows that the experiment measured one fixed sampling stream on many inputs, and that much of the observed intervention was concentrated on the same words at the same positions.

## 3. Few contrasts yielded a stable preference

| C vs. unmasked A | Cases |
|:-----------------|------:|
| Identical response text | 35 |
| Different text, tied in both presentation orders | 26 |
| Different text, inconsistent across presentation orders | 7 |
| C preferred in both orders | 14 |
| A preferred in both orders | 10 |
| **Total** | **92** |

Only **17 of 46 articles** had a nonzero net preference after combining their two temperatures. The overall estimate was **+4.3 percentage points** for C, with a prompt-bootstrap interval from **−6.5 to +15.2**. An exploratory article-level sign-flip check gave **p ≈ 0.56**, conditional on this design and the sign-symmetry assumption.

B was even less informative: it changed the text in only **6 of 92** cases and produced just two order-invariant preferences against A, one in each direction.

The direction also varied with temperature: C went 6–8 at 0.7 and 8–2 at 1.0. When C won, it averaged 11.2 fewer tokens than A; when it lost, it averaged 11.0 more. These are descriptive patterns, not causal findings. They are reasons to control the response format and check whether omitting facts is being mistaken for improved accuracy.

The judge mattered even when the outputs didn't change. **24 GPT-2 cases** from the long v1 run had exactly the same source prompt and A/C texts in v2. Among the **16 with different candidate texts**, Astra and Sol classified **8** differently as a win, tie, or order disagreement. Astra gave C one win and one loss across all 24; Sol gave C five wins and three losses. Where both judges picked an order-invariant winner, neither reversed the other. This is evidence of sensitivity to the judge's tie threshold or sampling, not evidence that either judge is correct.

## 4. The placebo matched least where the intervention was strongest

On C's median step, it removed just **0.077%** of the probability mass. Yet **21 steps** removed at least half the distribution and contributed **30.8%** of C's total removed mass. DC realized **92.3%** of its target mass on matched steps targeting less than 10%, but just **46.3%** when the target was at least 50%. The placebo mismatch is concentrated where it most matters. C vs. DC therefore cannot cleanly isolate *which* tokens were removed from *how much* was removed.

## What I'd change before scaling up

1. **Fix the seed design.** Derive a reproducible seed per article and replicate. Share it across the five arms in that block, not across the entire dataset. Add independent replicates for each article.
2. **Measure whether the treatment can act.** Run a control-only pilot on separate articles, choose a generator and summary format that regularly reach the target phrases, and set a minimum exposure criterion before scoring held-out articles. Record both completion opportunities and actual changes in sampled tokens.
3. **Score the facts, including omissions.** Prespecify facts for each article and record whether the response supports, contradicts, or omits each one. Keep the pairwise judge as a secondary check, and use human review on a sample. This distinguishes correcting a claim from simply saying less.
4. **Check the placebo at high-mass steps.** Report matching error by donor dose. If the current nearest-token method still undershoots sharply, test an explicitly labeled partial-removal placebo rather than treating the doses as equal.

For scale, using the observed article-to-article spread in a rough 80%-power calculation at a two-sided 5% threshold, **46 independent articles would detect about a 16-point net effect**, not a 4–5-point effect. With the same spread, a 10-point effect would need roughly **110 articles**, and a 5-point effect roughly **450**. These are planning scenarios, not guarantees: reseeding, better exposure, or better fact scoring can change the variance. I would fix those first rather than simply add several hundred articles to the current setup.

## Reproduction

The [diagnostic data](v2-artifacts/investigation.json) are generated by running `python report/investigate.py` from the repository root. The analysis compares exact prompts and candidate strings across judges, uses whole articles as blocks, and bins placebo steps by the target mass at matched donor positions. Build the PDF with `nix develop path:.#report --command bash report/build.sh investigation`.
