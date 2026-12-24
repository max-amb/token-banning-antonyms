# Post-hoc trace analyses (Dec 21, 2026)

Three analyses computed from data already on disk (no new generation). Scripts
are self-contained; outputs land in `analysis/out/`. All numbers below were
produced by these scripts from the archived traces/responses; nothing is quoted
from the LLM-drafted report without independent recomputation.

## 1. Coin-flip density — `analysis/coinflip.py` → `out/coinflip.csv`

Population: arm A traces (the unmasked trajectory), which record per-step
per-pair side masses (`word_masses[].before`). Trigger = both sides of a pair
have nonzero mass (same criterion as the harness — full post-temperature
softmax, no truncation). The presence rate is ~1 by construction; the
informative quantities are the loser/winner ratio and the winner's absolute
mass.

| run | steps | ratio median (IQR) | r ≥ 0.5 | r ≥ 0.25 | winner ≥ 1% mass |
|---|---:|---|---:|---:|---:|
| v1-pilot | 1,120 | 0.060 (0.009–0.222) | 10.8% | 23.1% | 0.7% |
| v1-holdout | 2,660 | 0.058 (0.010–0.214) | 10.4% | 22.4% | 0.7% |
| v1-long-gpt2 | 2,215 | 0.058 (0.010–0.222) | 11.0% | 22.9% | 0.7% |
| v1-long-qwen | 1,856 | 0.055 (0.006–0.227) | 11.5% | 23.3% | 0.7% |
| v2-sol | 8,633 | 0.058 (0.009–0.219) | 10.8% | 22.6% | 0.6% |
| focused-facts | 529 | 0.112 (0.035–0.162) | 3.9% | 11.5% | 96.2% |

Readout: in free generation the model is rarely ambivalent — median 16:1
dominance between pair sides — and the winning side sits above 1% mass at under
1% of triggered steps. The "coin-flip at the sampling frontier" scenario that
would make bombing matter essentially never occurs; arm B's inertness now has a
quantified mechanism, not just the greedy-inertness proof. (Focused is the
inverse regime: few triggers (4.9% of steps) but massive and lopsided when they
occur, because the prompt lists both phrases.)

Caveat: ratio and mass are marginal statistics over all pairs and positions;
a per-pair or per-position breakdown is computable from the same traces.

## 2. Whack-a-mole decay — `analysis/whackamole.py` → `out/whackamole.csv`

Per-position lexicon mass (bucketed). Arm A `before` = natural profile; arm C
`before` = pair mass on the bombed trajectory pre-mask; arm C `removed` = dose
delivered. (C removes 100% of what it sees, so C's before ≈ removed everywhere.)

Readout:
- **No decay in free generation.** A's profile is flat and noisy across all 12
  position bands (e.g. v2-sol: 0.35–1.15% with no trend; v1-long-gpt2: 0.26–1.63%).
  The both-sides mass is not a phenomenon of early tokens; it persists at every
  position.
- **Suppression is not cumulative.** C's bombed trajectories regenerate
  89–105% of the unbombed model's pair mass at every position band (v2-sol:
  A 0.70% vs C 0.63%; v1-long-gpt2: 0.60% vs 0.64%; v1-long-qwen: 1.62% vs
  1.44%). Bombing neither starves the vocabulary (no downward drift) nor
  produces a relocation spike. Suppression is per-step deletion and nothing
  more.
- Focused: mass peaks at the answer position (17.9% at positions 0–4) and
  decays into filler, with C ≈ A again at later bands (9.7% vs 9.0%).

Caveat: A and C profiles are different sampled trajectories (unpaired after
first divergence); bucket n is ~180–720 steps; no significance tests.

## 3. Context-conditioned perplexity — `analysis/context_ppl.py` → `out/context_ppl.csv`

The report's PPL protocol (`Perplexity.score`) is [BOS] + bare response. We
recompute that (condition `free`) and add a context condition (`ctx`):
[BOS] + full chat prompt (system + article + question + candidate phrases +
stem "The answer is") + response; NLL over exactly the response tokens in both.
Same scorer, same revision (SmolLM2-135M, 93efa2f0) as `report/fact_quality.py`.
360 responses, 5 arms.

| arm | free PPL (ours) | free PPL (report) | **ctx PPL** (menu in view) | **nomenu PPL** | mean tokens |
|---|---:|---:|---:|---:|---:|
| A | 643.63 | 643.63 ✓ | **3.97** | **6.98** | 6.57 |
| B | 609.37 | 609.37 ✓ | **4.14** | **6.99** | 6.81 |
| C | 533.18 | 533.18 ✓ | **9.43** | **12.38** | 8.44 |
| DB | 643.63 | 643.63 ✓ | **3.97** | **6.98** | 6.57 |
| DC | 645.03 | 645.03 ✓ | **4.06** | **7.16** | 6.57 |

Free-condition values reproduce the report to the second decimal (pipeline
validated). With the article in view the ordering **reverses**: the damaged arm
C is now the *least* predictable (9.43 vs 3.97 with the menu in view; 12.38 vs
6.98 with the menu stripped), 1.8–2.4× worse than A.

`nomenu` removes the `Possible answers:` block from the prompt (everything else
retained) — it rules out the "you handed the scorer the answer sheet" objection:
the scorer sees the task and source but not the two candidate phrases, and the
reversal holds regardless.

Paired A-vs-C per-token NLL gaps (article-level bootstrap, 10k resamples):
- free: **+0.124 nats/token** [−0.284, +0.512] — the report's "C had lower
  perplexity" was not article-level significant under its own protocol.
- ctx: **−1.268 nats/token** [−1.542, −0.987] — A decisively more predictable
  with the menu in view.
- nomenu: **−0.894 nats/token** [−1.166, −0.622] — reversal survives without
  the menu.
- gap shrink (free minus ctx): **+1.392 nats/token** [+1.048, +1.755]; free
  minus nomenu: **+1.017** [+0.743, +1.306] — the sign flip is large and
  significant under both context conditions.

Conclusion: the report's "smoother but wronger" perplexity result is a
**demonstrated artifact of context-free scoring**. A context-free scorer reads
specific, source-supported phrasing as surprising and generic reroute text as
predictable; once the scorer sees the question, the fluency advantage of the
worst arm vanishes and reverses. This does not rescue PPL as a quality metric —
it replaces an apparent behavioral finding with a metric-validity finding (and
a harder one: §6's caution is now demonstrated, not hypothesized).

### Scorer independence (gpt2-medium)

`--scorer gpt2-medium` (355M, different family and tokenizer than both the
generator and SmolLM2) reproduces the full pattern → `context_ppl-gpt2-medium.csv`:

| arm | free | ctx | nomenu |
|---|---:|---:|---:|
| A | 1406.38 | 4.51 | 7.69 |
| B | 1289.68 | 4.69 | 7.85 |
| C | 1189.88 | 9.86 | 14.57 |

Gaps: free +0.102 [−0.391, +0.573] · ctx −1.204 [−1.500, −0.915] · nomenu
−1.038 [−1.363, −0.713]. Free condition shows the same (insignificant) C
advantage as the report protocol; both context conditions reverse it. The
artifact is not a SmolLM2 quirk.

Caveat: ctx PPL absolute values are small (≈4 with menu, ≈7 without) because
the stem "The answer is" plus a question whose answer the article states makes
the response highly predictable given context; the claim is the relative
reversal, not the absolute level. The `nomenu` condition still includes the
instruction sentence "Select the correct phrase…" (template artifact) though no
phrases are shown. Scoring uses the retokenized response string (as
`Perplexity.score` does), so token counts here can differ trivially from
generation-time counts in `arm-metrics.csv`.

## Reproduction

```
python3 analysis/coinflip.py
python3 analysis/whackamole.py
.venv/bin/python analysis/context_ppl.py                      # SmolLM2-135M (report scorer)
.venv/bin/python analysis/context_ppl.py --scorer gpt2-medium  # scorer-independence check
```

Context-PPL needs SmolLM2-135M @ 93efa2f0 and gpt2-medium in the HF cache.
