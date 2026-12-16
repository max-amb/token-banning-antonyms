# token-bombing

Contradiction-lexicon decoding intervention. Maintain a polarity-pair token list
(true/false, like/dislike, yes/no …); when ≥2 members of a pair co-occur in the
top-k of the final softmax, suppress per arm and renormalize:

- **Arm A** `none` — baseline
- **Arm B** `bomb_loser` — forced commitment (provably inert under greedy decoding)
- **Arm C** `nuke_both` — forced evasion (live even under greedy)

Pure measurement instrument, not a quality method. Three outcomes all informative.

**Design doc:** `~/Documents/Default Project/Research/token_bombing.md`
(motivation, literature with links, pre-registered predictions, build plan §10).

## Quickstart

```bash
nix develop                                  # PYTHONPATH + HF cache set
python -c "import nltk; nltk.download('wordnet')"

# Phase 1: build lexicon (resolves to single GPT-2 token IDs; drops the rest)
python -m tb.pairs --tokenizer gpt2 --out data/pairs/gpt2.json

# sanity tests (pure-python ones run without torch)
pytest tests/ -k "not integration"

# baseline + arm runs (Phase 2+)
python -m tb.runner --arm none      --temperature 1.0 --prompt-idx 0
python -m tb.runner --arm bomb_loser --temperature 1.0 --prompt-idx 0
python -m tb.runner --arm nuke_both --temperature 1.0 --prompt-idx 0 --greedy

# judge two runs (OpenAI API; pairwise, position-swapped, blinded — §12a)
export OPENAI_API_KEY=sk-...
python -m tb.judge --run-a runs/none-...jsonl --run-b runs/bomb_loser-...jsonl --n 50
python -m tb.judge --run-a ... --run-b ... --dry   # cost preview, no calls
```

## Layout

```
src/tb/pairs.py       lexicon build, single-token resolution, shuffle variant
src/tb/processor.py   trigger detection + arms + renorm modes (pure python)
src/tb/loop.py        sampling loop, single-u counterfactual, JSONL logging
src/tb/runner.py      config grid, teacher-forced gold runs, CLI
src/tb/metrics.py     trigger rate, coin-flip density, live/shadow, hedge rate
src/tb/prompts.py     free-gen prompts, verdict golds, hedge lexicon
tests/                invariants incl. test_b_greedy_inert (scoping proof as CI)
data/pairs/           generated lexicons + seed pair list
runs/                 JSONL step logs (gitignored artifacts)
analysis/             notebooks/figures
```

## Status / phases (from design doc §10)

- [ ] Phase 0 — env + smoke test (generate with logging, no intervention)
- [ ] Phase 1 — lexicon + trigger-rate only; hand-audit negation/polysemy
- [ ] Phase 2 — arms B/C + renorm modes + placebo/shuffle controls
- [ ] Phase 3 — temperature sweep + live/shadow + gold-mismatch
- [ ] Phase 4 — analysis + write-up

**Everything here is unverified until first run.** Write design updates back into
the design doc, not this README.
