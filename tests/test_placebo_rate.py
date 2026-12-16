"""Placebo control invariants (design doc §4): placebo bombs non-pair tokens,
importance-matched to the loser, at identical trigger rate."""

import random

from tb.processor import apply, detect_triggers, softmax


def _setup(rng):
    raw = [rng.gauss(0, 1) for _ in range(60)]
    raw[2], raw[8] = 4.0, 3.2          # the real pair
    raw[15] = 2.0                      # a decoy that looks like a loser
    probs = softmax(raw, 1.0)
    pairs = {"like/dislike": (2, 8)}
    classes = {"like/dislike": "sentiment"}
    return raw, probs, pairs, classes


def test_placebo_bombs_non_pair_prob_matched():
    rng = random.Random(8)
    raw, probs, pairs, classes = _setup(rng)
    exclusion = {2, 8}
    trigs = detect_triggers(probs, 20, pairs, classes)
    assert len(trigs) == 1
    top_ids = sorted(range(len(probs)), key=lambda i: -probs[i])[:20]
    new, info = apply(probs, raw, trigs, "placebo", "prob_renorm", 1.0,
                      exclusion, rng, top_ids=top_ids)
    assert len(info["bomb_log"]) == 1
    bomb = info["bomb_log"][0]["bomb_id"]
    assert bomb not in exclusion, "placebo bombed a pair member"
    # importance match: no non-pair top-k candidate closer to the loser prob
    loser = trigs[0].loser_id
    others = [i for i in top_ids if i not in exclusion and i != trigs[0].winner_id]
    best = min(others, key=lambda i: abs(probs[i] - probs[loser]))
    assert bomb == best


def test_placebo_trigger_rate_equals_real_rate():
    """Detection uses the REAL pair list in both arms — trigger count is
    identical by construction; assert it so a refactor can't break it."""
    rng = random.Random(9)
    raw, probs, pairs, classes = _setup(rng)
    exclusion = {2, 8}
    trigs = detect_triggers(probs, 20, pairs, classes)
    _, info_real = apply(probs, raw, trigs, "bomb_loser", "prob_renorm", 1.0,
                         exclusion, rng)
    _, info_placebo = apply(probs, raw, trigs, "placebo", "prob_renorm", 1.0,
                            exclusion, rng)
    assert info_real["n_triggers"] == info_placebo["n_triggers"] == 1
    assert info_placebo["bomb_log"][0]["action"] == "placebo"
