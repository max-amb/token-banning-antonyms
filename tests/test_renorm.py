"""Renormalization invariants (design doc §4: renorm mode is a condition,
(G)I-DLE localization prediction)."""

import random

from tb.processor import MODES, apply, detect_triggers, softmax


def _setup(rng):
    raw = [rng.gauss(0, 1) for _ in range(80)]
    raw[5], raw[9] = 4.0, 3.0
    probs = softmax(raw, 1.0)
    trigs = detect_triggers(probs, 20, {"x/y": (5, 9)}, {"x/y": "t"})
    assert len(trigs) == 1
    return raw, probs, trigs


def test_prob_renorm_mass_and_zeroing():
    rng = random.Random(4)
    raw, probs, trigs = _setup(rng)
    new, info = apply(probs, raw, trigs, "nuke_both", "prob_renorm", 1.0, set(), rng)
    assert abs(sum(new) - 1.0) < 1e-9
    assert all(new[i] == 0.0 for i in info["masked"])
    assert abs(info["deleted_mass"] - (probs[5] + probs[9])) < 1e-12


def test_logit_mask_mass():
    rng = random.Random(5)
    raw, probs, trigs = _setup(rng)
    new, _ = apply(probs, raw, trigs, "nuke_both", "logit_mask", 1.0, set(), rng)
    assert abs(sum(new) - 1.0) < 1e-9


def test_modes_identical_without_triggers():
    rng = random.Random(6)
    raw, probs, _ = _setup(rng)
    for arm in ("bomb_loser", "nuke_both"):
        outs = [apply(probs, raw, [], arm, mode, 1.0, set(), rng)[0]
                for mode in MODES]
        assert outs[0] == probs and outs[1] == probs


def test_modes_differ_when_trigger_fires_at_temp_gt1():
    """Pre-registered §6 prediction lives here in miniature: temperature
    amplification after logit masking should diverge from prob-space renorm."""
    rng = random.Random(7)
    raw, probs, trigs = _setup(rng)
    a, _ = apply(probs, raw, trigs, "nuke_both", "prob_renorm", 2.0, set(), rng)
    b, _ = apply(probs, raw, trigs, "nuke_both", "logit_mask", 2.0, set(), rng)
    assert max(abs(x - y) for x, y in zip(a, b)) > 1e-9
