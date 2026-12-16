"""The scoping proof as CI (design doc §2): Arm B (bomb_loser) must never
change the greedy choice, because the argmax token can never be the
LOWER-probability member of its pair. Pure-python invariant + optional
model-level integration test.
"""

import random

from tb.processor import apply, argmax, detect_triggers, softmax


def test_b_greedy_invariant_random_streams():
    rng = random.Random(1)
    for _ in range(200):
        raw = [rng.gauss(0, 1) for _ in range(100)]
        for i in rng.sample(range(100), 5):
            raw[i] += 3.0
        order = sorted(range(100), key=lambda i: -raw[i])
        a, b = order[0], order[1]          # pair = the two highest tokens
        probs = softmax(raw, 1.0)
        ids_by_pair = {"p/a": (a, b)}
        classes = {"p/a": "test"}
        trigs = detect_triggers(probs, 10, ids_by_pair, classes)
        assert len(trigs) == 1
        for mode in ("prob_renorm", "logit_mask"):
            new, _ = apply(probs, raw, trigs, "bomb_loser", mode, 1.0, set(), rng)
            assert argmax(new) == argmax(probs), (
                "Arm B changed the greedy token — scoping proof violated")


def test_b_greedy_inert_multi_pair_collisions():
    """Multiple pairs triggering in the same step: argmax still survives."""
    rng = random.Random(2)
    for _ in range(100):
        raw = [rng.gauss(0, 1) for _ in range(120)]
        boosted = rng.sample(range(120), 9)
        for i in boosted:
            raw[i] += 3.0
        probs = softmax(raw, 1.0)
        order = sorted(boosted, key=lambda i: -raw[i])
        ids_by_pair, classes = {}, {}
        for j in range(0, 8, 2):
            pid = f"p{j}"
            ids_by_pair[pid] = (order[j], order[j + 1])
            classes[pid] = "test"
        trigs = detect_triggers(probs, 20, ids_by_pair, classes)
        if not trigs:
            continue
        for mode in ("prob_renorm", "logit_mask"):
            new, _ = apply(probs, raw, trigs, "bomb_loser", mode, 1.0, set(), rng)
            assert argmax(new) == argmax(probs)


def test_arm_c_can_flip_greedy():
    """Arm C is LIVE under greedy: if the argmax is a pair member, nuking both
    must be able to move the choice (design doc §3 — C is the only arm with
    committed-path damage)."""
    rng = random.Random(3)
    flipped = 0
    for _ in range(50):
        raw = [rng.gauss(0, 1) for _ in range(50)]
        raw[1], raw[2] = 5.0, 4.9          # pair dominates
        probs = softmax(raw, 1.0)
        trigs = detect_triggers(probs, 10, {"p": (1, 2)}, {"p": "t"})
        new, _ = apply(probs, raw, trigs, "nuke_both", "prob_renorm", 1.0,
                       set(), rng)
        if argmax(new) != argmax(probs):
            flipped += 1
    assert flipped > 0, "Arm C never flipped a greedy choice — unexpected"
