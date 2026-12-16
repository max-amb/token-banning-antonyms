"""Shuffled-pair control (design doc §4): same token inventory, no intended
semantics -> trigger rate must DROP vs the real pair list on streams built to
co-occur real pairs."""

import json
import random

from tb.pairs import load_pairs, shuffle_pairs
from tb.processor import detect_triggers, softmax


def _write_pairs(tmp_path, pairs):
    doc = {"meta": {"tokenizer": "synthetic"},
           "pairs": [{"pair_id": f"{a}/{b}", "class": "synthetic",
                      "a": {"word": str(a), "id": a, "surface": "", "alt_ids": []},
                      "b": {"word": str(b), "id": b, "surface": "", "alt_ids": []}}
                     for a, b in pairs],
           "dropped": []}
    p = tmp_path / "pairs.json"
    p.write_text(json.dumps(doc))
    return p


def test_shuffled_pairs_trigger_less(tmp_path):
    rng = random.Random(10)
    real = _write_pairs(tmp_path, [(2, 8), (10, 20)])
    shuffled = tmp_path / "pairs.shuffled.json"
    shuffle_pairs(real, shuffled, seed=0)
    real_ps, shuf_ps = load_pairs(real), load_pairs(shuffled)
    classes = {pid: "synthetic" for pid in real_ps.ids_by_pair}
    sclasses = {pid: "synthetic" for pid in shuf_ps.ids_by_pair}
    # shuffle_pairs retries until no shuffled key collides with a real key,
    # so the shuffled list must differ from the real one
    assert set(shuf_ps.ids_by_pair.values()) != set(real_ps.ids_by_pair.values())

    real_hits = shuf_hits = 0
    for _ in range(300):
        raw = [rng.gauss(0, 1) for _ in range(50)]
        raw[2], raw[8] = 4.0, 3.2          # boost the REAL pair into top-k together
        probs = softmax(raw, 1.0)
        real_hits += bool(detect_triggers(probs, 15, real_ps.ids_by_pair, classes))
        shuf_hits += bool(detect_triggers(probs, 15, shuf_ps.ids_by_pair, sclasses))
    assert real_hits > shuf_hits, (
        "shuffled pairs trigger as often as real pairs on pair-boosted streams")


def test_shuffle_preserves_inventory(tmp_path):
    pairs = [(2, 8), (10, 20), (30, 44)]
    real = _write_pairs(tmp_path, pairs)
    shuffled = tmp_path / "shuffled.json"
    shuffle_pairs(real, shuffled, seed=1)
    a = load_pairs(real)
    b = load_pairs(shuffled)
    assert sorted(a.exclusion) == sorted(b.exclusion), "token inventory changed"
    assert len(b.ids_by_pair) == len(pairs)
