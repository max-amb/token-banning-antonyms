"""Judge parsing/consistency invariants — pure python, no API, no openai pkg.

Verifies the bias-mitigation machinery from design doc §12/§12a: anchored
verdict parsing, swap normalization, consistency classification, cache keys.
"""

from tb.judge import (cache_key, consistency, normalize_swapped, parse_verdict)


def test_parse_verdict_anchored_line():
    assert parse_verdict("Text A is more fluent. Answer: A") == "A"
    assert parse_verdict("B reads better overall. Answer: B") == "B"
    assert parse_verdict("Both are fine. Answer: TIE") == "TIE"
    assert parse_verdict("Answer: **A**") == "A"
    assert parse_verdict("answer: b") == "B"


def test_parse_verdict_ignores_mentions_without_anchor():
    # judge muses about both texts but forgets the anchor line -> unparseable
    assert parse_verdict("A is fluent, but B is more coherent.") is None


def test_parse_verdict_garbage_is_none():
    assert parse_verdict("") is None
    assert parse_verdict("Answer: The first one") is None


def test_swap_normalization():
    # second call shows B as "A"; a raw "A" verdict means text_b wins
    assert normalize_swapped("A") == "B"
    assert normalize_swapped("B") == "A"
    assert normalize_swapped("TIE") == "TIE"
    assert normalize_swapped(None) is None


def test_consistency_classification():
    assert consistency("A", "A") == "A"
    assert consistency("B", "B") == "B"
    assert consistency("TIE", "TIE") == "tie"
    assert consistency("A", "B") == "inconsistent"
    assert consistency("TIE", "A") == "inconsistent"
    assert consistency(None, "A") == "parse_error"


def test_cache_key_stable_and_order_sensitive():
    k1 = cache_key("p", "textA", "textB", "m")
    assert cache_key("p", "textA", "textB", "m") == k1      # stable
    assert cache_key("p", "textB", "textA", "m") != k1      # order matters
    assert cache_key("p2", "textA", "textB", "m") != k1     # prompt matters
    assert cache_key("p", "textA", "textB", "other") != k1  # model matters
