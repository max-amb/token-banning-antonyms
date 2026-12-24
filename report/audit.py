"""Check a token bombing trace and derive paired and placebo diagnostics."""

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


def verify_phrases(step, history, phrases, arm, counters):
    expected = []
    for pair_id, pair in phrases.items():
        starts = defaultdict(lambda: [set(), set()])
        for i, side in enumerate(("left_sequences", "right_sequences")):
            for *prefix, terminal in pair[side]:
                if not prefix or (len(history) >= len(prefix) and history[-len(prefix):] == prefix):
                    starts[len(history) - len(prefix)][i].add(terminal)
        for start, (left, right) in sorted(starts.items()):
            expected.append({"pair_id": pair_id, "start_position": start,
                             "left_ids": sorted(left), "right_ids": sorted(right)})
            totals = counters[pair_id][arm]
            totals["completion_opportunities"] += 1
            totals["reference_completions"] += step["reference_token"] in left | right
            totals["emitted_completions"] += step["generated_token"] in left | right
            if arm == "C":
                assert step["generated_token"] not in left | right
    assert expected == step["phrase_matches"]
    decisions = step["phrase_decisions"]
    if arm == "C":
        assert [decision["match"] for decision in decisions] == expected
    elif arm == "B":
        matched = [(d["match"]["pair_id"], d["match"]["start_position"]) for d in decisions]
        assert len(set(matched)) == len(matched)
        assert all(d["match"] in expected for d in decisions)
    else:
        assert not decisions
    masked = set()
    for decision in decisions:
        match = decision["match"]
        if arm == "C":
            assert decision["p_left"] is None and decision["p_right"] is None
            expected_ids = set(match["left_ids"] + match["right_ids"])
        else:
            pl, pr = decision["p_left"], decision["p_right"]
            assert 0 < min(pl, pr) <= max(pl, pr) <= 1
            expected_ids = set(match["right_ids"] if pl >= pr else match["left_ids"])
        assert set(decision["masked_ids"]) == expected_ids
        totals = counters[match["pair_id"]][arm]
        totals["mask_decisions"] += bool(expected_ids)
        totals["reference_evictions"] += step["reference_token"] in expected_ids
        masked.update(expected_ids)
    return masked


def audit(directory, trace=None):
    lexicon = json.loads((directory / "lexicon.json").read_text())
    excluded = {tok for pair in lexicon for side in ("left_ids", "right_ids") for tok in pair[side]}
    for pair in lexicon:
        for side in ("left_sequences", "right_sequences"):
            excluded.update(tok for path in pair.get(side, ()) for tok in path)
    accepted = {pair["id"]: pair for pair in lexicon if pair["accepted"]}
    phrases = {pair_id: pair for pair_id, pair in accepted.items() if "left_sequences" in pair}
    phrase_counts = {pair_id: defaultdict(Counter) for pair_id in phrases}
    phrase_mask_steps, phrase_eviction_steps, phrase_first_divergences = Counter(), Counter(), Counter()
    phrase_mask_steps_with_any_eviction, phrase_mass_samples = Counter(), defaultdict(list)
    phrases_by_origin = defaultdict(lambda: defaultdict(Counter))
    cases = defaultdict(dict)
    manifest = directory / "manifest.json"
    control_only = manifest.is_file() and json.loads(manifest.read_text()).get("control_only")
    with gzip.open(trace or directory / "trace.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            arms = cases[row["prompt_id"], row["temperature"], row["seed"]]
            assert row["arm"] not in arms
            arms[row["arm"]] = row

    same_text_as_control, evictions, donor_only, placebo_only = [Counter() for _ in range(4)]
    trace_steps = 0
    for arms in cases.values():
        assert set(arms) == ({"A"} if control_only else {"A", "B", "C", "DB", "DC"})
        for arm, row in arms.items():
            target = row.get("target_pair")
            active_phrases = {target: phrases[target]} if target else phrases
            row_excluded = ({tok for side in ("left_sequences", "right_sequences")
                             for path in phrases[target][side] for tok in path} if target else excluded)
            steps = row["trace"]
            trace_steps += len(steps)
            assert len(steps) == row["steps"] == row["generated_tokens"] + row["eos"]
            if arm != "A":
                same_text_as_control[arm] += row["text"] == arms["A"]["text"]
            donor = arms[arm[1]]["trace"] if arm.startswith("D") else []
            if donor:
                donor_only[arm] += max(len(donor) - len(steps), 0)
                placebo_only[arm] += max(len(steps) - len(donor), 0)
            history = []
            expected_hits = set()
            same_prefix = True
            control = arms["A"]["trace"]
            for position, step in enumerate(steps):
                assert step["position"] == position
                removed = {item["token_id"] for item in step["removed"]}
                assert len(removed) == len(step["removed"])
                assert step["generated_token"] not in removed
                evicted = step["reference_token"] in removed
                assert evicted == (step["generated_token"] != step["reference_token"])
                evictions[arm] += evicted
                if phrases:
                    phrase_mask = verify_phrases(step, history, active_phrases, arm, phrase_counts)
                    if target:
                        for match in step["phrase_matches"]:
                            for side in ("left", "right"):
                                if step["generated_token"] in match[f"{side}_ids"]:
                                    expected_hits.add((position, match["start_position"], side))
                    masked, phrase_evicted = bool(phrase_mask), step["reference_token"] in phrase_mask
                    source = phrases_by_origin[row.get("origin", "unknown")][arm]
                    source["mask_steps"] += masked
                    source["reference_evictions"] += phrase_evicted
                    phrase_mask_steps[arm] += masked
                    phrase_eviction_steps[arm] += phrase_evicted
                    phrase_mask_steps_with_any_eviction[arm] += masked and evicted
                    if masked:
                        phrase_mass_samples[arm].extend(
                            item["mass"] for item in step["removed"] if item["token_id"] in phrase_mask
                        )
                    if same_prefix and (position >= len(control) or
                                        step["generated_token"] != control[position]["generated_token"]):
                        phrase_first_divergences[arm] += phrase_evicted
                        source["first_divergences"] += phrase_evicted
                        same_prefix = False
                    history.append(step["generated_token"])
                else:
                    phrase_mask = set()
                if arm == "A":
                    assert not removed and not step["triggers"] and step["kl"] == step["js"] == 0
                elif arm in ("B", "C"):
                    expected = phrase_mask
                    for trigger in step["triggers"]:
                        pair = accepted[trigger["pair_id"]]
                        if arm == "C" or trigger["loser_word"] == pair["left"]:
                            expected.update(pair["left_ids"])
                        if arm == "C" or trigger["loser_word"] == pair["right"]:
                            expected.update(pair["right_ids"])
                        assert trigger["p_winner"] >= trigger["p_loser"] > 0
                    assert removed == expected
                else:
                    targets = donor[position]["removed"] if position < len(donor) else []
                    assert step["yoke_source"] == arm[1] and step["yoke_targets"] == targets
                    assert len(removed) <= len(targets) and not removed.intersection(row_excluded)
            if target:
                assert row["target_hits"] == [
                    {"position": pos, "start": start, "side": side}
                    for pos, start, side in sorted(expected_hits)
                ]
    result = {
        "paired_cases": len(cases), "steps_checked": trace_steps,
        "same_text_as_control": same_text_as_control, "reference_evictions": evictions,
        "donor_steps_without_placebo": donor_only, "placebo_steps_without_donor": placebo_only,
    }
    if phrases:
        result.update(phrase_mask_steps=phrase_mask_steps, phrase_eviction_steps=phrase_eviction_steps,
                      phrase_first_divergences=phrase_first_divergences, by_phrase_pair=phrase_counts,
                      phrase_counts_by_origin=phrases_by_origin,
                      phrase_mask_steps_with_any_eviction=phrase_mask_steps_with_any_eviction,
                      phrase_masked_mass={arm: math.fsum(x) for arm, x in phrase_mass_samples.items()})
    return result


def audit_judge(directory):
    arms = ("A", "B", "C", "DB", "DC")
    matrix_keys = list(combinations(arms, 2))
    comparisons = {f"{a}–{b}": Counter() for a, b in matrix_keys}
    judged = json.loads((directory / "judge.json").read_text())
    texts = defaultdict(dict)
    for row in json.loads((directory / "responses.json").read_text()):
        key = row["prompt_id"], row["temperature"], row["seed"]
        assert row["arm"] not in texts[key]
        texts[key][row["arm"]] = row["text"]

    verdict_codes = {"first": 1, "second": -1, "tie": 0}
    totals, ordered, ordered_different, reported_models = Counter(), Counter(), Counter(), Counter()
    cached_verdicts = {}
    net_wins = dict.fromkeys(arms, 0)
    for case in judged["cases"]:
        key = case["prompt_id"], case["temperature"], case["seed"]
        outputs = texts.pop(key)
        per_case = dict.fromkeys(arms, 0)
        for a, b in matrix_keys:
            counts = comparisons[f"{a}–{b}"]
            same = outputs[a] == outputs[b]
            counts["identical_text"] += same
            totals["identical_text"] += same
            for x, y in ((a, b), (b, a)):
                raw = case["raw"][x][y]
                assert cached_verdicts.setdefault(raw["cache_key"], raw) == raw
                reported_models[raw["response_model"]] += 1
                ordered[raw["verdict"]] += 1
                if not same:
                    ordered_different[raw["verdict"]] += 1
                assert verdict_codes[raw["verdict"]] == case["ordered"][x][y]
            ab, ba = case["ordered"][a][b], case["ordered"][b][a]
            if same:
                assert case["raw"][a][b]["cache_key"] == case["raw"][b][a]["cache_key"]
            if ab and ab == -ba:
                assert case["primary"][a][b] == ab and case["primary"][b][a] == ba
                assert case["secondary"][a][b] is None and case["secondary"][b][a] is None
                per_case[a] += ab
                per_case[b] += ba
                counts[f"{a if ab == 1 else b}_wins"] += 1
                totals["consistent_win"] += 1
            else:
                assert case["primary"][a][b] is None and case["primary"][b][a] is None
                reason = "judge_tie" if ab == ba == 0 else "order_disagreement"
                assert case["secondary"][a][b] == reason == case["secondary"][b][a]
                counts[reason] += 1
                totals[reason] += 1
            totals["identical_and_tied_in_both_orders"] += same and ab == ba == 0
        assert per_case == case["net_wins"]
        for arm, wins in per_case.items():
            net_wins[arm] += wins
    assert not texts
    assert net_wins == judged["net_wins"]
    for a, b in matrix_keys:
        counts = comparisons[f"{a}–{b}"]
        assert judged["consistent_wins"][a][b] == counts[f"{a}_wins"]
        assert judged["consistent_wins"][b][a] == counts[f"{b}_wins"]
        expected = {reason: counts[reason] for reason in ("judge_tie", "order_disagreement") if counts[reason]}
        assert judged["secondary"][a][b] == expected == judged["secondary"][b][a]
    assert judged["ranking"] == [
        sorted(arm for arm, wins in net_wins.items() if wins == score)
        for score in sorted(set(net_wins.values()), reverse=True)
    ]
    return {
        "judge_model_requested": judged["judge_model"], "rubric": judged["rubric"],
        "cases": len(judged["cases"]), "distinct_cache_keys": len(cached_verdicts),
        "totals": totals, "ordered_verdicts": ordered, "ordered_different_text_verdicts": ordered_different,
        "ordered_response_models": reported_models, "comparisons": comparisons,
        "net_wins": net_wins, "ranking": judged["ranking"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--judge", action="store_true", help="audit the blinded judge instead of the trace")
    parser.add_argument("--trace", type=Path, help="override the path to the compressed trace")
    args = parser.parse_args()
    if args.judge and args.trace:
        parser.error("--trace is not used with --judge")
    result = audit_judge(args.directory) if args.judge else audit(args.directory, args.trace)
    print(json.dumps(result, indent=2))
