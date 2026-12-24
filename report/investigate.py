"""Investigate the saved v2 null/uncertain results without new model calls."""

import argparse
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist, mean, median, stdev


def load(path):
    return json.loads(path.read_text())


def case_key(row):
    return row["prompt_id"], row["temperature"], row["seed"]


def verdict(case, first="C", second="A"):
    decision = case["primary"][first][second]
    if decision is None:
        return case["secondary"][first][second]
    return "win" if decision > 0 else "loss"


def text_cases(rows):
    out = defaultdict(dict)
    for row in rows:
        out[case_key(row)][row["arm"]] = row["prompt"], row["text"]
    return out


def opening_stats(rows):
    by_seed = defaultdict(Counter)
    phrases = defaultdict(Counter)
    for row in rows:
        if row["arm"] != "A":
            continue
        words = re.findall(r"\b\w+\b", row["text"].casefold())
        by_seed[row["seed"]][words[0] if words else "(empty)"] += 1
        phrases[row["seed"]][" ".join(words[:4])] += 1
    return {seed: {"responses": counts.total(), "first_word": counts,
                   "most_common_first_four_words": dict(phrases[seed].most_common(5))}
            for seed, counts in by_seed.items()}


def judge_overlap(current, archived, current_rows, archived_rows):
    current_texts, archived_texts = text_cases(current_rows), text_cases(archived_rows)
    old_judge = {case_key(c): c for c in archived["cases"]}
    counts, newer, older = Counter(), Counter(), Counter()
    width = 0
    for new in current["cases"]:
        key = case_key(new)
        if key not in old_judge or any(current_texts[key][arm] != archived_texts[key][arm] for arm in ("C", "A")):
            continue
        old, now = verdict(old_judge[key]), verdict(new)
        older[old] += 1
        newer[now] += 1
        if current_texts[key]["A"] != current_texts[key]["C"]:
            width += 1
            counts[f"{old} → {now}"] += 1
    return {
        "matched_cases": older.total(), "different_candidate_cases": width,
        "changed_outcomes_on_different_candidates": sum(
            n for name, n in counts.items() if len(set(name.split(" → "))) > 1
        ),
        "old_verdicts": older, "new_verdicts": newer, "transitions_on_different_candidates": counts,
    }


def sign_flip_p(values):
    """Exact two-sided sign flip on integer article-level net-win totals."""
    values = tuple(values)
    distribution = Counter({0: 1})
    for value in filter(None, values):
        updated = Counter()
        for total, count in distribution.items():
            updated[total + value] += count
            updated[total - value] += count
        distribution = updated
    cutoff = abs(sum(values))
    return sum(count for total, count in distribution.items() if abs(total) >= cutoff) / distribution.total()


def paired_summary(cases, texts):
    by_prompt, by_temperature = defaultdict(list), defaultdict(Counter)
    counts = Counter({"identical_text": 0})
    for case in cases:
        key = case_key(case)
        outcome = verdict(case)
        by_temperature[case["temperature"]][outcome] += 1
        by_prompt[case["prompt_id"]].append(case["primary"]["C"]["A"] or 0)
        if texts[key]["A"] == texts[key]["C"]:
            counts["identical_text"] += 1
        else:
            counts[outcome if outcome != "judge_tie" else "different_text_judge_tie"] += 1
    clusters = [mean(x) for x in by_prompt.values()]
    spread = stdev(clusters)
    z = NormalDist().inv_cdf(.975) + NormalDist().inv_cdf(.8)
    return {
        "outcomes": counts, "by_temperature": by_temperature,
        "article_clusters": len(clusters), "nonzero_article_clusters": sum(x != 0 for x in clusters),
        "article_score_sd": spread,
        "conditional_article_sign_flip_p": sign_flip_p([sum(x) for x in by_prompt.values()]),
        "planning_min_effect_at_current_n": z * spread / math.sqrt(len(clusters)),
        "planning_articles_for_80pct_power": {
            "5pp": math.ceil((z * spread / .05) ** 2), "10pp": math.ceil((z * spread / .10) ** 2),
        },
    }


def trace_diagnostics(path, cases):
    control, tiers = {}, defaultdict(Counter)
    divergence = Counter()
    dose_samples, phrase_doses = [], []
    length_drift = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            arm, key, steps = row["arm"], case_key(row), row["trace"]
            if arm == "A":
                control[key] = (tuple(s["generated_token"] for s in steps), row["generated_tokens"])
            elif arm == "C":
                tokens, length = control[key]
                outcome = verdict(cases[key])
                length_drift[outcome].append(row["generated_tokens"] - length)
                first_difference = True
                for step in steps:
                    dose_samples.append(math.fsum(item["mass"] for item in step["removed"]))
                    masked = {tok for d in step["phrase_decisions"] for tok in d["masked_ids"]}
                    if masked:
                        phrase_doses.append(math.fsum(item["mass"] for item in step["removed"]
                                                      if item["token_id"] in masked))
                    pos = step["position"]
                    if first_difference and pos < len(tokens) and step["generated_token"] != tokens[pos]:
                        assert step["reference_token"] == tokens[pos]
                        item, = (r for r in step["removed"] if r["token_id"] == tokens[pos])
                        divergence[item["word"], pos + 1] += 1
                        first_difference = False
            elif arm == "DC":
                for step in steps:
                    target = math.fsum(item["mass"] for item in step["yoke_targets"])
                    if target:
                        tier = tiers["50% or more" if target >= .5 else "10% to <50%" if target >= .1 else "<10%"]
                        tier["steps"] += 1
                        tier["target"] += target
                        tier["realized"] += math.fsum(item["mass"] for item in step["removed"])
    return {
        "c_steps": len(dose_samples), "c_median_removed_mass": median(dose_samples),
        "c_max_removed_mass": max(dose_samples),
        "c_steps_removing_half_or_more": sum(x >= .5 for x in dose_samples),
        "c_share_of_mass_from_half_or_more_steps": (
            math.fsum(x for x in dose_samples if x >= .5) / math.fsum(dose_samples)
        ),
        "c_median_phrase_mask_mass": median(phrase_doses), "c_max_phrase_mask_mass": max(phrase_doses),
        "first_divergence_word": Counter(word for (word, _), n in divergence.items() for _ in range(n)),
        "first_divergence_word_position": [
            {"word": word, "position": pos, "count": n} for (word, pos), n in divergence.most_common(10)
        ],
        "dc_placebo_mass_by_donor_target_size": {
            tier: {**row, "realized_share": row["realized"] / row["target"]} for tier, row in tiers.items()
        },
        "c_length_drift_by_verdict": {tag: {"cases": len(x), "mean_drift": mean(x)} for tag, x in length_drift.items()},
    }


def diagnose(report):
    v2 = report / "v2-artifacts"
    long = report / "long-artifacts" / "gpt2"
    judge = load(v2 / "judge.json")
    rows = load(v2 / "responses.json")
    phrase_words = [pair[side] for pair in load(v2 / "lexicon.json") if "left_sequences" in pair
                    for side in ("left", "right")]
    control = [r["text"].casefold() for r in rows if r["arm"] == "A"]
    return {
        "v2_paired_c_vs_a": paired_summary(judge["cases"], text_cases(rows)),
        "trace": trace_diagnostics(report / "archives" / "v2-sol.trace.jsonl.gz",
                                   {case_key(c): c for c in judge["cases"]}),
        "v2_control_surface_phrase_counts": {
            phrase: sum(re.search(r"\b" + re.escape(phrase) + r"\b", text) is not None for text in control)
            for phrase in phrase_words
        },
        "v2_control_openings": opening_stats(rows),
        "historical_v1_control_openings": opening_stats([
            *load(report / "artifacts" / "responses.json"), *load(report / "holdout-artifacts" / "responses.json"),
        ]),
        "same_text_astra_sol_comparison": judge_overlap(
            judge, load(long / "judge.json"), rows, load(long / "responses.json"),
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("report"))
    print(json.dumps(diagnose(parser.parse_args().report), indent=2))
