"""Compare the longer GPT-2 and Qwen runs and match the archived 28-token cases."""

import argparse
import gzip
import json
import re
from itertools import product
from pathlib import Path
from statistics import mean

from .replication import bootstrap_interval, load_run, read_json, summarize_cohort

WORDS = re.compile(r"\b\w+(?:['’]\w+)*\b")


def response_map(directory, keys):
    rows = {}
    for row in read_json(directory, "responses.json"):
        key = row["prompt_id"], row["temperature"], row["seed"], row["arm"]
        if key[:3] in keys:
            if key in rows:
                raise ValueError(f"{directory}: duplicate arm response")
            rows[key] = row
    expected = {(*case, arm) for case, arm in product(keys, ("A", "B", "C", "DB", "DC"))}
    if rows.keys() != expected:
        raise ValueError(f"{directory}: incomplete response set for matched cases")
    return rows


def response_metrics(rows, cap):
    def metrics(selected):
        return {
            "rollouts": len(selected),
            "mean_tokens": mean(row["generated_tokens"] for row in selected),
            "mean_words": mean(len(WORDS.findall(row["text"])) for row in selected),
            "at_cap": sum(row["generated_tokens"] == cap for row in selected),
            "eos": sum(row["eos"] for row in selected),
            "empty_text": sum(not row["text"].strip() for row in selected),
        }

    return {
        "overall": metrics(list(rows.values())),
        "by_arm": {
            arm: metrics([row for row in rows.values() if row["arm"] == arm])
            for arm in ("A", "B", "C", "DB", "DC")
        },
    }


def vocabulary(directory):
    lexicon = read_json(directory, "lexicon.json")
    accepted = [pair for pair in lexicon if pair["accepted"]]
    ids = {tok for pair in accepted for side in ("left_ids", "right_ids") for tok in pair[side]}
    return {
        "pairs_accepted": [p["id"] for p in accepted], "token_ids": len(ids),
        "pairs_rejected": [p["id"] for p in lexicon if not p["accepted"]],
    }


def traces(directory, keys):
    tokens = {}
    with gzip.open(directory / "trace.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["prompt_id"], row["temperature"], row["seed"], row["arm"]
            if key in keys:
                assert key not in tokens
                tokens[key] = tuple(step["generated_token"] for step in row["trace"])
    assert tokens.keys() == keys
    return tokens


def compare_caps(short, long):
    contrasts = {}
    for a, b in (("C", "A"), ("C", "DC")):
        changes = [
            mean(
                (case["primary"][a][b] or 0) - (short[prompt][setting]["primary"][a][b] or 0)
                for setting, case in rows.items()
            )
            for prompt, rows in long.items()
        ]
        contrasts[f"{a} vs {b}"] = {
            "change_in_net_preference": mean(changes),
            "prompt_bootstrap_95pct": bootstrap_interval(changes),
        }
    return contrasts


def compare(archive, gpt2, qwen, check_prefixes=False):
    short_design, short_cases, _, _ = load_run(archive)
    gpt_design, gpt_cases, gpt_texts, gpt_metrics = load_run(gpt2)
    qwen_design, qwen_cases, qwen_texts, qwen_metrics = load_run(qwen)
    model_fields = {"generator", "generator_revision"}
    if gpt_design["generator"] == qwen_design["generator"]:
        raise ValueError("the long runs must use different generators")
    if any(v != qwen_design[k] for k, v in gpt_design.items() if k not in model_fields):
        raise ValueError("long-run settings differ")
    if gpt_design["generator"] != short_design["generator"] or any(
        gpt_design[k] != short_design[k]
        for k in ("generator_revision", "prompt_template", "pairs_sha256", "judge_model", "rubric")
    ):
        raise ValueError("the long GPT-2 run does not match the archived generator and rubric")
    cap, short_cap = gpt_design["max_new_tokens"], short_design["max_new_tokens"]
    if cap <= short_cap:
        raise ValueError("the new token cap must be higher")
    if gpt_cases.keys() != qwen_cases.keys() or gpt_texts != qwen_texts:
        raise ValueError("the long runs must use the same prompts")
    keys = {(prompt, *setting) for prompt, rows in gpt_cases.items() for setting in rows}
    archived = response_map(archive, keys)
    new_gpt = response_map(gpt2, keys)
    new_qwen = response_map(qwen, keys)
    if any(archived[key]["prompt"] != new_gpt[key]["prompt"]
           or new_gpt[key]["prompt"] != new_qwen[key]["prompt"] for key in archived):
        raise ValueError("model input differs between matched cases")
    matched_short = {prompt: {setting: short_cases[prompt][setting] for setting in rows}
                     for prompt, rows in gpt_cases.items()}
    result = {
        "gpt2_archived": {
            "design": short_design | {key: gpt_design[key] for key in ("temperatures", "seeds")},
            "lengths": response_metrics(archived, short_cap),
            "judge": summarize_cohort(matched_short),
        },
        "gpt2_cap_change": compare_caps(matched_short, gpt_cases),
    }
    for label, directory, design, response, cases, metrics in (
        ("gpt2_long", gpt2, gpt_design, new_gpt, gpt_cases, gpt_metrics),
        ("qwen_long", qwen, qwen_design, new_qwen, qwen_cases, qwen_metrics),
    ):
        result[label] = {
            "design": design, "lexicon": vocabulary(directory),
            "lengths": response_metrics(response, cap), "judge": summarize_cohort(cases),
            "decoding": {
                arm: {key: data[key] for key in ("mean_removed_mass", "reference_evictions", "ppl")}
                | {"realized_share_of_yoked_mass": (
                    data["total_yoked_mass"] / data["total_yoke_target_mass"]
                    if data["total_yoke_target_mass"] else None
                )}
                for arm, data in metrics.items()
            },
        }
    if check_prefixes:
        old, new = traces(archive, archived.keys()), traces(gpt2, archived.keys())
        identical = sum(old[k] == new[k][:len(old[k])] for k in old)
        result["gpt2_archived_prefix_matches"] = {"matching": identical, "rollouts": len(old)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "gpt2", "qwen"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--check-prefixes", action="store_true", help="compare token IDs from the full traces")
    args = parser.parse_args()
    print(json.dumps(compare(args.archive, args.gpt2, args.qwen, args.check_prefixes), indent=2))
