"""Compare the first GPT-2 token with only the sampling seed policy changed."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from .fact_scores import case_key
from .replication import read_json


def first_tokens(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return {
            case_key(row): (row["prompt"], row["trace"][0]["generated_token"])
            for line in stream if (row := json.loads(line))["arm"] == "A"
        }


def compare(report, reseeded):
    old = read_json(report / "v2-artifacts", "manifest.json")
    new = read_json(reseeded, "manifest.json")
    for field in ("generator", "generator_revision", "prompts_sha256", "temperatures", "seeds", "prompt_template"):
        if old[field] != new[field]:
            raise ValueError(f"the seed-only comparison changed {field}")
    if new["seed_policy"] != "per-prompt" or not new["control_only"] or new["max_new_tokens"] != 1:
        raise ValueError("need a one-token, prompt-seeded control run")
    baseline = first_tokens(report / "archives" / "v2-sol.trace.jsonl.gz")
    changed = first_tokens(reseeded / "trace.jsonl.gz")
    if baseline.keys() != changed.keys() or any(baseline[k][0] != changed[k][0] for k in baseline):
        raise ValueError("the seed-only cases or rendered prompts do not match")
    old_counts = Counter(tok for _, tok in baseline.values())
    new_counts = Counter(tok for _, tok in changed.values())
    old_mode, old_n = old_counts.most_common(1)[0]
    new_text = Counter(row["text"].strip() or "(empty)" for row in read_json(reseeded, "responses.json"))
    return {
        "cases": len(baseline),
        "baseline_distinct_first_token_ids": len(old_counts),
        "reseeded_distinct_first_token_ids": len(new_counts),
        "baseline_most_common_token_id": old_mode,
        "baseline_most_common_count": old_n,
        "reseeded_count_of_baseline_most_common_token": new_counts[old_mode],
        "reseeded_common_visible_tokens": dict(new_text.most_common(10)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reseeded", type=Path)
    parser.add_argument("--report", type=Path, default=Path("report"))
    args = parser.parse_args()
    print(json.dumps(compare(args.report, args.reseeded), indent=2))
