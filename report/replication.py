"""Analyze the original pilot and the disjoint prompt holdout."""

import argparse
import json
import random
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, quantiles

CONTRASTS = (("C", "A"), ("C", "DC"), ("B", "A"), ("B", "DB"))
DESIGN_KEYS = (
    "version", "generator", "generator_revision", "perplexity_model", "perplexity_revision",
    "temperatures", "seeds", "max_new_tokens", "pairs_sha256", "prompt_template",
)
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 20261217


def read_json(directory, filename):
    return json.loads((directory / filename).read_text())


def load_run(directory):
    manifest = read_json(directory, "manifest.json")
    if manifest["judge_status"] != "complete":
        raise ValueError(f"{directory}: judging has not finished")
    judge = read_json(directory, "judge.json")
    design = {key: manifest[key] for key in DESIGN_KEYS}
    design.update({key: judge[key] for key in ("rubric", "judge_model")})
    expected = set(product(design["temperatures"], design["seeds"]))
    by_prompt = defaultdict(dict)
    for case in judge["cases"]:
        rows = by_prompt[case["prompt_id"]]
        setting = case["temperature"], case["seed"]
        if setting in rows:
            raise ValueError(f"{directory}: duplicate judged prompt setting")
        rows[setting] = case
    if not by_prompt or any(set(rows) != expected for rows in by_prompt.values()):
        raise ValueError(f"{directory}: the judged design is incomplete")

    sources = defaultdict(set)
    for row in read_json(directory, "responses.json"):
        sources[row["prompt_id"]].add(row["source"])
    if sources.keys() != by_prompt.keys() or any(len(values) != 1 for values in sources.values()):
        raise ValueError(f"{directory}: expected one source for each judged prompt")
    texts = {next(iter(values)) for values in sources.values()}
    if len(texts) != len(by_prompt):
        raise ValueError(f"{directory}: source texts must be unique")
    return design, by_prompt, texts, read_json(directory, "summary.json")["overall"]


def bootstrap_interval(prompt_scores):
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(prompt_scores)
    samples = [sum(rng.choices(prompt_scores, k=n)) / n for _ in range(BOOTSTRAP_DRAWS)]
    cuts = quantiles(samples, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def summarize_cohort(by_prompt):
    cases = [case for rows in by_prompt.values() for case in rows.values()]
    net = Counter()
    for case in cases:
        net.update(case["net_wins"])
    ranking = [
        sorted(arm for arm, wins in net.items() if wins == score)
        for score in sorted(set(net.values()), reverse=True)
    ]
    comparisons = {}
    for a, b in CONTRASTS:
        counts = Counter(dict.fromkeys(("wins", "losses", "judge_tie", "order_disagreement"), 0))
        prompt_scores = []
        for rows in by_prompt.values():
            outcomes = []
            for case in rows.values():
                verdict = case["primary"][a][b]
                if verdict is None:
                    counts[case["secondary"][a][b]] += 1
                else:
                    counts["wins" if verdict == 1 else "losses"] += 1
                outcomes.append(verdict or 0)
            prompt_scores.append(mean(outcomes))
        comparisons[f"{a} vs {b}"] = {
            **counts, "mean_net_preference": mean(prompt_scores),
            "prompt_bootstrap_95pct": bootstrap_interval(prompt_scores),
            "prompts_net_win": sum(x > 0 for x in prompt_scores),
            "prompts_net_loss": sum(x < 0 for x in prompt_scores),
        }
    return {"prompts": len(by_prompt), "cases": len(cases), "net_wins": dict(net),
            "ranking": ranking, "comparisons": comparisons}


def dose_metrics(metrics):
    return {
        arm: {
            "rollouts": row["rollouts"], "mean_removed_mass": row["mean_removed_mass"],
            "reference_evictions": row["reference_evictions"], "ppl": row["ppl"],
            "realized_share_of_yoked_mass": (
                row["total_yoked_mass"] / row["total_yoke_target_mass"]
                if row["total_yoke_target_mass"] else None
            ),
        }
        for arm, row in metrics.items()
    }


def compare_runs(pilot, holdout):
    pilot_design, pilot_rows, pilot_texts, pilot_metrics = load_run(pilot)
    holdout_design, holdout_rows, holdout_texts, holdout_metrics = load_run(holdout)
    if pilot_design != holdout_design:
        raise ValueError("the pilot and holdout designs must match")
    if pilot_rows.keys() & holdout_rows.keys() or pilot_texts & holdout_texts:
        raise ValueError("the pilot and holdout cannot share prompts or source texts")
    return {
        "design": pilot_design, "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        "pilot": {**summarize_cohort(pilot_rows), "dose_metrics": dose_metrics(pilot_metrics)},
        "holdout": {**summarize_cohort(holdout_rows), "dose_metrics": dose_metrics(holdout_metrics)},
        "combined": summarize_cohort({**pilot_rows, **holdout_rows}),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("holdout", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_runs(args.pilot, args.holdout), indent=2))
