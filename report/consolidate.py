"""Index all archived runs and export consolidated, machine-readable tables."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

ARMS = ("A", "B", "C", "DB", "DC")
ILLUSTRATIVE_CASES = (
    ("fact-seed-names", 79),
    ("fact-hall-vent", 43),
    ("fact-sample-sort", 17),
    ("fact-mill-platform", 43),
)
# Paths are relative to the repository and refer to the immutable report copies,
# not the scratch runs directory or inference caches.
RUNS = (
    ("v1-smoke", "diagnostic", "archives/v1-smoke", "archives/v1-smoke.trace.jsonl.gz", "prompts"),
    ("v1-pilot", "experiment", "artifacts", "archives/v1-pilot.trace.jsonl.gz", "prompts"),
    ("v1-holdout", "experiment", "holdout-artifacts", "archives/v1-holdout.trace.jsonl.gz", "prompts-holdout"),
    ("v1-long-gpt2", "experiment", "long-artifacts/gpt2", "archives/v1-long-gpt2.trace.jsonl.gz", "prompts-long"),
    ("v1-long-qwen", "experiment", "long-artifacts/qwen", "archives/v1-long-qwen.trace.jsonl.gz", "prompts-long"),
    ("v2-sol", "experiment", "v2-artifacts", "archives/v2-sol.trace.jsonl.gz", "prompts-v2"),
    ("fact-calibration-quoted", "diagnostic", "fact-artifacts/calibration",
     "fact-artifacts/calibration/trace.jsonl.gz", "facts-dev"),
    ("fact-calibration-plain", "diagnostic", "fact-artifacts/calibration-plain",
     "fact-artifacts/calibration-plain/trace.jsonl.gz", "facts-dev"),
    ("seed-check", "diagnostic", "fact-artifacts/seed-check", "fact-artifacts/seed-check/trace.jsonl.gz", "prompts-v2"),
    ("focused-facts", "experiment", "fact-artifacts/heldout",
     "fact-artifacts/heldout/trace.jsonl.gz", "facts-holdout"),
    ("focused-quality", "rescore", "fact-artifacts/quality", None, "facts-holdout"),
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return row["prompt_id"], row["temperature"], row["seed"], row["arm"]


def verify_trace(path, rows):
    by_key = {key(row): row for row in rows}
    if len(by_key) != len(rows):
        raise ValueError(f"{path}: duplicate response keys")
    steps = 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            trace = row.pop("trace")
            if by_key.pop(key(row), None) != row or len(trace) != row["steps"]:
                raise ValueError(f"{path}: trace does not match the archived response")
            steps += len(trace)
    if by_key:
        raise ValueError(f"{path}: trace is missing responses")
    return steps


def export_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def example_records(root):
    folder = root / "report/fact-artifacts/heldout"
    labels = {key(row): row["label"] for row in load(folder / "fact-judge.json")["verdicts"]}
    pairwise = {(row["prompt_id"], row["seed"]): row
                for row in load(root / "report/fact-artifacts/quality/judge.json")["cases"]}
    found = {}
    with gzip.open(folder / "trace.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            case = row["prompt_id"], row["seed"]
            if case in ILLUSTRATIVE_CASES and row["arm"] in ("A", "C"):
                found[case, row["arm"]] = row
    examples = []
    for case in ILLUSTRATIVE_CASES:
        a, c = found[case, "A"], found[case, "C"]
        before, after = next(
            (x, y) for x, y in zip(a["trace"], c["trace"])
            if x["generated_token"] != y["generated_token"]
        )
        if before["generated_token"] != after["reference_token"]:
            raise ValueError(f"{case}: the first differing token does not share the control reference")
        examples.append({
            "prompt_id": c["prompt_id"], "temperature": c["temperature"], "seed_root": c["seed"],
            "source": c["source"], "question": c["question"], "gold_phrase": c[c["answer"]],
            "control_text": a["text"], "control_fact_label": labels[key(a)],
            "C_text": c["text"], "C_fact_label": labels[key(c)],
            "C_vs_A_two_order_preference": pairwise[case]["primary"]["C"]["A"],
            "C_vs_A_secondary": pairwise[case]["secondary"]["C"]["A"],
            "first_different_token_one_based": after["position"] + 1,
            "reference_token_id": after["reference_token"], "C_generated_token_id": after["generated_token"],
            "removals_at_step": after["removed"],
        })
    return examples


def consolidate(root, output):
    ledger, arm_rows, pair_rows, fact_rows = [], [], [], []
    for run, kind, directory, trace_rel, dataset in RUNS:
        folder = root / "report" / directory
        manifest = load(folder / "manifest.json")
        is_rescore = kind == "rescore"
        config = load(root / "report/fact-artifacts/heldout/manifest.json") if is_rescore else manifest
        rows = load(folder / "responses.json")
        prompt_path = root / f"data/{dataset}.json"
        pairs_path = root / ("data/pairs-v2.json" if config["version"] == 2 else "data/pairs.json")
        if digest(prompt_path) != config["prompts_sha256"] or digest(pairs_path) != config["pairs_sha256"]:
            raise ValueError(f"{run}: dataset hash mismatch")
        if is_rescore and digest(folder / "responses.json") != manifest["source_responses_sha256"]:
            raise ValueError(f"{run}: response hash mismatch")
        trace = f"report/{trace_rel}" if trace_rel else None
        steps = verify_trace(root / trace, rows) if trace else sum(row["steps"] for row in rows)
        quality_file = folder / ("diagnostics.json" if is_rescore else "summary.json")
        metrics = load(quality_file)
        for group, group_metrics in {"overall": metrics["overall"], **metrics.get("by_temperature", {})}.items():
            for arm, values in group_metrics.items():
                scalars = {k: v for k, v in values.items() if not isinstance(v, (list, dict))}
                arm_rows.append({
                    "run": run, "group": group, "arm": arm,
                    "perplexity_model": metrics.get("perplexity_model", config["perplexity_model"]),
                    **scalars,
                })
        judge_model = None
        ordered_comparisons = None
        if (folder / "judge.json").is_file():
            judge = load(folder / "judge.json")
            judge_model = judge["judge_model"]
            n = len(judge["cases"])
            ordered_comparisons = 2 * len(tuple(combinations(ARMS, 2))) * n
            for a, b in combinations(ARMS, 2):
                wins, losses = judge["consistent_wins"][a][b], judge["consistent_wins"][b][a]
                ties = judge["secondary"][a][b].get("judge_tie", 0)
                disagreement = judge["secondary"][a][b].get("order_disagreement", 0)
                if wins + losses + ties + disagreement != n:
                    raise ValueError(f"{run}: incomplete judge matrix for {a} vs {b}")
                pair_rows.append({
                    "run": run, "judge_model": judge_model, "rubric": judge["rubric"], "first_arm": a,
                    "second_arm": b, "cases": n, "wins": wins, "losses": losses, "ties": ties,
                    "order_disagreements": disagreement, "net_preference": (wins - losses) / n,
                })
        if (folder / "fact-judge.json").is_file():
            fact = load(folder / "fact-judge.json")
            judge_model = fact["model"]
            for arm in ARMS:
                counts = Counter(row["label"] for row in fact["verdicts"] if row["arm"] == arm)
                n = counts.total()
                fact_rows.append({
                    "run": run, "arm": arm, "judge_model": judge_model, "facts": n,
                    **{label: counts[label] for label in ("supported", "contradicted", "omitted")},
                    "supported_rate": counts["supported"] / n,
                })
        ledger.append({
            "run": run, "kind": kind, "version": config["version"], "generator": config["generator"],
            "generator_revision": config["generator_revision"], "prompt_file": str(prompt_path.relative_to(root)),
            "pairs_file": str(pairs_path.relative_to(root)), "temperatures": config["temperatures"],
            "seed_roots": config["seeds"], "seed_policy": config.get("seed_policy", "shared"),
            "prompts": len({row["prompt_id"] for row in rows}),
            "cases": len({key(row)[:3] for row in rows}), "response_rows": len(rows),
            "new_rollouts": 0 if is_rescore else len(rows), "decoder_steps": 0 if is_rescore else steps,
            "mean_generated_tokens": mean(row["generated_tokens"] for row in rows),
            "max_new_tokens": config["max_new_tokens"],
            "hit_cap": sum(row["generated_tokens"] == config["max_new_tokens"] for row in rows),
            "eos": sum(row["eos"] for row in rows), "judge_model": judge_model,
            "ordered_pairwise_comparisons": ordered_comparisons, "artifacts": f"report/{directory}",
            "trace": trace, "rescored_from": "focused-facts" if is_rescore else None,
        })
    output.mkdir(parents=True, exist_ok=True)
    export_csv(output / "runs.csv", [
        {**row, "temperatures": " ".join(map(str, row["temperatures"])),
         "seed_roots": " ".join(map(str, row["seed_roots"]))}
        for row in ledger
    ])
    export_csv(output / "arm-metrics.csv", arm_rows)
    export_csv(output / "pairwise.csv", pair_rows)
    export_csv(output / "fact-labels.csv", fact_rows)
    (output / "examples.json").write_text(json.dumps(example_records(root), indent=2) + "\n", encoding="utf-8")
    totals = {kind: {
        "runs": sum(row["kind"] == kind for row in ledger),
        "response_rows": sum(row["response_rows"] for row in ledger if row["kind"] == kind),
        "new_rollouts": sum(row["new_rollouts"] for row in ledger if row["kind"] == kind),
        "decoder_steps": sum(row["decoder_steps"] for row in ledger if row["kind"] == kind),
    } for kind in ("experiment", "diagnostic", "rescore")}
    (output / "index.json").write_text(json.dumps({"totals": totals, "runs": ledger}, indent=2) + "\n")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("report/results-artifacts"))
    args = parser.parse_args()
    print(json.dumps(consolidate(args.root, args.output), indent=2))
