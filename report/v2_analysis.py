"""Summarize separate human-written and Sol-generated prompt cohorts."""

import argparse
import json
from pathlib import Path

from .replication import dose_metrics, load_run, read_json, summarize_cohort


def analyze(directory):
    design, cases, _, metrics = load_run(directory)
    if design["version"] != 2:
        raise ValueError("expected a v2 run")
    origins = {}
    for row in read_json(directory, "responses.json"):
        prompt_id, origin = row["prompt_id"], row["origin"]
        if origins.setdefault(prompt_id, origin) != origin:
            raise ValueError(f"{prompt_id}: inconsistent source provenance")
    return {
        "design": design,
        "overall": summarize_cohort(cases),
        "original_prompt_cohort": summarize_cohort({
            key: rows for key, rows in cases.items() if origins[key] in ("v1-pilot", "v1-holdout")
        }),
        "sol_prompt_cohort": summarize_cohort({
            key: rows for key, rows in cases.items() if origins[key] == "gpt-6.2-sol"
        }),
        "dose_metrics": dose_metrics(metrics),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(analyze(parser.parse_args().directory), indent=2))
