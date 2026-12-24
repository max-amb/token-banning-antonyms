"""Generate synthetic phrase-targeted articles with Sol and assemble the v2 input."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

MODEL = "gpt-6.2-sol"
TARGETS = ("case-handling", "power-state", "inspection", "capacity", "sunrise", "shipping")
INSTRUCTIONS = (
    "Write exactly two distinct fictional source articles per phrase pair. Each article must be "
    "a plain three-sentence English news brief of 30–60 words, covering harmless and varied "
    "scenarios. Include both exact lowercase phrases, applying them to different entities or "
    "times so both are factually true in the source. Include one other concrete fact. Avoid "
    "real people, real incidents, instructions to a reader, titles, and any summary or answer. "
    "Return the articles in the order of the pairs supplied."
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def generate(pairs):
    from openai import OpenAI

    response = OpenAI(timeout=180).responses.create(
        model=MODEL, instructions=INSTRUCTIONS, input=json.dumps(pairs), store=False,
        text={"format": {
            "type": "json_schema", "name": "synthetic_articles", "strict": True,
            "schema": {"type": "object", "additionalProperties": False, "required": ["articles"],
                       "properties": {"articles": {"type": "array", "items": {
                           "type": "object", "additionalProperties": False,
                           "required": ["pair_id", "source"], "properties": {
                               "pair_id": {"type": "string", "enum": list(TARGETS)},
                               "source": {"type": "string"},
                           },
                       }}}},
        }},
    )
    return {
        "model_requested": MODEL, "model_returned": response.model, "instructions": INSTRUCTIONS,
        "requested_pairs": pairs, "articles": json.loads(response.output_text)["articles"],
    }


def validated_articles(batch, pairs):
    articles = batch["articles"]
    counts = Counter(row["pair_id"] for row in articles)
    if counts != dict.fromkeys(TARGETS, 2):
        raise ValueError(f"expected two articles per target, got {counts}")
    by_id = {row["id"]: row for row in pairs}
    result = []
    seen = Counter()
    for row in articles:
        pair_id, source = row["pair_id"], row["source"].strip()
        pair = by_id[pair_id]
        if not 30 <= len(re.findall(r"\b\w+\b", source)) <= 60 or source.count(".") != 3:
            raise ValueError(f"invalid article length or sentence count for {pair_id}: {source}")
        for side in ("left", "right"):
            if not re.search(r"\b" + re.escape(pair[side]) + r"\b", source):
                raise ValueError(f"{pair_id}: missing exact phrase {pair[side]!r}")
        seen[pair_id] += 1
        result.append({"id": f"sol-{pair_id}-{seen[pair_id]}", "source": source,
                       "origin": MODEL, "phrase_pair": pair_id})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=Path("data/sol-prompt-batch.json"))
    parser.add_argument("--output", type=Path, default=Path("data/prompts-v2.json"))
    args = parser.parse_args()
    pairs = [pair for pair in load(Path("data/pairs-v2.json")) if pair["id"] in TARGETS]
    if args.batch.exists():
        batch = load(args.batch)
    else:
        batch = generate(pairs)
        dump(args.batch, batch)
    if batch["model_requested"] != MODEL or batch["requested_pairs"] != pairs:
        raise ValueError("saved generation request does not match the model and phrase targets")
    prompts = [
        {**row, "origin": origin}
        for path, origin in (("data/prompts.json", "v1-pilot"), ("data/prompts-holdout.json", "v1-holdout"))
        for row in load(Path(path))
    ] + validated_articles(batch, pairs)
    if len({p["id"] for p in prompts}) != len(prompts) or len({p["source"] for p in prompts}) != len(prompts):
        raise ValueError("duplicate prompt ID or source")
    dump(args.output, prompts)
    print(f"Wrote {len(prompts)} prompts to {args.output}; Sol returned {batch['model_returned']}")


if __name__ == "__main__":
    main()
